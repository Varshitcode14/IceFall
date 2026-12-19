"""Decoupled concurrent agent: observe(), listen(), infer(), execute()."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, List, Optional, Protocol

import numpy as np

from src.execution.executor import ActionExecutor, ExecutionOutcome
from src.execution.kill_switch import KillSwitch
from src.execution.stale_guard import StaleClickGuard
from src.inference.api_guard import RequestCapExceeded
from src.inference.intent import IntentState
from src.inference.stream_parser import ActionCommand
from src.perception.frame_buffer import ConflatingFrameBuffer, DiffGate, Frame


class StreamModel(Protocol):
    def stream_actions(
        self,
        image: np.ndarray,
        intent: str,
        frame_id: int,
        intent_version: int,
        early_dispatch: bool = True,
    ) -> AsyncIterator[ActionCommand]: ...


@dataclass
class AgentMetrics:
    inferences_started: int = 0
    inferences_cancelled: int = 0
    inferences_completed: int = 0
    actions_queued: int = 0
    actions_flushed_stale_intent: int = 0
    outcomes: List[ExecutionOutcome] = field(default_factory=list)
    ttfa_ms: List[float] = field(default_factory=list)


@dataclass
class DecoupledConfig:
    enable_conflating: bool = True
    enable_diff_gate: bool = True
    enable_early_dispatch: bool = True
    enable_stale_guard: bool = True
    enable_intent_cancel: bool = True
    enable_idle_gate: bool = True
    target_fps: float = 30.0
    diff_threshold: float = 0.015


class DecoupledAgent:
    """Runs perception, intent listening, streaming inference, and execution concurrently."""

    def __init__(
        self,
        model: StreamModel,
        executor: ActionExecutor,
        frame_source: Callable[[], np.ndarray],
        intent_state: Optional[IntentState] = None,
        kill_switch: Optional[KillSwitch] = None,
        config: Optional[DecoupledConfig] = None,
        latency_log_path: Optional[str | Path] = None,
    ) -> None:
        self.model = model
        self.executor = executor
        self.frame_source = frame_source
        self.intent_state = intent_state or IntentState()
        self.kill_switch = kill_switch
        self.cfg = config or DecoupledConfig()
        self.latency_log_path = Path(latency_log_path) if latency_log_path else None
        self.buffer = ConflatingFrameBuffer()
        self.diff_gate = DiffGate(
            threshold=self.cfg.diff_threshold if self.cfg.enable_diff_gate else 0.0
        )
        self.executor.frame_buffer = self.buffer
        self.executor.intent_state = self.intent_state
        if self.cfg.enable_stale_guard and self.executor.stale_guard is None:
            self.executor.stale_guard = StaleClickGuard()
        elif not self.cfg.enable_stale_guard:
            self.executor.stale_guard = None
        self.metrics = AgentMetrics()
        self._action_queue: asyncio.Queue[tuple[ActionCommand, Optional[Frame]]] = asyncio.Queue()
        self._stop = asyncio.Event()
        self._infer_task: Optional[asyncio.Task] = None
        self._last_inferred_version: int = -1
        self._last_inferred_frame_id: int = -1
        self._version_start_ts: dict[int, float] = {}
        self._version_first_action_recorded: set[int] = set()
        self._reinfer_requested: bool = False

    def request_reinfer(self) -> None:
        """Called on stale-click abort to explicitly re-infer the latest frame."""
        self._reinfer_requested = True

    def stop(self) -> None:
        self._stop.set()
        if self._infer_task is not None and not self._infer_task.done():
            self._infer_task.cancel()

    def _flush_stale_actions(self, current_version: int) -> int:
        kept: List[tuple[ActionCommand, Optional[Frame]]] = []
        flushed = 0
        while not self._action_queue.empty():
            item = self._action_queue.get_nowait()
            cmd, _ = item
            if cmd.intent_version == current_version:
                kept.append(item)
            else:
                flushed += 1
        for item in kept:
            self._action_queue.put_nowait(item)
        self.metrics.actions_flushed_stale_intent += flushed
        return flushed

    async def observe(self) -> None:
        interval = 1.0 / max(1.0, self.cfg.target_fps)
        while not self._stop.is_set():
            if self.kill_switch and self.kill_switch.stopped.is_set():
                self.stop()
                return
            t0 = time.monotonic()
            img = self.frame_source()
            if self.cfg.enable_diff_gate:
                changed, score = self.diff_gate.evaluate(img)
            else:
                changed, score = True, 1.0
            if changed:
                self.buffer.push(img, timestamp=t0, diff_score=score)
            sleep_s = max(0.0, interval - (time.monotonic() - t0))
            await asyncio.sleep(sleep_s)

    async def _run_inference(self, frame: Frame, intent_text: str, version: int) -> None:
        self.metrics.inferences_started += 1
        try:
            async for cmd in self.model.stream_actions(
                image=frame.image,
                intent=intent_text,
                frame_id=frame.frame_id,
                intent_version=version,
                early_dispatch=self.cfg.enable_early_dispatch,
            ):
                if self._stop.is_set():
                    return
                if self.cfg.enable_intent_cancel and not self.intent_state.is_current(version):
                    return
                self._action_queue.put_nowait((cmd, frame))
                self.metrics.actions_queued += 1
            self.metrics.inferences_completed += 1
        except asyncio.CancelledError:
            self.metrics.inferences_cancelled += 1
            raise
        except RequestCapExceeded as exc:
            print(f"[API GUARD] {exc} Stopping cleanly.")
            self.stop()
            return
        except Exception as exc:
            print(f"[INFER] error (v={version} f={frame.frame_id}): {type(exc).__name__}: {exc}")
            return

    async def infer(self) -> None:
        while not self._stop.is_set():
            snap = self.intent_state.snapshot()
            frame = self.buffer.peek_latest()

            # Cancel in-flight inference if intent changed mid-sentence
            if (
                self.cfg.enable_intent_cancel
                and snap.version != self._last_inferred_version
                and self._infer_task is not None
                and not self._infer_task.done()
            ):
                self._infer_task.cancel()
                try:
                    await self._infer_task
                except asyncio.CancelledError:
                    pass
                self._flush_stale_actions(snap.version)

            if snap.version not in self._version_start_ts and snap.active:
                self._version_start_ts[snap.version] = snap.updated_at

            # Idle gating: skip inference if no active intent
            if self.cfg.enable_idle_gate and not snap.active:
                await asyncio.sleep(0.01)
                continue

            if frame is None:
                await asyncio.sleep(0.005)
                continue

            # Infer once per new intent_version, or when explicitly requested (e.g. stale-click abort)
            # This prevents burning RPM quota on duplicate background frame changes.
            state_changed = (
                snap.version != self._last_inferred_version
                or (self._reinfer_requested and frame.frame_id != self._last_inferred_frame_id)
            )
            task_busy = self._infer_task is not None and not self._infer_task.done()
            if state_changed and not task_busy:
                self._reinfer_requested = False
                self._last_inferred_version = snap.version
                self._last_inferred_frame_id = frame.frame_id
                self._infer_task = asyncio.create_task(
                    self._run_inference(frame, snap.text, snap.version)
                )
            await asyncio.sleep(0.005)

    async def execute(self) -> None:
        while not self._stop.is_set() or not self._action_queue.empty():
            try:
                cmd, ref_frame = await asyncio.wait_for(self._action_queue.get(), timeout=0.02)
            except asyncio.TimeoutError:
                continue
            outcome = self.executor.execute_one(cmd, reference_frame=ref_frame)
            self.metrics.outcomes.append(outcome)
            if outcome.status == "executed":
                v = cmd.intent_version
                if v in self._version_start_ts and v not in self._version_first_action_recorded:
                    self._version_first_action_recorded.add(v)
                    ttfa = (outcome.executed_at - self._version_start_ts[v]) * 1000.0
                    self.metrics.ttfa_ms.append(ttfa)
                    if self.latency_log_path is not None:
                        rec = {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "kind": "ttfa",
                            "intent_version": v,
                            "frame_id": cmd.frame_id,
                            "action": cmd.action,
                            "x": cmd.x,
                            "y": cmd.y,
                            "ttfa_ms": round(ttfa, 1),
                        }
                        self.latency_log_path.parent.mkdir(parents=True, exist_ok=True)
                        with self.latency_log_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"  [LATENCY] v={v} f={cmd.frame_id} TTFA={ttfa:.1f}ms ({cmd.action})")

    async def run(self, duration_s: Optional[float] = None, listen_coro: Optional[Any] = None) -> AgentMetrics:
        loop = asyncio.get_running_loop()
        self.buffer.attach_loop(loop)
        self.intent_state.attach_loop(loop)
        tasks = [
            asyncio.create_task(self.observe()),
            asyncio.create_task(self.infer()),
            asyncio.create_task(self.execute()),
        ]
        if listen_coro is not None:
            tasks.append(asyncio.create_task(listen_coro))
        try:
            if duration_s is not None:
                await asyncio.sleep(duration_s)
                self.stop()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.stop()
            for t in tasks:
                if not t.done():
                    t.cancel()
        return self.metrics
