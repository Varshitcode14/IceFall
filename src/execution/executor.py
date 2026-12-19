"""Action executor with kill switch, intent_version filter, and stale-click guard."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol

from src.execution.kill_switch import KillSwitch
from src.execution.stale_guard import StaleClickGuard
from src.inference.intent import IntentState
from src.inference.stream_parser import ActionCommand
from src.perception.frame_buffer import ConflatingFrameBuffer, Frame

logger = logging.getLogger(__name__)


class InputBackend(Protocol):
    def click(self, x: int, y: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def press_key(self, key: str) -> None: ...


class RecordingBackend:
    """Safe headless backend for benchmarks and unit tests."""

    def __init__(self) -> None:
        self.events: List[dict] = []

    def click(self, x: int, y: int) -> None:
        self.events.append({"action": "click", "x": x, "y": y, "ts": time.monotonic()})

    def type_text(self, text: str) -> None:
        self.events.append({"action": "type", "text": text, "ts": time.monotonic()})

    def press_key(self, key: str) -> None:
        self.events.append({"action": "key", "key": key, "ts": time.monotonic()})


class PyAutoGUIBackend:
    """Live Windows input backend using pyautogui."""

    def __init__(self, fail_safe: bool = True) -> None:
        import pyautogui  # type: ignore

        pyautogui.FAILSAFE = fail_safe
        pyautogui.PAUSE = 0.0
        self._pag = pyautogui

    def click(self, x: int, y: int) -> None:
        print(f"  [LIVE EXEC] click(x={x}, y={y})")
        self._pag.moveTo(x=x, y=y, duration=0.08)
        self._pag.click(x=x, y=y)

    def type_text(self, text: str) -> None:
        print(f"  [LIVE EXEC] type(text={text!r})")
        self._pag.write(text, interval=0.01)

    def press_key(self, key: str) -> None:
        print(f"  [LIVE EXEC] key(key={key!r})")
        if "+" in key:
            parts = [p.strip().lower() for p in key.split("+") if p.strip()]
            self._pag.hotkey(*parts)
        else:
            self._pag.press(key.strip().lower())


@dataclass(frozen=True)
class ExecutionOutcome:
    command: ActionCommand
    status: str  # executed | dropped_killed | dropped_stale_intent | aborted_stale_roi
    reason: str
    executed_at: float


class ActionExecutor:
    """Validates and executes ActionCommands against live state."""

    def __init__(
        self,
        backend: InputBackend,
        kill_switch: Optional[KillSwitch] = None,
        intent_state: Optional[IntentState] = None,
        stale_guard: Optional[StaleClickGuard] = None,
        frame_buffer: Optional[ConflatingFrameBuffer] = None,
        on_stale_abort: Optional[Callable[[ActionCommand], None]] = None,
    ) -> None:
        self.backend = backend
        self.kill_switch = kill_switch
        self.intent_state = intent_state
        self.stale_guard = stale_guard
        self.frame_buffer = frame_buffer
        self.on_stale_abort = on_stale_abort
        self.outcomes: List[ExecutionOutcome] = []

    def execute_one(
        self,
        cmd: ActionCommand,
        reference_frame: Optional[Frame] = None,
    ) -> ExecutionOutcome:
        now = time.monotonic()
        if self.kill_switch is not None and self.kill_switch.stopped.is_set():
            out = ExecutionOutcome(cmd, "dropped_killed", "kill_switch_active", now)
            self.outcomes.append(out)
            return out

        if self.intent_state is not None and not self.intent_state.is_current(cmd.intent_version):
            out = ExecutionOutcome(cmd, "dropped_stale_intent", "intent_version_mismatch", now)
            self.outcomes.append(out)
            return out

        if (
            cmd.action == "click"
            and cmd.x is not None
            and cmd.y is not None
            and self.stale_guard is not None
            and self.frame_buffer is not None
        ):
            cur = self.frame_buffer.peek_latest()
            ref_img = reference_frame.image if reference_frame is not None else None
            cur_img = cur.image if cur is not None else None
            valid, _, reason = self.stale_guard.is_valid(
                reference_frame=ref_img,
                current_frame=cur_img,
                x=cmd.x,
                y=cmd.y,
                frame_id=cmd.frame_id or 0,
            )
            if not valid:
                out = ExecutionOutcome(cmd, "aborted_stale_roi", reason, now)
                self.outcomes.append(out)
                if self.on_stale_abort is not None:
                    self.on_stale_abort(cmd)
                return out

        if cmd.action == "click" and cmd.x is not None and cmd.y is not None:
            self.backend.click(cmd.x, cmd.y)
        elif cmd.action == "type" and cmd.text is not None:
            self.backend.type_text(cmd.text)
        elif cmd.action == "key" and cmd.key is not None:
            self.backend.press_key(cmd.key)

        out = ExecutionOutcome(cmd, "executed", "ok", time.monotonic())
        self.outcomes.append(out)
        return out
