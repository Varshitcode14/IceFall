"""End-to-end SkyDive-style runner for skydive-ot.

Modes:
  --mode sim      Safe offline live demo (simulated screen, mid-sentence speech,
                  popup stale-click guard, live TTFA printout). Zero API calls.
  --mode dry-run  Real screen capture (mss) + real mic (--voice) or typed stdin
                  + live Gemini streaming (via ApiGuard), prints actions instead
                  of clicking.
  --mode live     Full real-time loop including PyAutoGUI mouse/keyboard execution.

Press Esc twice quickly (within 0.6s) to trip the emergency kill switch.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.execution.executor import ActionExecutor, PyAutoGUIBackend, RecordingBackend  # noqa: E402
from src.execution.kill_switch import KillSwitch  # noqa: E402
from src.execution.stale_guard import StaleClickGuard  # noqa: E402
from src.inference.agent import DecoupledAgent, DecoupledConfig  # noqa: E402
from src.inference.api_guard import ApiGuard  # noqa: E402
from src.inference.intent import IntentState  # noqa: E402
from src.inference.stream_parser import ActionCommand  # noqa: E402
from src.inference.streaming_client import GeminiStreamingClient  # noqa: E402
from src.perception.audio_input import mic_listen_loop  # noqa: E402
from src.perception.frame_buffer import make_mss_source  # noqa: E402


class LoggingDryRunBackend(RecordingBackend):
    """Logs what would be executed without moving the mouse or typing."""

    def click(self, x: int, y: int) -> None:
        super().click(x, y)
        print(f"  [DRY-RUN EXEC] click(x={x}, y={y})")

    def type_text(self, text: str) -> None:
        super().type_text(text)
        print(f"  [DRY-RUN EXEC] type(text={text!r})")

    def press_key(self, key: str) -> None:
        super().press_key(key)
        print(f"  [DRY-RUN EXEC] key(key={key!r})")


class SimDemoModel:
    """Fast deterministic model for offline live terminal demo."""

    async def stream_actions(
        self,
        image: np.ndarray,
        intent: str,
        frame_id: int,
        intent_version: int,
        early_dispatch: bool = True,
    ) -> AsyncIterator[ActionCommand]:
        print(f"  [INFER] start v={intent_version} f={frame_id} intent={intent!r}")
        if "blue" in intent.lower():
            await asyncio.sleep(0.35)
            yield ActionCommand(
                action="click", x=320, y=240, frame_id=frame_id, intent_version=intent_version
            )
        else:
            await asyncio.sleep(0.18)
            yield ActionCommand(
                action="click", x=640, y=380, frame_id=frame_id, intent_version=intent_version
            )


async def transcribe_wav_gemini(wav_bytes: bytes, guard: ApiGuard, model: str) -> str:
    """Transcribe a spoken utterance WAV via Gemini (guarded by ApiGuard)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def _call():
        return client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                "Transcribe the user's computer command briefly. Output only the words.",
            ],
        )

    resp = await asyncio.to_thread(guard.call, model, "voice_stt", _call)
    return (getattr(resp, "text", "") or "").strip()


async def stdin_intent_loop(intent_state: IntentState, stop_event: asyncio.Event) -> None:
    """Read typed commands from the terminal while running (Enter empty line to stop)."""
    print("Type a command and press Enter (or press Esc+Esc to kill, Ctrl+C to quit):")
    while not stop_event.is_set():
        try:
            line = await asyncio.to_thread(sys.stdin.readline)
        except Exception:
            break
        if not line:
            await asyncio.sleep(0.1)
            continue
        text = line.strip()
        if text.lower() in {"quit", "exit", "stop"}:
            print("[LISTEN] Stop command received.")
            stop_event.set()
            break
        if text:
            snap = intent_state.update(text, active=True)
            print(f"[LISTEN] intent v={snap.version}: {snap.text!r}")


async def run_sim_demo() -> int:
    print("=== skydive-ot LIVE DEMO (SIM MODE — 0 API calls, safe dry-run) ===")
    print("Scenario: moving target -> mid-sentence voice correction -> popup stale-click guard\n")
    intent = IntentState()
    backend = LoggingDryRunBackend()
    stale_guard = StaleClickGuard(radius=32, diff_threshold=0.05)

    def on_stale(cmd: ActionCommand) -> None:
        print(f"  [STALE GUARD] ABORTED stale click({cmd.x}, {cmd.y}) from f={cmd.frame_id}!")

    executor = ActionExecutor(
        backend=backend,
        intent_state=intent,
        stale_guard=stale_guard,
        on_stale_abort=on_stale,
    )
    frame_idx = {"n": 0}

    def sim_frame_source() -> np.ndarray:
        frame_idx["n"] += 1
        img = np.zeros((480, 800, 3), dtype=np.uint8)
        img[350:410, 610:670] = (56, 189, 248)  # target button
        # Simulate popup covering target briefly mid-run
        if 10 <= frame_idx["n"] <= 14:
            img[300:460, 560:720] = (244, 63, 94)
        return img

    agent = DecoupledAgent(
        model=SimDemoModel(),
        executor=executor,
        frame_source=sim_frame_source,
        intent_state=intent,
        config=DecoupledConfig(target_fps=15.0, diff_threshold=0.015),
    )

    async def mock_voice():
        await asyncio.sleep(0.15)
        s1 = intent.update("click the blue button")
        print(f"[LISTEN] v={s1.version}: {s1.text!r}")
        await asyncio.sleep(0.10)  # interrupt mid-inference!
        s2 = intent.update("wait, click the cyan target button")
        print(f"[LISTEN] v={s2.version} (mid-sentence correction!): {s2.text!r}")

    metrics = await agent.run(duration_s=1.2, listen_coro=mock_voice())
    print("\n=== DEMO SUMMARY ===")
    print(f"Inferences started   : {metrics.inferences_started}")
    print(f"Inferences cancelled : {metrics.inferences_cancelled}")
    print(f"Actions executed     : {len(backend.events)}")
    print(f"Stale clicks aborted : {stale_guard.aborts}")
    if metrics.ttfa_ms:
        print(f"Measured TTFA (ms)   : {[round(x, 1) for x in metrics.ttfa_ms]}")
    return 0


async def run_real(mode: str, use_voice: bool, max_requests: int) -> int:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "ERROR: GEMINI_API_KEY not found in .env. Copy .env.example to .env and add your key, "
            "or run with --mode sim for a zero-API demo.",
            file=sys.stderr,
        )
        return 2

    cfg_path = ROOT / "config.yaml"
    if not cfg_path.exists():
        print(
            "ERROR: config.yaml not found. Run scripts/discover_models.py first.",
            file=sys.stderr,
        )
        return 2

    guard = ApiGuard(max_requests=max_requests, log_path=ROOT / "usage_log.jsonl")
    model = GeminiStreamingClient(config_path=cfg_path, guard=guard)
    intent = IntentState()
    stop_event = asyncio.Event()

    ks = KillSwitch(window_s=0.6, hard_exit=False, on_kill=lambda: stop_event.set())
    ks.start()

    backend = PyAutoGUIBackend() if mode == "live" else LoggingDryRunBackend()
    stale_guard = StaleClickGuard(radius=32, diff_threshold=0.05)
    executor = ActionExecutor(
        backend=backend,
        kill_switch=ks,
        intent_state=intent,
        stale_guard=stale_guard,
        on_stale_abort=lambda cmd: print(
            f"  [STALE GUARD] ABORTED click({cmd.x}, {cmd.y}) f={cmd.frame_id}"
        ),
    )
    frame_source = make_mss_source(monitor_index=1)
    agent = DecoupledAgent(
        model=model,
        executor=executor,
        frame_source=frame_source,
        intent_state=intent,
        kill_switch=ks,
        config=DecoupledConfig(target_fps=15.0, diff_threshold=0.015),
        latency_log_path=ROOT / "benchmarks" / "live_latency.jsonl",
    )

    print(f"=== skydive-ot {mode.upper()} MODE (model={model.model}, cap={max_requests} req) ===")
    print("Press Esc twice quickly to STOP immediately.")

    async def listen_combined():
        tasks = [asyncio.create_task(stdin_intent_loop(intent, stop_event))]
        if use_voice:
            print("[LISTEN] Live microphone enabled (speak naturally; barge-in interrupts).")

            def on_barge_in():
                print("[LISTEN] speech detected...")

            async def on_utt(wav_bytes: bytes, dur_s: float):
                print(f"[LISTEN] transcribing {dur_s:.1f}s utterance...")
                t_stt = time.monotonic()
                try:
                    text = await transcribe_wav_gemini(wav_bytes, guard, model.model)
                except Exception as exc:
                    print(f"[LISTEN] transcription error: {exc}")
                    if "cap reached" in str(exc).lower():
                        stop_event.set()
                        agent.stop()
                    return
                stt_ms = (time.monotonic() - t_stt) * 1000.0
                if text and len(text) >= 3 and any(ch.isalpha() for ch in text):
                    snap = intent.update(text, active=True)
                    print(f"[LISTEN] intent v={snap.version}: {snap.text!r} [STT={stt_ms:.0f}ms]")
                else:
                    print(f"[LISTEN] ignored noise/short clip: {text!r} [STT={stt_ms:.0f}ms]")

            tasks.append(
                asyncio.create_task(
                    mic_listen_loop(
                        stop_event,
                        on_speech_start=on_barge_in,
                        on_utterance=on_utt,
                        energy_threshold=0.045,
                    )
                )
            )
        try:
            await asyncio.gather(*tasks)
        finally:
            agent.stop()

    try:
        metrics = await agent.run(listen_coro=listen_combined())
    finally:
        ks.stop()

    print(
        f"\nStopped. API calls used: {guard.request_count}/{max_requests} | "
        f"Executed: {len(backend.events)} | Cancelled: {metrics.inferences_cancelled} | "
        f"Stale aborts: {stale_guard.aborts}"
    )
    if metrics.ttfa_ms:
        s = sorted(metrics.ttfa_ms)
        p50 = s[len(s) // 2]
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        print(
            f"Live TTFA (ms): count={len(s)} min={s[0]:.0f} P50={p50:.0f} "
            f"P95={p95:.0f} max={s[-1]:.0f} (logged to benchmarks/live_latency.jsonl)"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run skydive-ot end-to-end.")
    parser.add_argument("--mode", choices=["sim", "dry-run", "live"], default="sim")
    parser.add_argument("--voice", action="store_true", help="Enable live microphone input")
    parser.add_argument("--max-requests", type=int, default=20)
    args = parser.parse_args()

    try:
        if args.mode == "sim":
            return asyncio.run(run_sim_demo())
        return asyncio.run(run_real(args.mode, args.voice, args.max_requests))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
