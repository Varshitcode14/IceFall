"""Real sub-second Gemini Live WebSocket agent (SkyDive-style).

Streams continuously over ONE persistent bidiGenerateContent WebSocket:
  - observe_video(): mss -> DiffGate -> 768x768 JPEG at 1 FPS (Live API limit)
  - listen_mic():    sounddevice 16kHz mono PCM -> send_realtime_input(audio=...)
  - listen_text():   optional typed commands in the terminal
  - receive_loop():  tool_call (click/type_text/press_key) -> StaleClickGuard -> execute!

Discovers the fastest available Live (bidiGenerateContent) model from the API
automatically (no hardcoded model names). Enforces the documented 120s
audio+video session limit and double-Esc emergency kill switch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.execution.executor import ActionExecutor, PyAutoGUIBackend, RecordingBackend  # noqa: E402
from src.execution.kill_switch import KillSwitch  # noqa: E402
from src.execution.stale_guard import StaleClickGuard  # noqa: E402
from src.inference.live_voice import LiveSessionLimits  # noqa: E402
from src.inference.stream_parser import ActionCommand  # noqa: E402
from src.inference.streaming_client import encode_frame_jpeg  # noqa: E402
from src.perception.frame_buffer import ConflatingFrameBuffer, DiffGate, make_mss_source  # noqa: E402

SYSTEM_PROMPT = (
    "You are IceFall, a real-time sub-second Windows computer-use agent. "
    "You see a live 1 FPS stream of the user's screen (normalized coordinates 0..1000: "
    "x=0 left, x=1000 right, y=0 top, y=1000 bottom) and hear the user's voice directly. "
    "ALWAYS look at the LATEST screenshot carefully before choosing coordinates, and "
    "NEVER blindly repeat the previous click coordinates. "
    "When the user gives a command, immediately call the matching tool "
    "(click, type_text, or press_key) with zero preamble. "
    "Use keyboard shortcuts when faster: press_key('ctrl+t') for new tab, "
    "press_key('ctrl+l') for address bar, press_key('win') for Start menu, "
    "press_key('alt+f4') to close window, press_key('enter') to submit. "
    "Keep any spoken reply extremely short (1-2 words max). "
    "If the user interrupts or changes their mind, follow only the latest instruction."
)


def discover_live_model(client: Any) -> str:
    """Discover the fastest available Gemini Live (bidiGenerateContent) model."""
    ranked: List[tuple[tuple[int, int], str]] = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or getattr(
            m, "supported_generation_methods", None
        ) or []
        if not any("bidigeneratecontent" in str(a).lower() for a in actions):
            continue
        name = str(getattr(m, "name", "")).removeprefix("models/")
        n = name.lower()
        if any(skip in n for skip in ("translate", "transcribe", "extended-thinking", "duplex")):
            continue
        # Prefer flash-live > live > native-audio
        if "flash-live" in n:
            tier = 0
        elif n.endswith("-live"):
            tier = 1
        elif "native-audio" in n:
            tier = 2
        else:
            tier = 3
        penalty = 1 if "preview" in n else 0
        ranked.append(((tier, penalty), name))
    ranked.sort(key=lambda x: x[0])
    if not ranked:
        raise RuntimeError("No bidiGenerateContent (Gemini Live) models available on this key.")
    return ranked[0][1]


def _build_tools():
    from google.genai import types

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="click",
                    description="Click at normalized screen coordinates (0..1000).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "x": types.Schema(type="INTEGER", description="Horizontal coord 0..1000"),
                            "y": types.Schema(type="INTEGER", description="Vertical coord 0..1000"),
                        },
                        required=["x", "y"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="type_text",
                    description="Type text into the currently focused element.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "text": types.Schema(type="STRING", description="Text to type"),
                        },
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="press_key",
                    description=(
                        "Press a key or hotkey combo such as enter, esc, tab, win, "
                        "backspace, ctrl+t, ctrl+l, alt+f4."
                    ),
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "key": types.Schema(type="STRING", description="Key or hotkey name"),
                        },
                        required=["key"],
                    ),
                ),
            ]
        )
    ]


class DryRunLiveBackend(RecordingBackend):
    def click(self, x: int, y: int) -> None:
        super().click(x, y)
        print(f"  [DRY-RUN EXEC] click(x={x}, y={y})")

    def type_text(self, text: str) -> None:
        super().type_text(text)
        print(f"  [DRY-RUN EXEC] type_text({text!r})")

    def press_key(self, key: str) -> None:
        super().press_key(key)
        print(f"  [DRY-RUN EXEC] press_key({key!r})")


def _append_latency(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


async def run_gemini_live(mode: str, use_voice: bool, max_seconds: int) -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in .env.", file=sys.stderr)
        return 2

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model = discover_live_model(client)
    limits = LiveSessionLimits(with_video=True)
    session_cap_s = min(float(max_seconds), limits.max_duration_s)

    stop_event = asyncio.Event()
    ks = KillSwitch(window_s=0.6, hard_exit=False, on_kill=lambda: stop_event.set())
    ks.start()

    backend = PyAutoGUIBackend() if mode == "live" else DryRunLiveBackend()
    stale_guard = StaleClickGuard(radius=32, diff_threshold=0.05)
    buffer = ConflatingFrameBuffer()
    diff_gate = DiffGate(threshold=0.015, downsample=16)
    executor = ActionExecutor(
        backend=backend,
        kill_switch=ks,
        stale_guard=stale_guard,
        frame_buffer=buffer,
        on_stale_abort=lambda cmd: print(
            f"  [STALE GUARD] ABORTED click({cmd.x}, {cmd.y}) f={cmd.frame_id}"
        ),
    )
    frame_source = make_mss_source(monitor_index=1)
    latency_log = ROOT / "benchmarks" / "live_latency.jsonl"
    latencies_ms: List[float] = []
    last_input_ts = {"t": 0.0, "src": "init"}
    frames_sent = {"n": 0}
    frames_skipped = {"n": 0}

    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        tools=_build_tools(),
        system_instruction=types.Content(parts=[types.Part(text=SYSTEM_PROMPT)]),
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )

    print(f"=== IceFall GEMINI LIVE ({mode.upper()}) ===")
    print(f"Model: {model} | Voice: {use_voice} | Max session: {session_cap_s:.0f}s (Live API cap)")
    print("Press Esc twice quickly to STOP immediately.")
    print("Speak naturally (no pause needed!) or type a command + Enter.\n")

    t_conn0 = time.monotonic()
    async with client.aio.live.connect(model=model, config=cfg) as session:
        conn_ms = (time.monotonic() - t_conn0) * 1000.0
        print(f"[LIVE] Connected persistent WebSocket in {conn_ms:.0f}ms")
        t_start = time.monotonic()

        async def timer_guard():
            while not stop_event.is_set():
                if (time.monotonic() - t_start) >= session_cap_s:
                    print(f"\n[LIVE] Reached {session_cap_s:.0f}s session limit. Closing cleanly.")
                    stop_event.set()
                    return
                await asyncio.sleep(0.25)

        async def observe_video():
            # Live API recommended: 1 FPS, 768x768, skip unchanged unless heartbeat > 3s
            last_sent_ts = 0.0
            try:
                while not stop_event.is_set():
                    try:
                        img = frame_source()
                    except Exception as exc:
                        print(f"[VIDEO] capture error: {type(exc).__name__}: {exc}")
                        await asyncio.sleep(1.0)
                        continue
                    changed, score = diff_gate.evaluate(img)
                    now = time.monotonic()
                    force_heartbeat = (now - last_sent_ts) >= 3.0
                    if changed or force_heartbeat:
                        frame = buffer.push(img, diff_score=score)
                        jpeg = encode_frame_jpeg(img, quality=70, max_width=768)
                        try:
                            await session.send_realtime_input(
                                video=types.Blob(data=jpeg, mime_type="image/jpeg")
                            )
                            last_sent_ts = now
                            frames_sent["n"] += 1
                            if frames_sent["n"] <= 3 or frames_sent["n"] % 10 == 0:
                                print(
                                    f"[VIDEO] frame #{frames_sent['n']} sent "
                                    f"({frame.width}x{frame.height}, {len(jpeg)//1024}KB)"
                                )
                        except Exception as exc:
                            print(f"[VIDEO] send error: {type(exc).__name__}: {exc}")
                    else:
                        frames_skipped["n"] += 1
                    await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                raise

        async def listen_mic():
            if not use_voice:
                return
            import sounddevice as sd  # type: ignore

            loop = asyncio.get_running_loop()
            q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=48)
            sr = 16000
            block = 1600  # 100ms chunks for low latency

            def _safe_put(raw: bytes):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(raw)
                except asyncio.QueueFull:
                    pass

            def _cb(indata, frames, time_info, status):
                pcm = (indata[:, 0] * 32767.0).clip(-32768, 32767).astype(np.int16)
                # Track energy locally solely for latency timing
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                if rms >= 0.04:
                    last_input_ts["t"] = time.monotonic()
                    last_input_ts["src"] = "voice"
                try:
                    loop.call_soon_threadsafe(_safe_put, pcm.tobytes())
                except Exception:
                    pass

            with sd.InputStream(
                samplerate=sr, channels=1, dtype="float32", blocksize=block, callback=_cb
            ):
                print("[LISTEN] Continuous mic streaming (native Gemini VAD + barge-in).")
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(q.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    await session.send_realtime_input(
                        audio=types.Blob(data=raw, mime_type="audio/pcm;rate=16000")
                    )

        async def listen_text():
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
                    stop_event.set()
                    return
                if text:
                    last_input_ts["t"] = time.monotonic()
                    last_input_ts["src"] = "text"
                    await session.send_client_content(
                        turns=types.Content(role="user", parts=[types.Part(text=text)]),
                        turn_complete=True,
                    )

        async def receive_actions():
            while not stop_event.is_set():
                async for msg in session.receive():
                    if stop_event.is_set():
                        return
                    sc = getattr(msg, "server_content", None)
                    if sc is not None:
                        it = getattr(sc, "input_transcription", None)
                        if it and getattr(it, "text", None):
                            print(f"[HEARD] {it.text}")
                        if getattr(sc, "interrupted", False):
                            print("[LIVE] interrupted by user speech (barge-in)")

                    tc = getattr(msg, "tool_call", None)
                    if tc is not None and getattr(tc, "function_calls", None):
                        responses = []
                        ref_frame = buffer.peek_latest()
                        for fc in tc.function_calls:
                            args = dict(fc.args or {})
                            cmd = None
                            if fc.name == "click" and ref_frame is not None:
                                h, w = ref_frame.image.shape[:2]
                                px = max(0, min(w - 1, int(round((float(args.get("x", 500)) / 1000.0) * w))))
                                py = max(0, min(h - 1, int(round((float(args.get("y", 500)) / 1000.0) * h))))
                                cmd = ActionCommand(
                                    action="click", x=px, y=py, frame_id=ref_frame.frame_id
                                )
                            elif fc.name == "type_text":
                                cmd = ActionCommand(action="type", text=str(args.get("text", "")))
                            elif fc.name == "press_key":
                                cmd = ActionCommand(action="key", key=str(args.get("key", "")))

                            status_str = "ignored"
                            if cmd is not None:
                                out = executor.execute_one(cmd, reference_frame=ref_frame)
                                status_str = out.status
                                if last_input_ts["t"] > 0:
                                    dt_ms = (out.executed_at - last_input_ts["t"]) * 1000.0
                                    latencies_ms.append(dt_ms)
                                    print(
                                        f"  [LATENCY] {last_input_ts['src']} -> {cmd.action} "
                                        f"in {dt_ms:.0f}ms (status={status_str})"
                                    )
                                    _append_latency(
                                        latency_log,
                                        {
                                            "ts": datetime.now(timezone.utc).isoformat(),
                                            "kind": f"gemini_live_{last_input_ts['src']}",
                                            "model": model,
                                            "action": cmd.action,
                                            "status": status_str,
                                            "ttfa_ms": round(dt_ms, 1),
                                        },
                                    )
                                    last_input_ts["t"] = 0.0

                            responses.append(
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response={"result": status_str},
                                )
                            )
                        await session.send_tool_response(function_responses=responses)

        tasks = [
            asyncio.create_task(timer_guard()),
            asyncio.create_task(observe_video()),
            asyncio.create_task(listen_mic()),
            asyncio.create_task(listen_text()),
            asyncio.create_task(receive_actions()),
        ]
        try:
            while not stop_event.is_set():
                await asyncio.sleep(0.1)
        finally:
            stop_event.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            ks.stop()

    print(
        f"\n=== LIVE SUMMARY ===\n"
        f"Model: {model} | Actions: {len(backend.events)} | Stale aborts: {stale_guard.aborts}\n"
        f"Video frames sent: {frames_sent['n']} | Skipped (DiffGate): {frames_skipped['n']}"
    )
    if latencies_ms:
        s = sorted(latencies_ms)
        p50 = s[len(s) // 2]
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        print(
            f"TTFA (ms): count={len(s)} min={s[0]:.0f} P50={p50:.0f} "
            f"P95={p95:.0f} max={s[-1]:.0f} (logged to benchmarks/live_latency.jsonl)"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run IceFall via Gemini Live WebSocket.")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    parser.add_argument("--voice", action="store_true", help="Stream microphone continuously")
    parser.add_argument("--max-seconds", type=int, default=120)
    args = parser.parse_args()
    try:
        return asyncio.run(run_gemini_live(args.mode, args.voice, args.max_seconds))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
