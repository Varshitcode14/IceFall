"""Interactive multi-turn voice desktop agent (240s window, 1 command at a time).

Designed for clean, reliable, step-by-step live voice control on Windows:
  1. Keeps listening for up to --window-seconds (default 240s).
  2. Waits for you to finish speaking ONE command (generous 1.2s pause cutoff).
  3. Transcribes what you said via the discovered Gemini model and prints [HEARD].
  4. Runs a real closed-loop Gemini tool-calling cycle (fresh screenshot after
     every step!) until the command is completed:
       - focus_window(title_substring)   -> brings Chrome/VS Code to foreground
       - click(x, y) / double_click(x, y) -> normalized 0..1000 -> real pixels
       - scroll(amount)                  -> scroll down (negative) or up (positive)
       - type_text(text, press_enter)    -> uses clipboard paste for code/braces!
       - press_key(key)                  -> ctrl+t, ctrl+l, ctrl+', ctrl+enter, etc.
       - open_url(url)                   -> opens URL in browser
       - wait_seconds(seconds)           -> waits for page load
       - done(summary)                   -> returns to [READY] for next voice command
  5. Press Esc twice quickly at any time to STOP immediately.

No hardcoded fake actions — every step is chosen live by the model from the
real screenshot and spoken instruction.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.execution.kill_switch import KillSwitch  # noqa: E402
from src.inference.api_guard import ApiGuard  # noqa: E402
from src.inference.streaming_client import encode_frame_jpeg  # noqa: E402
from src.perception.audio_input import EnergyVAD, pcm_to_wav_bytes  # noqa: E402
from src.perception.frame_buffer import make_mss_source  # noqa: E402

SYSTEM_PROMPT = (
    "You are IceFall, a careful Windows desktop voice agent. "
    "You execute ONE user voice command at a time using fresh screenshots "
    "(normalized coordinates 0..1000: x=0 left, x=1000 right, y=0 top, y=1000 bottom).\n"
    "Rules for maximum accuracy:\n"
    "- If the user asks to act in Chrome/browser and PowerShell is in front, call "
    "focus_window('Chrome') FIRST.\n"
    "- New tab in Chrome: focus_window('Chrome'), then press_key('ctrl+t').\n"
    "- Go to a URL or search: call press_key('ctrl+l'), then type_text(url_or_query, press_enter=True) "
    "(or use open_url when a full URL is requested).\n"
    "- Open a problem/link on screen: look carefully at the LATEST screenshot and call click(x, y).\n"
    "- Write code into an online editor (like LeetCode): click INSIDE the code editor area first, "
    "press_key('ctrl+a'), then call type_text(code) — note type_text automatically uses clipboard "
    "paste for code so auto-closing braces never break it! Check the language selector visible on "
    "screen (C++/Python/Java) and write the solution in THAT exact language.\n"
    "- Run code on LeetCode: press_key(\"ctrl+'\") OR click the Run button if visible.\n"
    "- Submit on LeetCode: press_key('ctrl+enter') OR click the Submit button if visible.\n"
    "- If a page is still loading, call wait_seconds(1.5).\n"
    "- If a login wall or CAPTCHA/human-check appears, STOP and call done('Waiting for user login/CAPTCHA').\n"
    "- As soon as the current command is achieved, call done(summary) so the agent can listen "
    "for the next voice command."
)


def discover_models(client: Any) -> List[str]:
    """Discover fast stable multimodal Gemini models (no hardcoded model names)."""
    ranked: List[tuple[tuple[int, float, int], str]] = []
    excluded = (
        "embedding",
        "imagen",
        "veo",
        "tts",
        "audio",
        "live",
        "robotics",
        "computer-use",
        "aqa",
        "learnlm",
        "gemma",
        "whisper",
        "image",
    )
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or getattr(
            m, "supported_generation_methods", None
        ) or []
        if actions and not any("generatecontent" in str(a).lower() for a in actions):
            continue
        name = str(getattr(m, "name", "")).removeprefix("models/")
        n = name.lower()
        if "gemini" not in n or any(ex in n for ex in excluded):
            continue
        vm = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        ver = float(vm.group(1)) if vm else 0.0
        if "flash-lite" in n and "preview" not in n:
            tier = 0
        elif "flash" in n and "flash-lite" not in n:
            tier = 1
        elif "pro" in n:
            tier = 2
        else:
            continue
        penalty = 2 if ("preview" in n or "exp" in n) else 0
        ranked.append(((tier, -ver, penalty), name))
    ranked.sort(key=lambda x: x[0])
    out = [name for _, name in ranked]
    if not out:
        raise RuntimeError("No suitable Gemini models discovered.")
    return out


def focus_window_by_title(title_sub: str) -> str:
    """Bring a visible Windows window matching ``title_sub`` to the foreground."""
    import pygetwindow as gw  # type: ignore

    needle = title_sub.strip().lower()
    matches = [w for w in gw.getAllWindows() if w.title and needle in w.title.lower()]
    if not matches:
        return f"No window matching {title_sub!r} found."
    win = matches[0]
    try:
        if win.isMinimized:
            win.restore()
        win.activate()
        time.sleep(0.35)
        return f"Focused window: {win.title!r}"
    except Exception as exc:
        return f"Could not focus {win.title!r}: {exc}"


def execute_tool(
    name: str,
    args: dict[str, Any],
    screen_w: int,
    screen_h: int,
    dry_run: bool = False,
) -> tuple[str, bool]:
    import pyautogui  # type: ignore
    import pyperclip  # type: ignore

    pyautogui.FAILSAFE = True

    def _px(nx: Any, ny: Any) -> tuple[int, int]:
        x = max(0, min(screen_w - 1, int(round((float(nx) / 1000.0) * screen_w))))
        y = max(0, min(screen_h - 1, int(round((float(ny) / 1000.0) * screen_h))))
        return x, y

    if name == "done":
        return str(args.get("summary", "Command done.")), True

    if name == "focus_window":
        title = str(args.get("title", "Chrome"))
        if dry_run:
            return f"[DRY-RUN] would focus window matching {title!r}", False
        return focus_window_by_title(title), False

    if name == "wait_seconds":
        sec = max(0.2, min(8.0, float(args.get("seconds", 1.5))))
        time.sleep(sec)
        return f"Waited {sec:.1f}s.", False

    if name == "click":
        x, y = _px(args.get("x", 500), args.get("y", 500))
        if dry_run:
            return f"[DRY-RUN] would click({x}, {y})", False
        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.click(x, y)
        time.sleep(0.5)
        return f"Clicked ({x}, {y}).", False

    if name == "double_click":
        x, y = _px(args.get("x", 500), args.get("y", 500))
        if dry_run:
            return f"[DRY-RUN] would double_click({x}, {y})", False
        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.doubleClick(x, y)
        time.sleep(0.55)
        return f"Double-clicked ({x}, {y}).", False

    if name == "scroll":
        amt = int(args.get("amount", -400))
        if dry_run:
            return f"[DRY-RUN] would scroll({amt})", False
        pyautogui.scroll(amt)
        time.sleep(0.35)
        return f"Scrolled {amt}.", False

    if name == "type_text":
        text = str(args.get("text", ""))
        press_enter = bool(args.get("press_enter", False))
        if dry_run:
            return f"[DRY-RUN] would type {len(text)} chars (enter={press_enter})", False
        use_paste = ("\n" in text) or any(ch in text for ch in "{}[]<>\"';\\") or len(text) > 35
        if use_paste:
            pyperclip.copy(text)
            time.sleep(0.06)
            pyautogui.hotkey("ctrl", "v")
        else:
            pyautogui.write(text, interval=0.025)
        if press_enter:
            time.sleep(0.1)
            pyautogui.press("enter")
        time.sleep(0.5)
        return f"Typed {len(text)} chars (paste={use_paste}, enter={press_enter}).", False

    if name == "press_key":
        key = str(args.get("key", "")).strip().lower()
        if dry_run:
            return f"[DRY-RUN] would press_key({key!r})", False
        if "+" in key:
            parts = [p.strip() for p in key.split("+") if p.strip()]
            pyautogui.hotkey(*parts)
        else:
            pyautogui.press(key)
        time.sleep(0.55)
        return f"Pressed {key!r}.", False

    if name == "open_url":
        url = str(args.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        if dry_run:
            return f"[DRY-RUN] would open_url({url})", False
        webbrowser.open(url)
        time.sleep(2.0)
        return f"Opened {url}.", False

    return f"Unknown tool: {name}", False


def _build_tools():
    from google.genai import types

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="focus_window",
                    description="Bring a visible Windows window to the front (e.g. 'Chrome', 'Brave', 'Visual Studio Code').",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"title": types.Schema(type="STRING")},
                        required=["title"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="click",
                    description="Click at normalized screen coordinates (0..1000).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "x": types.Schema(type="INTEGER"),
                            "y": types.Schema(type="INTEGER"),
                        },
                        required=["x", "y"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="double_click",
                    description="Double-click at normalized screen coordinates (0..1000).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "x": types.Schema(type="INTEGER"),
                            "y": types.Schema(type="INTEGER"),
                        },
                        required=["x", "y"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="scroll",
                    description="Scroll mouse wheel (negative = down, positive = up; e.g. -400).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"amount": types.Schema(type="INTEGER")},
                        required=["amount"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="type_text",
                    description="Type text or paste code reliably into the focused input/editor.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "text": types.Schema(type="STRING"),
                            "press_enter": types.Schema(type="BOOLEAN"),
                        },
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="press_key",
                    description="Press a key or hotkey combo (ctrl+t, ctrl+l, ctrl+a, ctrl+', ctrl+enter, enter, esc).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"key": types.Schema(type="STRING")},
                        required=["key"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="open_url",
                    description="Open a URL in the default browser.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"url": types.Schema(type="STRING")},
                        required=["url"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="wait_seconds",
                    description="Wait for a webpage or app to finish loading.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"seconds": types.Schema(type="NUMBER")},
                        required=["seconds"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="done",
                    description="Finish the current voice command and wait for the next command.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"summary": types.Schema(type="STRING")},
                        required=["summary"],
                    ),
                ),
            ]
        )
    ]


def listen_one_utterance(
    stop_flag: Any,
    deadline: float,
    energy_threshold: float = 0.04,
) -> Optional[bytes]:
    """Block until one full spoken command completes (1.2s pause) or deadline/stop."""
    import sounddevice as sd  # type: ignore

    sr = 16000
    chunk_s = 0.08
    block = int(sr * chunk_s)
    vad = EnergyVAD(
        sample_rate=sr,
        energy_threshold=energy_threshold,
        silence_chunks_to_end=15,  # ~1.2s pause tolerance for slow clear speech
        min_speech_chunks=4,
        start_confirm_chunks=2,
    )
    speaking_printed = False

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block) as stream:
        while not stop_flag.is_set() and time.monotonic() < deadline:
            data, _ = stream.read(block)
            pcm = (data[:, 0] * 32767.0).clip(-32768, 32767).astype(np.int16)
            for ev in vad.feed(pcm):
                if ev.kind == "speech_start" and not speaking_printed:
                    speaking_printed = True
                    print("  [MIC] Hearing you...")
                elif ev.kind == "utterance" and ev.wav_bytes:
                    return ev.wav_bytes
    return None


def call_with_fallback(
    client: Any,
    candidates: List[str],
    guard: ApiGuard,
    purpose: str,
    make_fn: Any,
    state: dict[str, int],
):
    last_err: Optional[Exception] = None
    for _ in range(min(3, len(candidates))):
        model = candidates[state["idx"]]
        try:
            resp = guard.call(model=model, purpose=purpose, fn=lambda m=model: make_fn(m))
            return resp, model
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if any(tok in msg for tok in ("503", "unavailable", "overloaded", "500", "404", "not_found")):
                if state["idx"] + 1 < len(candidates):
                    state["idx"] += 1
                    print(f"  [FALLBACK] Switching model -> {candidates[state['idx']]}")
                    continue
            raise
    assert last_err is not None
    raise last_err


def run_interactive(window_seconds: int, max_requests: int, dry_run: bool, max_steps_per_cmd: int) -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in .env.", file=sys.stderr)
        return 2

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    candidates = discover_models(client)
    model_state = {"idx": 0}
    guard = ApiGuard(max_requests=max_requests, rpm_limit=30, log_path=ROOT / "usage_log.jsonl")

    ks = KillSwitch(window_s=0.6, hard_exit=False)
    ks.start()
    raw_grab = make_mss_source(monitor_index=1)

    def safe_grab():
        try:
            return raw_grab()
        except Exception:
            try:
                from PIL import ImageGrab

                im = ImageGrab.grab()
                return np.asarray(im, dtype=np.uint8)[:, :, ::-1]
            except Exception:
                return np.zeros((1080, 1920, 3), dtype=np.uint8)

    tools = _build_tools()
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=tools, temperature=0.0)
    deadline = time.monotonic() + float(window_seconds)

    print(f"=== IceFall INTERACTIVE VOICE MODE ({window_seconds}s window) ===")
    print(f"Model: {candidates[0]} | Dry-run: {dry_run} | API cap: {max_requests}")
    print("Speak ONE command at a time slowly. Wait for [READY] before the next command.")
    print("Press Esc twice quickly to STOP immediately.\n")

    try:
        while not ks.stopped.is_set() and time.monotonic() < deadline:
            remaining = int(max(0, deadline - time.monotonic()))
            print(f"[READY] {remaining}s left — Speak your next command...")
            wav = listen_one_utterance(ks.stopped, deadline)
            if wav is None or ks.stopped.is_set():
                break

            stt_resp, _ = call_with_fallback(
                client,
                candidates,
                guard,
                "interactive_stt",
                lambda m: client.models.generate_content(
                    model=m,
                    contents=[
                        types.Part.from_bytes(data=wav, mime_type="audio/wav"),
                        "Transcribe the user's exact computer command. Output only the words.",
                    ],
                ),
                model_state,
            )
            command_text = (getattr(stt_resp, "text", "") or "").strip()
            if not command_text or len(command_text) < 3 or not any(c.isalpha() for c in command_text):
                print(f"  [IGNORED] noise/short clip: {command_text!r}")
                continue

            print(f"[HEARD] {command_text!r}")
            if command_text.lower().strip(" .!?") in {"stop", "quit", "exit"}:
                print("[STOP] Voice stop command received.")
                break

            history: List[Any] = []
            for step in range(1, max_steps_per_cmd + 1):
                if ks.stopped.is_set() or time.monotonic() >= deadline:
                    break
                img = safe_grab()
                h, w = img.shape[:2]
                jpeg = encode_frame_jpeg(img, quality=75, max_width=1024)
                prompt = (
                    f"User voice command: {command_text}\nStep {step}/{max_steps_per_cmd}."
                    if step == 1
                    else f"Continue command: {command_text}\nCheck the latest screenshot. Call done() once complete."
                )
                history.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                            types.Part(text=prompt),
                        ],
                    )
                )
                contents = history if len(history) <= 9 else [history[0], *history[-8:]]
                resp, used_model = call_with_fallback(
                    client,
                    candidates,
                    guard,
                    f"interactive_step_{step}",
                    lambda m: client.models.generate_content(model=m, contents=contents, config=cfg),
                    model_state,
                )
                if resp.candidates and resp.candidates[0].content:
                    history.append(resp.candidates[0].content)

                fcs = getattr(resp, "function_calls", None) or []
                if not fcs:
                    print(f"  [INFO] {(getattr(resp, 'text', '') or '').strip()}")
                    break

                resp_parts = []
                finished_cmd = False
                for fc in fcs:
                    fname = str(fc.name)
                    fargs = dict(fc.args or {})
                    short = {
                        k: (f"<{len(str(v))} chars>" if k == "text" and len(str(v)) > 50 else v)
                        for k, v in fargs.items()
                    }
                    print(f"  [ACTION] {fname}({short})")
                    res_msg, is_done = execute_tool(fname, fargs, w, h, dry_run=dry_run)
                    print(f"    -> {res_msg}")
                    resp_parts.append(
                        types.Part.from_function_response(name=fname, response={"result": res_msg})
                    )
                    if is_done:
                        finished_cmd = True
                if finished_cmd:
                    break
                history.append(types.Content(role="user", parts=resp_parts))
            print()
    finally:
        ks.stop()

    print(f"=== SESSION ENDED (API calls used: {guard.request_count}/{max_requests}) ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="IceFall 240s interactive voice command agent.")
    parser.add_argument("--window-seconds", type=int, default=240)
    parser.add_argument("--max-requests", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        return run_interactive(
            window_seconds=args.window_seconds,
            max_requests=args.max_requests,
            dry_run=args.dry_run,
            max_steps_per_cmd=args.max_steps,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
