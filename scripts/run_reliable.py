"""Reliable multi-step desktop & coding agent for IceFall (skydive-ot).

Trades raw sub-second speed for HIGH accuracy on real multi-step workflows:
  - Example 1: "Open VS Code, create skydive-demo.cpp with a palindrome check
                and test case, compile and run it."
  - Example 2: "Open a new tab in the browser, search for openai skydive, open
                the first result."
  - Example 3: "Open an online C++ compiler, paste palindrome code, and run it."

Uses a closed-loop perceive -> tool_call -> verify cycle with:
  - Fresh screenshot after every GUI action (mss)
  - Clipboard paste (ctrl+v) for code so VS Code auto-brackets never break it
  - Native tools: write_file, open_in_vscode, run_shell, open_url, click,
    double_click, type_text, press_key, wait_seconds, done
  - Double-Esc emergency kill switch & ApiGuard request cap
  - Dynamic model discovery (no hardcoded model names)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.execution.kill_switch import KillSwitch  # noqa: E402
from src.inference.api_guard import ApiGuard  # noqa: E402
from src.inference.streaming_client import encode_frame_jpeg  # noqa: E402
from src.perception.frame_buffer import make_mss_source  # noqa: E402

WORK_DIR = ROOT / "demo_output"

SYSTEM_PROMPT = (
    "You are IceFall (Reliable Mode), a precise Windows computer-use and coding agent. "
    "You receive a fresh screenshot (1920x1080 normalized to 0..1000: x=0 left, x=1000 right, "
    "y=0 top, y=1000 bottom) after every step.\n"
    "Follow the user's multi-step goal carefully, ONE step or small logical batch at a time:\n"
    "- Prefer reliable native tools when appropriate:\n"
    "  * To create code files (e.g. skydive-demo.cpp), use write_file + open_in_vscode.\n"
    "  * To compile/run code (e.g. g++ skydive-demo.cpp -o skydive-demo.exe && .\\skydive-demo.exe), "
    "use run_shell.\n"
    "  * To paste code into a browser/editor box, click the editor box first, then use "
    "press_key('ctrl+a'), then type_text(code) (which uses clipboard paste automatically for code!).\n"
    "  * To open a new browser tab, use press_key('ctrl+t'). To focus address bar, use press_key('ctrl+l').\n"
    "  * To open a website directly, use open_url(url).\n"
    "  * For GUI buttons/links, look carefully at the LATEST screenshot and call click(x, y).\n"
    "  * After opening an app or page, call wait_seconds(1.5) if it is still loading.\n"
    "- When the goal is fully achieved and verified in the latest screenshot/output, call done(summary)."
)

_BLOCKED_SHELL_PATTERNS = (
    "rm -rf",
    "format ",
    "del /s",
    "rd /s",
    "rmdir /s",
    "shutdown",
    "restart-computer",
    "remove-item -recurse -force c:\\",
)


def is_safe_shell_command(cmd: str) -> bool:
    low = cmd.lower().strip()
    return bool(low) and not any(pat in low for pat in _BLOCKED_SHELL_PATTERNS)


def discover_reliable_models(client: Any) -> List[str]:
    """Return ranked fast & capable Flash models for reliable tool calling."""
    candidates: List[tuple[tuple[int, float, int], str]] = []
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
        # Prefer stable flash-lite (no hardcoded names, fast & low 503), then full Flash
        if "flash-lite" in n and "preview" not in n:
            tier = 0
        elif "flash" in n and "flash-lite" not in n:
            tier = 1
        elif "pro" in n:
            tier = 2
        else:
            continue
        penalty = 2 if ("preview" in n or "exp" in n) else 0
        candidates.append(((tier, -ver, penalty), name))
    candidates.sort(key=lambda x: x[0])
    ordered = [name for _, name in candidates]
    if not ordered:
        raise RuntimeError("No suitable Gemini model discovered.")
    return ordered


def discover_reliable_model(client: Any) -> str:
    return discover_reliable_models(client)[0]


def _resolve_safe_path(rel_path: str) -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    p = Path(rel_path)
    target = (WORK_DIR / p.name).resolve() if not p.is_absolute() else p.resolve()
    root_resolved = ROOT.resolve()
    if root_resolved not in target.parents and target != root_resolved:
        target = (WORK_DIR / p.name).resolve()
    return target


def execute_tool(
    name: str,
    args: dict[str, Any],
    screen_w: int,
    screen_h: int,
    dry_run: bool = False,
) -> tuple[str, bool]:
    """Execute one tool call. Returns ``(result_message, should_stop)``."""
    import pyautogui  # type: ignore
    import pyperclip  # type: ignore

    pyautogui.FAILSAFE = True

    def _px(nx: Any, ny: Any) -> tuple[int, int]:
        x = max(0, min(screen_w - 1, int(round((float(nx) / 1000.0) * screen_w))))
        y = max(0, min(screen_h - 1, int(round((float(ny) / 1000.0) * screen_h))))
        return x, y

    if name == "done":
        return str(args.get("summary", "Task completed.")), True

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
        time.sleep(0.45)
        return f"Clicked ({x}, {y}).", False

    if name == "double_click":
        x, y = _px(args.get("x", 500), args.get("y", 500))
        if dry_run:
            return f"[DRY-RUN] would double_click({x}, {y})", False
        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.doubleClick(x, y)
        time.sleep(0.6)
        return f"Double-clicked ({x}, {y}).", False

    if name == "type_text":
        text = str(args.get("text", ""))
        press_enter = bool(args.get("press_enter", False))
        if dry_run:
            return f"[DRY-RUN] would type {len(text)} chars", False
        # Use clipboard paste for multi-line or code/special characters (avoids auto-brace issues!)
        use_paste = ("\n" in text) or any(ch in text for ch in "{}[]<>\"';\\") or len(text) > 40
        if use_paste:
            pyperclip.copy(text)
            time.sleep(0.05)
            pyautogui.hotkey("ctrl", "v")
        else:
            pyautogui.write(text, interval=0.02)
        if press_enter:
            time.sleep(0.08)
            pyautogui.press("enter")
        time.sleep(0.35)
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
        time.sleep(0.45)
        return f"Pressed {key!r}.", False

    if name == "open_url":
        url = str(args.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        if dry_run:
            return f"[DRY-RUN] would open_url({url})", False
        webbrowser.open(url)
        time.sleep(1.8)
        return f"Opened {url}.", False

    if name == "write_file":
        rel = str(args.get("path", "skydive-demo.cpp"))
        content = str(args.get("content", ""))
        target = _resolve_safe_path(rel)
        if dry_run:
            return f"[DRY-RUN] would write {len(content)} bytes to {target}", False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {target}.", False

    if name == "open_in_vscode":
        rel = str(args.get("path", "skydive-demo.cpp"))
        target = _resolve_safe_path(rel)
        if dry_run:
            return f"[DRY-RUN] would open {target} in VS Code", False
        subprocess.Popen(
            ["code", str(target)],
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.5)
        return f"Opened {target} in VS Code.", False

    if name == "run_shell":
        cmd = str(args.get("command", "")).strip()
        if not is_safe_shell_command(cmd):
            return f"Blocked unsafe command: {cmd!r}", False
        if dry_run:
            return f"[DRY-RUN] would run shell: {cmd}", False
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(WORK_DIR),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return f"exit={proc.returncode}\n{out[:1500]}", False

    return f"Unknown tool: {name}", False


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
                    name="type_text",
                    description="Type text or paste code reliably into the focused element.",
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
                    description="Press key or hotkey combo (win, win+d, ctrl+t, ctrl+l, ctrl+a, ctrl+s, enter, alt+f4).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"key": types.Schema(type="STRING")},
                        required=["key"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="wait_seconds",
                    description="Wait for an app or webpage to finish loading.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"seconds": types.Schema(type="NUMBER")},
                        required=["seconds"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="open_url",
                    description="Open a URL in the default web browser.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"url": types.Schema(type="STRING")},
                        required=["url"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="write_file",
                    description="Create or overwrite a code/text file inside demo_output/.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={
                            "path": types.Schema(type="STRING"),
                            "content": types.Schema(type="STRING"),
                        },
                        required=["path", "content"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="open_in_vscode",
                    description="Open a file from demo_output/ inside VS Code.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"path": types.Schema(type="STRING")},
                        required=["path"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="run_shell",
                    description="Run a compile/run command inside demo_output/ (e.g. g++ ... && .\\a.exe).",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"command": types.Schema(type="STRING")},
                        required=["command"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="done",
                    description="Call when the user's goal is completely finished and verified.",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"summary": types.Schema(type="STRING")},
                        required=["summary"],
                    ),
                ),
            ]
        )
    ]


def record_voice_command(client: Any, model: str, guard: ApiGuard, seconds: float = 5.0) -> str:
    """Record a single spoken task via microphone and transcribe it."""
    import numpy as np
    import sounddevice as sd  # type: ignore
    from google.genai import types
    from src.perception.audio_input import pcm_to_wav_bytes

    sr = 16000
    print(f"[VOICE] Listening for {seconds:.0f}s... Speak your full task now!")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    pcm = (audio[:, 0] * 32767.0).clip(-32768, 32767).astype(np.int16)
    wav = pcm_to_wav_bytes(pcm, sr)
    resp = guard.call(
        model=model,
        purpose="reliable_voice_stt",
        fn=lambda: client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=wav, mime_type="audio/wav"),
                "Transcribe the user's exact computer task clearly. Output only the words.",
            ],
        ),
    )
    text = (getattr(resp, "text", "") or "").strip()
    print(f"[VOICE] Heard: {text!r}")
    return text


def run_task(
    goal: str,
    max_steps: int = 12,
    max_requests: int = 25,
    dry_run: bool = False,
    voice: bool = False,
    voice_seconds: float = 6.0,
) -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in .env.", file=sys.stderr)
        return 2

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model_candidates = discover_reliable_models(client)
    model_idx = 0
    model = model_candidates[model_idx]
    guard = ApiGuard(max_requests=max_requests, rpm_limit=30, log_path=ROOT / "usage_log.jsonl")

    if voice and not goal:
        goal = record_voice_command(client, model, guard, seconds=voice_seconds)
    if not goal:
        print("ERROR: No task provided.", file=sys.stderr)
        return 2

    ks = KillSwitch(window_s=0.6, hard_exit=False)
    ks.start()
    raw_grab = make_mss_source(monitor_index=1)

    def safe_grab():
        try:
            return raw_grab()
        except Exception:
            try:
                import numpy as np
                from PIL import ImageGrab

                im = ImageGrab.grab()
                return np.asarray(im, dtype=np.uint8)[:, :, ::-1]
            except Exception:
                import numpy as np

                return np.zeros((1080, 1920, 3), dtype=np.uint8)

    grab = safe_grab
    tools = _build_tools()
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=tools,
        temperature=0.0,
    )

    print(f"=== IceFall RELIABLE MODE (model={model}, dry_run={dry_run}) ===")
    print(f"Goal: {goal}")
    print(f"Workspace: {WORK_DIR}")
    print("Press Esc twice quickly to STOP immediately.\n")

    history: List[Any] = []
    t_all = time.monotonic()

    try:
        for step in range(1, max_steps + 1):
            if ks.stopped.is_set():
                print("[STOP] Kill switch triggered.")
                break

            img = grab()
            h, w = img.shape[:2]
            jpeg = encode_frame_jpeg(img, quality=75, max_width=1024)
            prompt = (
                f"Goal: {goal}\nStep {step}/{max_steps}. Choose the next best tool call."
                if step == 1
                else f"Step {step}/{max_steps}. Check the latest screenshot and continue toward: {goal}"
            )
            user_content = types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                    types.Part(text=prompt),
                ],
            )
            history.append(user_content)
            # Keep context bounded: keep initial goal + latest 4 turns
            contents = history if len(history) <= 9 else [history[0], *history[-8:]]

            t_call = time.monotonic()
            resp = None
            last_err: Optional[Exception] = None
            for attempt in range(min(3, len(model_candidates))):
                try:
                    resp = guard.call(
                        model=model,
                        purpose=f"reliable_step_{step}",
                        fn=lambda m=model: client.models.generate_content(
                            model=m,
                            contents=contents,
                            config=cfg,
                        ),
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    if any(tok in msg for tok in ("503", "unavailable", "overloaded", "500", "404", "not_found")):
                        if model_idx + 1 < len(model_candidates):
                            model_idx += 1
                            model = model_candidates[model_idx]
                            print(f"  [FALLBACK] transient server error -> switching to {model}")
                            continue
                    raise
            if resp is None:
                assert last_err is not None
                raise last_err
            dt_ms = (time.monotonic() - t_call) * 1000.0

            cand_content = resp.candidates[0].content if resp.candidates else None
            if cand_content is not None:
                history.append(cand_content)

            fcs = getattr(resp, "function_calls", None) or []
            if not fcs:
                text = (getattr(resp, "text", "") or "").strip()
                print(f"[STEP {step}] ({dt_ms:.0f}ms) model reply: {text}")
                if text:
                    break
                continue

            response_parts = []
            stopped_done = False
            for fc in fcs:
                name = str(fc.name)
                args = dict(fc.args or {})
                short_args = {
                    k: (f"<{len(str(v))} chars>" if k == "content" and len(str(v)) > 60 else v)
                    for k, v in args.items()
                }
                print(f"[STEP {step}] ({dt_ms:.0f}ms) {name}({short_args})")
                result_msg, done_flag = execute_tool(name, args, w, h, dry_run=dry_run)
                print(f"  -> {result_msg}")
                response_parts.append(
                    types.Part.from_function_response(
                        name=name,
                        response={"result": result_msg},
                    )
                )
                if done_flag:
                    stopped_done = True

            if stopped_done:
                total_s = time.monotonic() - t_all
                print(f"\n=== DONE in {step} steps ({total_s:.1f}s, {guard.request_count} API calls) ===")
                return 0

            history.append(types.Content(role="user", parts=response_parts))
    finally:
        ks.stop()

    print(f"\nFinished ({guard.request_count} API calls).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="IceFall reliable multi-step desktop & coding agent.")
    parser.add_argument("goal", nargs="*", help="Task description (or use --voice)")
    parser.add_argument("--voice", action="store_true", help="Record task from microphone")
    parser.add_argument("--voice-seconds", type=float, default=6.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-requests", type=int, default=25)
    args = parser.parse_args()
    goal_str = " ".join(args.goal).strip()
    try:
        return run_task(
            goal=goal_str,
            max_steps=args.max_steps,
            max_requests=args.max_requests,
            dry_run=args.dry_run,
            voice=args.voice,
            voice_seconds=args.voice_seconds,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
