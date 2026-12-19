# Phase 0 Report — `skydive-ot`

## What Was Built
Project path: `C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot` (used the exact path specified in the prompt rather than creating a separate Desktop folder).

Scaffolded layout:
- `src/perception/`, `src/inference/`, `src/execution/`, `benchmarks/`, `tests/`, `scripts/`
- `.gitignore` — excludes `.env`, `.env.*` (except `.env.example`), `venv/`, `__pycache__/`, `usage_log.jsonl`, logs, IDE files. Verified with `git check-ignore -v .env` and `git check-ignore -v usage_log.jsonl`.
- `.env.example` — template showing `GEMINI_API_KEY=...`.
- `requirements.txt` — `google-genai`, `python-dotenv`, `PyYAML`, `mss`, `pyautogui`, `pynput`, `pillow`, `numpy`, `pytest`.
- `src/execution/kill_switch.py` — `DoubleEscDetector` state machine + `KillSwitch` (`pynput` global listener, stops agent when `Esc` is pressed twice within `0.6s`).
- `src/inference/api_guard.py` — `ApiGuard` enforcing `--max-requests` cap (default `20`), RPM rate limiting, exponential backoff on HTTP `429` / quota errors, and `usage_log.jsonl` logging (never logs API keys).
- `scripts/discover_models.py` — lists available Gemini models via `google-genai`, picks the fastest image-capable Flash-Lite / Flash model (no hardcoded model names), writes `config.yaml`, and runs 1 smoke-test `generate_content` call under `ApiGuard` when `--smoke-test` is passed.
- `tests/test_kill_switch.py` — 4 unit tests for single/double/outside-window `Esc` and callback deduplication.
- `tests/test_api_guard.py` — 2 unit tests for JSONL logging, `--max-requests` cap, and 429 retry/backoff.
- Initialized `git` repository (no commits yet; `.gitignore` verified first).

## How I Run It
One exact command (Phase 0 unit tests):
```powershell
Set-Location "C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot"; & "C:\Users\K KIRAN KUMAR\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -v tests
```

Model discovery + 1 smoke-test call (once `.env` has `GEMINI_API_KEY`):
```powershell
Set-Location "C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot"; & "C:\Users\K KIRAN KUMAR\AppData\Local\Programs\Python\Python312\python.exe" scripts/discover_models.py --smoke-test --max-requests 1
```

## Expected Output
- `pytest`: `6 passed` with zero errors.
- `discover_models.py`: prints `Selected model: <discovered-model>`, `Top 5 candidates: [...]`, `Wrote config to: ...\config.yaml`, `Smoke test response: 'OK'`, `API calls used (generate_content): 1`.

## Actual Output
`pytest` (run with Windows CPython 3.12.2):
```text
============================= test session starts =============================
platform win32 -- Python 3.12.2, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\K KIRAN KUMAR\AppData\Local\Programs\Python\Python312\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot
plugins: anyio-4.13.0, langsmith-0.8.7
collecting ... collected 6 items

tests/test_api_guard.py::test_api_guard_logs_and_enforces_cap PASSED     [ 16%]
tests/test_api_guard.py::test_api_guard_retries_on_429 PASSED            [ 33%]
tests/test_kill_switch.py::test_single_esc_does_not_trigger PASSED       [ 50%]
tests/test_kill_switch.py::test_double_esc_within_window_triggers PASSED [ 66%]
tests/test_kill_switch.py::test_double_esc_outside_window_does_not_trigger PASSED [ 83%]
tests/test_kill_switch.py::test_kill_switch_runs_callbacks_once PASSED   [100%]

============================== 6 passed in 1.21s ==============================
```

`git check-ignore`:
```text
.gitignore:2:.env	.env
.gitignore:16:usage_log.jsonl	usage_log.jsonl
```

## Blockers Found in Phase 0
1. **Drive `C:` is full (~0.059 GB free)** — creating `venv` (even `--system-site-packages`) and installing `mss`, `pyautogui`, and `pynput` failed with `OSError: [Errno 28] No space left on device`. Note: `D:` has `91.89 GB` free and `E:` has `104.6 GB` free. Your Windows Python 3.12 already has `google-genai 1.75.0`, `numpy 1.26.4`, `pillow 13.0.0`, `pytest 9.1.1`, `python-dotenv 1.1.0`, and `PyYAML 6.0.3` installed. (Also note: default `python` on PATH is MSYS2 Python 3.14, which has no PyPI wheels for `pillow`; always use `py -3.12` / Python 3.12.)
2. **`.env` does not exist yet** in the project folder (`DOTENV_EXISTS=False`, `ENV_VAR_SET=False`), so `scripts/discover_models.py --smoke-test` was not executed.

## API Calls Used
- **0** (`generate_content` calls: `0`; `models.list` calls: `0`).

## GitHub Repo Candidates (No Fork/Choice Made Yet)
1. **`lymvista/DeskDive`** — Lightweight Rust-based Skydive alternative with sub-6ms 1080p capture, double-Escape brake, MCP server, and multi-model support.
   - *Assessment:* Great engineering reference for capture speed and safety brakes, but written in Rust (adds build overhead vs. our Python async prototype) and not structured as a sequential-vs-decoupled latency benchmark.
2. **`walidboulanouar/freefall`** — Python + Swift voice-and-screen computer-use agent with dry-run mode, double-Escape kill switch, and Gemini/OpenAI/Anthropic adapters.
   - *Assessment:* Closest conceptually to our Python prototype and safety model, though more macOS-oriented and lacks a formal P50/P95 TTFA benchmark harness.
3. **`AAH20/agent-webrtc-stream`** — Low-latency 60fps WebRTC video streaming pipeline with Cubic Bézier mouse kinematics.
   - *Assessment:* Strong reference if we later swap local capture (`mss`/`dxcam`) for WebRTC transport, but focused only on the streaming transport layer rather than incremental parsing, stale-click guards, or `intent_version` cancellation.
