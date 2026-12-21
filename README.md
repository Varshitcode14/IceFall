# IceFall (`skydive-ot`) — Decoupled Sub-Second Computer-Use Agent Prototype

[![GitHub](https://img.shields.io/badge/repo-Varshitcode14%2FIceFall-blue)](https://github.com/Varshitcode14/IceFall)
[![Tests](https://img.shields.io/badge/tests-23%20passed-brightgreen)](#1-run-all-tests-zero-api-calls)
[![Python](https://img.shields.io/badge/python-3.12-3776AB)](requirements.txt)
[![Demo](https://img.shields.io/badge/demo-watch%20video-red)](https://drive.google.com/file/d/1NPbXvzWGRwg7mn9jPLWj4BMWei3v-Ixi/view?usp=sharing)

An open-source, benchmarked computer-use AI agent built for the **Scogo AI *"Put OpenAI's SkyDive to Operation Theater"*** engineering challenge.

### Submission Documents
* **Architecture & Implementation Approach:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
* **Performance Benchmarks & Findings:** [`BENCHMARKS.md`](BENCHMARKS.md)
* **Working Demo Video:** [Watch on Google Drive](https://drive.google.com/file/d/1NPbXvzWGRwg7mn9jPLWj4BMWei3v-Ixi/view?usp=sharing)
* **Challenges Faced & Solutions (Word):** [`Challenges_Faced_and_Solutions_Varshit.docx`](Challenges_Faced_and_Solutions_Varshit.docx)

Instead of the traditional sequential loop (`capture → send → wait → execute`), **IceFall** decouples **perception**, **intent listening**, **inference**, and **execution** into four concurrent `asyncio` loops — cutting latency, eliminating wasted idle inference, and preventing stale misclicks **without changing the underlying model**.

---

## Real Live Measurements (Windows PC, Same Network)

| Transport Path | Model | Observed TTFA | Notes |
|---|---|---:|---|
| 2-step HTTP (`STT → Infer`) | `gemini-3.5-flash-lite` | `1,406 – 14,922 ms` | Separate STT (`1.4–6.2s`) + duplicate frame re-inference stalled 15 RPM |
| 1-shot Fused HTTP (`Audio + Screen`) | `gemini-3.5-flash-lite` | `~3,266 ms` | Eliminated STT round-trip, halved API calls |
| **Persistent WebSocket (Gemini Live)** | **`gemini-3.1-flash-live-preview`** | **`750 ms`** | `bidiGenerateContent` tool call (`< 1s`!), native VAD + barge-in |
| Persistent WebSocket (Gemini Live) | `gemini-3.8-live` | **`766 ms`** | `bidiGenerateContent` tool call (`< 1s`!) |
| Persistent WebSocket (Gemini Live) | `gemini-2.5-flash-native-audio-latest` | `1,297 ms` | Fastest handshake (`1,078 ms`) |

> **Key takeaway:** Stateless HTTP streaming bottoms out around `~1.4s` (text) and `~3.2s` (fused audio+screen) due to request/STT overhead. Breaking **`< 1s` end-to-end with live voice + screen** requires a **persistent bidirectional WebSocket** (Gemini Live `bidiGenerateContent`) with direct tool calling.

---

## Controlled Ablation Benchmark (`seed=42`, `trials=60`, same model latency distribution)

| Variant | P50 TTFA (ms) | P95 TTFA (ms) | Stale Abort % | Misclick % | Tokens/min |
|---|---:|---:|---:|---:|---:|
| `sequential_baseline` | 1299.7 | 2440.7 | 0.0% | 25.0% | 15,900.0 |
| `+conflating_and_diff_gate` | 1136.4 | 2268.6 | 0.0% | 25.0% | 15,900.0 |
| `+early_dispatch_parser` | 578.6 | 1660.3 | 0.0% | 25.0% | 14,250.0 |
| `+stale_click_guard` | 578.6 | 1660.3 | 25.0% | 0.0% | 14,250.0 |
| **`decoupled_full`** | **560.4** | **641.8** | **20.0%** | **0.0%** | **8,850.0** |

* **P50 TTFA:** `1299.7 ms → 560.4 ms` (**−739.3 ms, 2.32× faster**, `< 1s`)
* **P95 TTFA:** `2440.7 ms → 641.8 ms` (**−1798.9 ms, 3.80× faster**)
* **Misclick Rate:** `25.0% → 0.0%`
* **Token Burn:** `15,900 → 8,850 tok/min` (**44.3% reduction**)

---

## How the 4 Core Challenges Were Solved

| Challenge | Solution in IceFall | Module |
|---|---|---|
| **1. Backpressure (30 FPS screen vs slow model)** | **1-slot conflating frame buffer** (overwrites stale frames, zero FIFO queue) + pure-NumPy downscaled **`DiffGate`** | [`src/perception/frame_buffer.py`](src/perception/frame_buffer.py) |
| **2. UI changes while generating click coords** | **`StaleClickGuard`**: hashes/diffs the target ROI around `(x, y)` against the latest frame before clicking; aborts & triggers re-inference if changed | [`src/execution/stale_guard.py`](src/execution/stale_guard.py) |
| **3. Mid-sentence instruction changes** | Monotonic **`intent_version`** + `asyncio` task cancellation + flush of queued actions from older versions; native Gemini Live barge-in in WebSocket mode | [`src/inference/intent.py`](src/inference/intent.py), [`src/inference/agent.py`](src/inference/agent.py) |
| **4. Continuous awareness without burning credits** | **Idle gating** (`visual delta > threshold AND active intent`), diff-gated video heartbeat, prompt/connection reuse, and **`ApiGuard`** (`--max-requests` cap, RPM window, 429 backoff, `usage_log.jsonl`) | [`src/inference/api_guard.py`](src/inference/api_guard.py), [`src/inference/agent.py`](src/inference/agent.py) |
| **Early Command Execution** | **`IncrementalCommandParser`** dispatches `click(x, y)` the exact millisecond its closing `}` arrives instead of waiting for trailing tokens | [`src/inference/stream_parser.py`](src/inference/stream_parser.py) |
| **Safety Kill Switch** | Global **double-`Esc`** emergency stop (`0.6s` window) + `dry-run` mode + `120s` Live API audio+video session limit | [`src/execution/kill_switch.py`](src/execution/kill_switch.py), [`src/inference/live_voice.py`](src/inference/live_voice.py) |

### Bugs Found & Fixed During Real Desktop Testing
* Removed a forced `4.0s` inter-request sleep in `ApiGuard` (kept the sliding-window 15 RPM cap so consecutive calls fire immediately).
* Eliminated `asyncio.QueueFull` spam in mic capture using drop-oldest backpressure + background transcription tasks.
* Fixed synchronous `for chunk in stream:` blocking the `asyncio` event loop by reading chunks via `asyncio.to_thread`.
* Removed unsupported `thinking_budget=0` on `gemini-3.5-flash-lite` (`400 INVALID_ARGUMENT`).
* Stopped duplicate background frame re-inference per `intent_version` and fixed placeholder `"voice_vN"` re-infer on stale aborts.
* Added hotkey support (`ctrl+t`, `ctrl+l`, `alt+f4`, `win`, `enter`), visible smooth `moveTo`, video heartbeat/error logs, and normalized `0..1000 → screen pixel` coordinate rescaling (verified 1:1 DPI: `1920×1080`).

---

## Architecture & Project Structure

```text
IceFall/
├── src/
│   ├── perception/
│   │   ├── frame_buffer.py        # 1-slot conflating buffer, DiffGate, mss capture loop
│   │   └── audio_input.py         # sounddevice 16kHz mic capture + RMS EnergyVAD
│   ├── inference/
│   │   ├── api_guard.py           # Request cap, sliding RPM window, 429 backoff, JSONL log
│   │   ├── baseline_sequential.py # Traditional sequential baseline loop
│   │   ├── intent.py              # intent_version manager + mock speech stream
│   │   ├── stream_parser.py       # Incremental JSON parser for early dispatch
│   │   ├── streaming_client.py    # Non-blocking Gemini HTTP stream + 1-shot fused audio+screen
│   │   ├── live_voice.py          # Gemini Live session limits & interruption bridge
│   │   └── agent.py               # Decoupled concurrent agent + ablation flags
│   └── execution/
│       ├── kill_switch.py         # Global double-Esc emergency kill switch
│       ├── stale_guard.py         # frame_id + ROI SHA-256 staleness guard
│       └── executor.py            # ActionExecutor + hotkeys + Recording/PyAutoGUI backends
├── scripts/
│   ├── discover_models.py         # Dynamic API model discovery -> config.yaml + smoke test
│   ├── run_live.py                # HTTP streaming runner (--mode sim | dry-run | live, --voice)
│   ├── run_gemini_live.py         # Persistent Gemini Live WebSocket runner (voice + video)
│   ├── run_reliable.py            # Multi-step coding/browser agent (clipboard paste, g++, VS Code)
│   └── run_interactive_voice.py   # 240s turn-by-turn voice runner with focus_window
├── benchmarks/
│   ├── harness.py                 # Sequential vs Decoupled ablation benchmark
│   ├── results.json               # Fixed-seed reproducible benchmark output
│   └── test_ui/index.html         # Moving target + focus-stealing popup + delayed layout shift
├── tests/                         # 23 offline unit & integration tests
├── ARCHITECTURE.md                # Detailed architecture & concurrent loop design
├── BENCHMARKS.md                  # Full benchmark methodology & findings
└── Challenges_Faced_and_Solutions_Varshit.docx
```

---

## Complete Quickstart (Step-by-Step)

### Setup (One Time)
```powershell
git clone https://github.com/Varshitcode14/IceFall.git
cd IceFall
pip install -r requirements.txt
pip install sounddevice
```
*(Python 3.12 recommended on Windows. If you have multiple Python installs, call your Python 3.12 executable directly.)*

### 1. Run All Tests (Zero API Calls)
```powershell
python -m pytest -v tests
```
Expected: **`23 passed`**

### 2. Run the Controlled Ablation Benchmark (Zero API Calls)
```powershell
python benchmarks/harness.py --seed 42 --trials 60
```
Outputs the 5-row comparison table and updates `benchmarks/results.json`.

### 3. Try the Safe Simulated Live Demo (Zero API Calls)
```powershell
python scripts/run_live.py --mode sim
```
Demonstrates mid-sentence cancellation, early dispatch, and measured TTFA in the terminal without touching your mouse or API quota.

### 4. Open the Dynamic UI Testbed
Open `benchmarks/test_ui/index.html` in your browser (add `?seed=42&auto=1` for automatic popups and delayed layout shifts).

### 5. Connect Your Gemini API Key (For Real Voice & Screen)
```powershell
copy .env.example .env
notepad .env   # set GEMINI_API_KEY=... (gitignored; never committed)
python scripts/discover_models.py --smoke-test --max-requests 1
```

### 6. Run the Live Agent on Your Desktop

**Fastest — Persistent Gemini Live WebSocket (recommended, `< 1s` tool calls):**
```powershell
# Safe dry-run first (prints [HEARD], [VIDEO], [DRY-RUN EXEC], [LATENCY] — does NOT click)
python scripts/run_gemini_live.py --mode dry-run --voice

# Live desktop control (moves cursor, clicks, types, hotkeys: ctrl+t, ctrl+l, win, alt+f4)
python scripts/run_gemini_live.py --mode live --voice
```

**Alternative — HTTP Streaming / 1-Shot Fused Audio+Screen:**
```powershell
python scripts/run_live.py --mode dry-run --voice --max-requests 40
python scripts/run_live.py --mode live --voice --max-requests 40
```

**Emergency Stop (any live mode):** Press **`Esc` twice quickly** (within `0.6s`), type `stop`, or press `Ctrl + C`.

*(Every live run logs real latency events to `benchmarks/live_latency.jsonl` and API usage to `usage_log.jsonl` — both are gitignored.)*

---

## Honest Limitations
* **Prototype scope:** Multi-step desktop workflows (e.g., *"open app, close another, write and send an email"*) are still fragile on general screen-space models without OS accessibility trees/DOM grounding and human-in-the-loop confirmation prompts for destructive actions.
* **Live API caps:** Audio+video sessions auto-close at `120s` (documented free-tier cap); video streams at `1 FPS` (`768×768` recommended) with diff gating + 3s heartbeat.
* **Secrets:** `.env`, `usage_log.jsonl`, and `benchmarks/live_latency.jsonl` are excluded in `.gitignore`. No model names are hardcoded — both HTTP and Live runners discover models dynamically via the API.

---

## Author
Built by **Varshit** (4th Year, IIT Bhubaneswar) — [GitHub](https://github.com/Varshitcode14/IceFall).
