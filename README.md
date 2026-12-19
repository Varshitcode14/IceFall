# IceFall (`skydive-ot`) — Decoupled Sub-Second Computer-Use Agent Prototype

[![GitHub](https://img.shields.io/badge/repo-Varshitcode14%2FIceFall-blue)](https://github.com/Varshitcode14/IceFall)
[![Tests](https://img.shields.io/badge/tests-20%20passed-brightgreen)](#1-run-all-tests-zero-api-calls)
[![Python](https://img.shields.io/badge/python-3.12-3776AB)](requirements.txt)

An open-source, benchmarked computer-use agent prototype comparing the traditional **sequential loop** (`capture → send → wait → execute`) against a **decoupled concurrent architecture** (`observe ∥ listen ∥ infer ∥ execute`) using the **same underlying model**.

> Built as a clean, reproducible response to the Scogo AI *"Put OpenAI's SkyDive to Operation Theater"* engineering challenge.

## Real Live Measurements on Windows (Same PC, Same Network)

| Transport Path | Model | Observed TTFA | Notes |
|---|---|---:|---|
| 2-step HTTP (`STT → Infer`) | `gemini-3.5-flash-lite` | `1,406 – 14,922 ms` | Separate STT (`1.4–6.2s`) + duplicate frame re-inference stalled RPM |
| 1-shot Fused HTTP (`Audio + Screen`) | `gemini-3.5-flash-lite` | `~3,266 ms` | Eliminated STT round-trip, halved API calls |
| **Persistent WebSocket (Gemini Live)** | `gemini-3.1-flash-live-preview` | **`750 ms`** | `bidiGenerateContent` tool call, native VAD + barge-in (**`< 1s`!**) |
| Persistent WebSocket (Gemini Live) | `gemini-3.8-live` | **`766 ms`** | `bidiGenerateContent` tool call |
| Persistent WebSocket (Gemini Live) | `gemini-2.5-flash-native-audio-latest` | `1,297 ms` | Fastest handshake (`1,078 ms`) |

## Key Results (`seed=42`, `trials=60`, same model latency distribution)

| Variant | P50 TTFA (ms) | P95 TTFA (ms) | Stale Abort % | Misclick % | Tokens/min |
|---|---:|---:|---:|---:|---:|
| `sequential_baseline` | 1299.7 | 2440.7 | 0.0% | 25.0% | 15,900.0 |
| `+conflating_and_diff_gate` | 1136.4 | 2268.6 | 0.0% | 25.0% | 15,900.0 |
| `+early_dispatch_parser` | 578.6 | 1660.3 | 0.0% | 25.0% | 14,250.0 |
| `+stale_click_guard` | 578.6 | 1660.3 | 25.0% | 0.0% | 14,250.0 |
| **`decoupled_full`** | **560.4** | **641.8** | **20.0%** | **0.0%** | **8,850.0** |

* **P50 Time-to-First-Action (TTFA):** `1299.7 ms → 560.4 ms` (**−739.3 ms, 2.32× faster** — under 1s).
* **P95 TTFA:** `2440.7 ms → 641.8 ms` (**−1798.9 ms, 3.80× faster**).
* **Misclick Rate:** `25.0% → 0.0%` via ROI hash verification.
* **Token Usage:** `15,900 → 8,850 tok/min` (**44.3% reduction**) via idle gating + diff gating.

### Per-Module Contribution
1. **Conflating Frame Buffer + Diff Gate** (`src/perception/frame_buffer.py`) — removes cold capture & transport lag (−163 ms P50) and eliminates backpressure by overwriting stale frames in a 1-slot buffer.
2. **Incremental Streaming Parser / Early Dispatch** (`src/inference/stream_parser.py`) — dispatches `click(x, y)` the millisecond the JSON object closes instead of waiting for trailing tokens (−558 ms P50).
3. **Stale-Click ROI Guard** (`src/execution/stale_guard.py`) — compares a SHA-256 + diff score of the target ROI against the latest frame before clicking; drops misclicks from **25% → 0%**.
4. **`intent_version` Cancellation + Idle Gating** (`src/inference/intent.py`, `src/inference/agent.py`) — cancels in-flight inference when the user changes instructions mid-sentence (−1019 ms P95) and skips inference when idle (−44.3% total tokens/min).
5. **Safety First** (`src/execution/kill_switch.py`) — global double-`Esc` emergency kill switch + `ApiGuard` (`--max-requests` cap, RPM pacing, exponential backoff on HTTP 429, `usage_log.jsonl`).

## Project Structure
```text
skydive-ot/
├── src/
│   ├── perception/
│   │   ├── frame_buffer.py        # 1-slot conflating buffer, DiffGate, mss loop
│   │   └── audio_input.py         # Live sounddevice mic capture + RMS EnergyVAD
│   ├── inference/
│   │   ├── api_guard.py           # Rate limiter, 429 backoff, cap, usage_log.jsonl
│   │   ├── baseline_sequential.py # Traditional sequential baseline loop
│   │   ├── intent.py              # intent_version manager + mock speech stream
│   │   ├── stream_parser.py       # Incremental JSON action parser (early dispatch)
│   │   ├── streaming_client.py    # Gemini streaming multimodal client
│   │   ├── live_voice.py          # Optional Phase 7 Gemini Live voice adapter
│   │   └── agent.py               # Decoupled concurrent agent + ablation flags
│   └── execution/
│       ├── kill_switch.py         # Double-Esc global emergency kill switch
│       ├── stale_guard.py         # frame_id + ROI SHA-256 staleness guard
│       └── executor.py            # ActionExecutor + Recording/PyAutoGUI backends
├── benchmarks/
│   ├── harness.py                 # Sequential vs Decoupled ablation benchmark
│   ├── results.json               # Fixed-seed benchmark output
│   └── test_ui/index.html         # Moving target + popup + delayed layout shift UI
├── scripts/
│   ├── discover_models.py         # API model discovery -> config.yaml + smoke test
│   ├── run_live.py                # HTTP streaming runner (--mode sim | dry-run | live, --voice)
│   └── run_gemini_live.py         # Sub-second Gemini Live WebSocket runner (voice + video)
├── tests/                         # 20 offline unit & integration tests
└── PHASE_*_REPORT.md              # Per-phase build, command, output & API logs
```

## Quickstart

### 1. Run All Tests (Zero API Calls)
```powershell
python -m pytest -v tests
```

### 2. Run the Benchmark (Fixed Seed, Zero API Calls)
```powershell
python benchmarks/harness.py --seed 42 --trials 60
```

### 3. Run the End-to-End SkyDive Demo
```powershell
# ⭐ FASTEST (sub-second): Persistent Gemini Live WebSocket (real mic + 1 FPS screen + tool calls)
python scripts/run_gemini_live.py --mode dry-run --voice   # safe dry-run first
python scripts/run_gemini_live.py --mode live --voice      # real clicks/typing (Esc+Esc to stop)

# Safe offline live demo (0 API calls, shows mid-sentence cancel + TTFA)
python scripts/run_live.py --mode sim

# HTTP fused fallback (prints actions without clicking; requires .env + config.yaml)
python scripts/run_live.py --mode dry-run --voice --max-requests 20

# Full live HTTP control (moves mouse / clicks; press Esc twice quickly to STOP)
python scripts/run_live.py --mode live --voice --max-requests 20
```

### 4. Open the Dynamic UI Testbed
Open `benchmarks/test_ui/index.html?seed=42` in any browser (supports `?auto=1` for automatic focus-stealing popups and delayed layout shifts).

### 4. Run With Live Gemini API (Optional)
1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (`.env` is gitignored).
2. Discover the fastest image-capable Flash / Flash-Lite model and run 1 smoke-test call:
```powershell
python scripts/discover_models.py --smoke-test --max-requests 1
```
3. Note on free-tier limits: `ApiGuard` enforces `--max-requests` (default `20`), RPM pacing, exponential backoff on `429`, and logs every request (never the key) to `usage_log.jsonl`.

## Findings & Honest Caveats
* **Where latency really goes:** Using the *same* underlying model, eliminating capture/connect stalls and trailing generation wait removes **>55% of P50 latency** and **>73% of P95 latency** — without changing model weights.
* **Simulation vs Live API:** `benchmarks/results.json` currently reports the **deterministic offline simulation** (zero API calls, 100% reproducible). Plugging in your live Gemini key via `config.yaml` and `GeminiStreamingClient` preserves the exact same decoupled pipeline and measures real TTFT/token variance on the same harness.
* **Next step (Phase 7 optional):** Swap `MockSpeechStream` for Gemini Live audio input (respecting session limits: 15 min audio-only, 2 min audio+video, 1 FPS `768x768` recommended, function calling supported).
