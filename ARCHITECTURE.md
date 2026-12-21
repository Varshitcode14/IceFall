# Architecture & Implementation Approach — IceFall (`skydive-ot`)

**IceFall** is an open-source, low-latency computer-use agent prototype built for the **Scogo AI *"Put OpenAI's SkyDive to Operation Theater"*** engineering challenge.

Traditional computer-use agents execute a serialized loop:

```text
Capture Screenshot → Encode/Upload → Wait Full Response → Execute → Repeat
```

IceFall replaces this with **four concurrent `asyncio` loops** — decoupling **perception**, **intent listening**, **inference**, and **execution** — so latency drops without changing the underlying model.

---

## 1. High-Level Concurrent Architecture

```mermaid
flowchart LR
    subgraph Perception["1. Perception Loop — observe()"]
        CAP["mss Screen Capture (30 FPS target)"] --> DG["DiffGate (strided NumPy MSE)"]
        DG -- "delta >= threshold" --> BUF["1-Slot Conflating FrameBuffer (latest wins)"]
        DG -- "unchanged" --> DROP1["Drop frame (0 cost)"]
    end

    subgraph Listening["2. Intent Loop — listen()"]
        MIC["sounddevice 16kHz PCM / Text"] --> VAD["RMS EnergyVAD (barge-in)"]
        VAD --> INT["IntentState (monotonic intent_version)"]
        INT -- "version bumped" --> CANCEL["Cancel in-flight infer() & flush stale queue"]
    end

    subgraph Inference["3. Inference Loop — infer()"]
        BUF --> GATE{"Idle Gate: active intent AND state changed?"}
        INT --> GATE
        GATE -- "no" --> IDLE["Skip call (0 tokens)"]
        GATE -- "yes" --> MODEL["Streaming Model Client (HTTP / Gemini Live WS)"]
        MODEL --> PARSER["IncrementalCommandParser (emit on closing '}')"]
    end

    subgraph Execution["4. Execution Loop — execute()"]
        PARSER --> Q["Action Queue"]
        Q --> KS{"KillSwitch (Esc+Esc)?"}
        KS -- "ok" --> IV{"intent_version current?"}
        IV -- "ok" --> SG{"StaleClickGuard (ROI SHA-256 + diff)"}
        SG -- "valid" --> ACT["Input Backend (PyAutoGUI / Recording)"]
        SG -- "ROI changed" --> ABORT["Abort click & request re-infer"]
    end
```

---

## 2. Core Design Choices

### 2.1 Backpressure: 1-Slot Conflating Buffer + `DiffGate`
* **File:** [`src/perception/frame_buffer.py`](src/perception/frame_buffer.py)
* Screens produce frames far faster (`~30 FPS`) than a VLM can consume (`~1–2 FPS`). Using a FIFO queue causes unbounded latency drift (acting on seconds-old screenshots).
* `ConflatingFrameBuffer` holds **exactly 1 slot** — pushing a newer frame overwrites any unconsumed older frame and increments `dropped`.
* `DiffGate` performs strided NumPy subsampling (zero OpenCV dependency overhead) and drops unchanged frames before they ever reach the buffer or model.
* Every `Frame` is stamped with a monotonic `frame_id`, capture `timestamp`, and `diff_score`.

### 2.2 Early Dispatch: Incremental Streaming Command Parser
* **File:** [`src/inference/stream_parser.py`](src/inference/stream_parser.py)
* Standard agents wait for the complete model response before parsing JSON.
* `IncrementalCommandParser` tracks brace depth, string boundaries, and escape sequences across arbitrary chunk splits, emitting an `ActionCommand` **the exact millisecond its closing `}` arrives** — eliminating trailing-token generation latency from Time-to-First-Action (TTFA).
* Handles markdown code fences, prose-interleaved JSON, multiple back-to-back commands, and nested braces inside string literals.

### 2.3 Stale-Click Protection: ROI Hash + Pixel Diff Guard
* **File:** [`src/execution/stale_guard.py`](src/execution/stale_guard.py)
* When a popup steals focus or a layout shifts while the model is generating click coordinates `(x, y)`, executing blindly causes misclicks.
* Before `ActionExecutor` dispatches a click, `StaleClickGuard` extracts a clamped square ROI around `(x, y)` (default `radius=32px`) from both the `reference_frame` (used for inference) and the **latest** frame in the conflating buffer.
* If the downsampled SHA-256 hash matches → execute immediately. If mismatched and normalized pixel diff exceeds `roi_diff_threshold` (`0.05`) → **abort click** and emit a re-inference request. Unrelated screen changes outside the ROI do not trigger false aborts.

### 2.4 Mid-Sentence Changes: `intent_version` + Cancellation
* **Files:** [`src/inference/intent.py`](src/inference/intent.py), [`src/inference/agent.py`](src/inference/agent.py)
* Every instruction update increments a thread-safe monotonic `intent_version`.
* When `intent_version` changes while inference is in flight, `DecoupledAgent` immediately cancels the running `asyncio.Task` and flushes queued actions tagged with older versions.
* `ActionExecutor` performs a second `intent_state.is_current(cmd.intent_version)` check right before dispatching to the OS input driver, preventing race conditions at execution time.

### 2.5 Idle Gating & API Cost Control
* **Files:** [`src/inference/agent.py`](src/inference/agent.py), [`src/inference/api_guard.py`](src/inference/api_guard.py)
* `infer()` is strictly gated on active intent + state change — inferring **once per new `intent_version`** (or explicit stale-click abort) rather than spamming the API on every background frame update.
* `ApiGuard` wraps all HTTP calls with:
  * Hard `--max-requests` cap (default `20` for benchmarks)
  * Sliding-window RPM rate limiter (no artificial inter-request sleep for burst pairs)
  * Exponential backoff with jitter on HTTP `429` / `RESOURCE_EXHAUSTED`
  * Structured `usage_log.jsonl` recording latency, token counts, status, and retries (never API keys)

### 2.6 Safety First
* **Double-`Esc` Emergency Kill Switch:** [`src/execution/kill_switch.py`](src/execution/kill_switch.py) listens globally via `pynput` (`DoubleEscDetector`, `0.6s` window) and immediately halts execution in every live runner.
* **Live API Session Caps:** [`src/inference/live_voice.py`](src/inference/live_voice.py) enforces documented free-tier limits (`120s` audio+video, `600s` connection cap, `1 FPS` `768×768` video recommendation).
* **Safe Defaults & Secrets:** `dry-run` / `sim` modes never touch the mouse. `.env`, `usage_log.jsonl`, `benchmarks/live_latency.jsonl`, and `demo_output/` are gitignored. No model names are hardcoded — all runners discover models dynamically via the Gemini API.

---

## 3. Transport & Execution Modes

The repository provides four runnable modes sharing the same core perception/safety/execution modules:

| Script | Transport | Primary Use Case |
|---|---|---|
| [`scripts/run_live.py --mode sim`](scripts/run_live.py) | Local async simulator | Safe zero-API demo of mid-sentence cancellation & TTFA |
| [`scripts/run_live.py --mode live --voice`](scripts/run_live.py) | Non-blocking HTTP stream (1-shot fused Audio+Screen) | Lowest-complexity HTTP voice+screen path (halves round-trips vs 2-step STT→Infer) |
| [`scripts/run_gemini_live.py --mode live --voice`](scripts/run_gemini_live.py) | Persistent WebSocket (`bidiGenerateContent`) | **Fastest real-time path (`750 ms` tool calls)** with native VAD, barge-in, 1 FPS diff-gated video, and hotkeys |
| [`scripts/run_reliable.py`](scripts/run_reliable.py) | Closed-loop tool calling + fresh screenshots | Multi-step coding/browser workflows (clipboard paste `ctrl+v`, `write_file`, `open_in_vscode`, safety-filtered `run_shell`) |
| [`scripts/run_interactive_voice.py`](scripts/run_interactive_voice.py) | Multi-turn 240s voice loop + `focus_window` | One-command-at-a-time live voice walkthroughs with Chrome window focusing & `1.2s` slow-speech tolerance |

### Coordinate Grounding
All vision prompts instruct the model to emit normalized coordinates in `[0, 1000]`, rescaled at runtime to actual screen pixels (`1920×1080` verified 1:1 DPI match between `mss` and `pyautogui`).

---

## 4. Repository Layout

```text
IceFall/
├── src/
│   ├── perception/
│   │   ├── frame_buffer.py        # ConflatingFrameBuffer, DiffGate, observe_loop, mss source
│   │   └── audio_input.py         # sounddevice 16kHz PCM, RMS EnergyVAD, WAV encoder
│   ├── inference/
│   │   ├── api_guard.py           # Request cap, sliding RPM window, 429 backoff, usage_log.jsonl
│   │   ├── baseline_sequential.py # Traditional sequential baseline loop
│   │   ├── intent.py              # IntentState versioning + mock speech stream
│   │   ├── stream_parser.py       # IncrementalCommandParser (early dispatch)
│   │   ├── streaming_client.py    # Non-blocking HTTP stream + 1-shot fused audio+screen
│   │   ├── live_voice.py          # LiveSessionLimits + LiveVoiceBridge
│   │   └── agent.py               # DecoupledAgent (4 concurrent loops + ablation flags)
│   └── execution/
│       ├── kill_switch.py         # DoubleEscDetector + global KillSwitch
│       ├── stale_guard.py         # ROI SHA-256 + pixel-diff StaleClickGuard
│       └── executor.py            # ActionExecutor + hotkey/smooth-move PyAutoGUI & Recording backends
├── scripts/
│   ├── discover_models.py         # API model discovery -> config.yaml + smoke test
│   ├── run_live.py                # Sim / dry-run / HTTP fused live runner
│   ├── run_gemini_live.py         # Persistent Gemini Live WebSocket runner
│   ├── run_reliable.py            # Reliable multi-step coding/browser runner
│   └── run_interactive_voice.py   # 240s interactive turn-by-turn voice runner
├── benchmarks/
│   ├── harness.py                 # Reproducible ablation harness (fixed seed)
│   ├── results.json               # Saved benchmark results (seed=42, trials=60)
│   └── test_ui/index.html         # Dynamic UI testbed (moving target, popup, layout shift)
├── tests/                         # 23 offline unit & integration tests
├── ARCHITECTURE.md                # This document
├── BENCHMARKS.md                  # Full benchmark methodology & findings
└── README.md                      # Quickstart & overview
```
