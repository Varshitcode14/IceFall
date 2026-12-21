# Performance Benchmarks & Findings — IceFall (`skydive-ot`)

This document presents **both**:
1. **Controlled offline ablation benchmarks** ([`benchmarks/results.json`](benchmarks/results.json)) comparing `sequential_baseline` vs. `decoupled_full` using the **exact same underlying model latency distribution** (`seed=42`, `trials=60`).
2. **Real live end-to-end measurements** recorded on Windows (`1920×1080`) across HTTP 2-step, 1-shot fused HTTP, and persistent Gemini Live WebSocket transports.

---

## 1. Controlled Ablation Benchmark (`seed=42`, `trials=60`)

### Methodology
* **Harness:** [`benchmarks/harness.py`](benchmarks/harness.py)
* **Reproducibility:** Fixed random seed (`--seed 42`), `60` trials per variant, zero API spend.
* **Simulated Conditions:**
  * Identical model latency distribution across every variant (`TTFT: 310–470 ms`, first action JSON: `105–155 ms`, trailing generation: `410–660 ms`).
  * `15%` probability of a mid-sentence instruction correction per trial.
  * `25%` probability of a focus-stealing popup / layout shift covering the target ROI between inference and execution.
  * `60%` idle wall-clock ratio (no active user intent or unchanged screen).
* **Test UI:** [`benchmarks/test_ui/index.html`](benchmarks/test_ui/index.html) provides a deterministic local HTML arena with a moving target, focus-stealing popup, and delayed layout shift (`?seed=42&auto=1`).

### Results Table (exact values from `benchmarks/results.json`)

| Variant | P50 TTFA (ms) | P95 TTFA (ms) | Mean TTFA (ms) | Stale Abort % | Misclick % | Tokens/min | Wasted Mid-Sentence Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sequential_baseline` | 1299.7 | 2440.7 | 1436.9 | 0.0% | 25.0% | 15,900.0 | 2,880 |
| `+conflating_and_diff_gate` | 1136.4 | 2268.6 | 1267.5 | 0.0% | 25.0% | 15,900.0 | 2,880 |
| `+early_dispatch_parser` | 578.6 | 1660.3 | 721.6 | 0.0% | 25.0% | 14,250.0 | 2,880 |
| `+stale_click_guard` | 578.6 | 1660.3 | 721.6 | 25.0% | **0.0%** | 14,250.0 | 2,880 |
| **`decoupled_full`** | **560.4** | **641.8** | **565.5** | **20.0%** | **0.0%** | **8,850.0** | **360** |

### Headline Improvements (Same Model Distribution)
* **P50 TTFA:** `1299.7 ms → 560.4 ms` (**−739.3 ms**, **2.32× faster**, well under `< 1s`)
* **P95 TTFA:** `2440.7 ms → 641.8 ms` (**−1798.9 ms**, **3.80× faster**)
* **Mean TTFA:** `1436.9 ms → 565.5 ms` (**−871.4 ms**, **2.54× faster**)
* **Misclick Rate:** `25.0% → 0.0%` (every mutated target ROI caught before clicking)
* **Total Tokens/min:** `15,900.0 → 8,850.0` (**−44.3% reduction**)
* **Wasted Mid-Sentence Tokens:** `2,880 → 360` (**−87.5% reduction**)

### Per-Module Contribution Analysis
1. **Conflating Buffer + `DiffGate` (`−163.3 ms` P50):** Eliminates cold frame capture and keeps the pipeline fed with warm, freshly changed frames without FIFO backlog.
2. **Early Dispatch Streaming Parser (`−557.8 ms` P50):** Largest single win on median latency. Executing `click(x, y)` as soon as its closing `}` streams in completely removes trailing text generation from TTFA.
3. **Stale-Click ROI Guard (`25.0% → 0.0%` misclicks):** Zero latency penalty on unchanged ROIs (fast SHA-256 hash hit), while catching every popup/layout mutation before the click lands.
4. **`intent_version` Cancellation + Idle Gating (`−1018.5 ms` P95, `−44.3%` tokens/min, `−87.5%` wasted tokens):** Dominates **tail latency (P95)** because the agent no longer waits for obsolete mid-sentence inferences to finish, and eliminates unnecessary idle VLM calls.

*(Note: In `decoupled_full`, `stale_click_abort_rate` reads `20.0%` vs `25.0%` in `+stale_click_guard` because enabling `intent_cancel` draws an additional PRNG value on mid-sentence trials; all mutated-ROI clicks are still aborted with `0.0%` misclicks.)*

---

## 2. Real Live Windows Measurements (Same PC, Same Network)

All live runs used dynamically discovered Gemini models via `google-genai 1.75.0` on Windows (`1920×1080`, 1:1 DPI scaling verified between `mss` and `pyautogui`).

| Transport Path | Model | Observed Latency | Key Observation |
|---|---|---:|---|
| 2-step HTTP (`STT → Infer`) | `gemini-3.5-flash-lite` | `1,406 – 14,922 ms` | Separate STT took `1,406 – 6,203 ms` (`~1.6s` median); duplicate frame re-inference hit the 15 RPM window (`14.9s` stall) |
| 1-shot Fused HTTP (`Audio + Screen`) | `gemini-3.5-flash-lite` | `~3,266 ms` | Eliminated separate STT round-trip and halved API calls per voice command |
| **Persistent WebSocket (Gemini Live)** | **`gemini-3.1-flash-live-preview`** | **`750 ms`** | `bidiGenerateContent` tool call (`click(500,500)`) — **`< 1s` real round-trip!** |
| Persistent WebSocket (Gemini Live) | `gemini-3.8-live` | **`766 ms`** | `bidiGenerateContent` tool call |
| Persistent WebSocket (Gemini Live) | `gemini-2.5-flash-native-audio-latest` | `1,297 ms` | Fastest initial handshake (`1,078 ms`) |

Live end-to-end voice session observations (`run_gemini_live.py --mode live --voice`):
* **Persistent WebSocket connect:** `484 ms` (warm session) to `1,687 ms` (cold probe)
* **Live mic → tool call execution:** `1,657 – 2,500 ms` end-to-end including natural human speech/VAD turn detection
* **Live desktop verification:** Successfully opened Brave, clicked address bar, typed `github.com`, fired `[STALE GUARD] ABORTED` on real UI changes, and triggered `double-Esc` emergency kill switch cleanly.
* **Live multi-step coding verification (`run_reliable.py`):** Generated `demo_output/skydive-demo.cpp` (C++ palindrome checker with 5 test cases), compiled cleanly with `g++`, and passed all 5 test cases.

---

## 3. Honest Findings & Caveats

1. **Simulated vs. Live Numbers:** `benchmarks/results.json` is explicitly a **deterministic offline simulation** (labeled `"mode": "deterministic_offline_simulation"`) so reviewers can reproduce exact per-module ablations with zero API spend. Real live Windows measurements are reported separately in Section 2.
2. **HTTP vs. Persistent WebSocket Floor:** Without changing model weights, stateless HTTP streaming bottoms out around `~1.4s` (text) and `~3.2s` (fused audio+screen) in India due to network RTT, per-request overhead, and VAD pause cutoffs. Crossing **`< 1s` consistently with voice + screen** requires a **persistent bidirectional WebSocket / WebRTC transport**.
3. **Current Limitations:**
   * General multimodal models still occasionally miss small desktop UI targets without OS accessibility-tree / DOM grounding.
   * Free-tier Gemini Live limits audio+video sessions to `120s` at `1 FPS` (`768×768`).
   * Multi-step destructive workflows (e.g., sending emails) require human-in-the-loop confirmation gates.

---

## 4. Reproduce These Results

```powershell
# 1. Verify all 23 unit & integration tests (0 API calls)
python -m pytest -v tests

# 2. Reproduce exact controlled ablation table & results.json (0 API calls)
python benchmarks/harness.py --seed 42 --trials 60

# 3. Safe simulated live demo showing mid-sentence cancel + TTFA (0 API calls)
python scripts/run_live.py --mode sim

# 4. Real live Gemini Live WebSocket test (requires GEMINI_API_KEY in .env)
python scripts/run_gemini_live.py --mode dry-run --voice
```
