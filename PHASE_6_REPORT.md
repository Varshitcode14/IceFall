# Phase 1–6 Summary Report — `skydive-ot`

All offline phases (1–6) are implemented, tested, and benchmarked inside:
`C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot`

## What Was Built
* **Phase 1 (Test UI + Baseline + Harness):**
  * `benchmarks/test_ui/index.html` — self-contained dynamic UI testbed with moving target (deterministic Mulberry32 PRNG), focus-stealing popup, and delayed layout shift (`?seed=42&auto=1`).
  * `src/inference/baseline_sequential.py` — sequential capture → infer → execute loop.
  * `benchmarks/harness.py` — fixed-seed Sequential vs. Decoupled ablation benchmark saving `benchmarks/results.json`.
  * `tests/test_benchmark.py` — determinism and speedup assertions.
* **Phase 2 (Conflating Buffer + Diff Gate):**
  * `src/perception/frame_buffer.py` — `ConflatingFrameBuffer` (1-slot overwrite-in-place, tracks pushed/dropped/consumed), `DiffGate` (pure NumPy strided subsampling), `observe_loop`, and `make_mss_source`.
  * `tests/test_frame_buffer.py` — 3 offline tests covering backpressure drops, diff gating, and async `observe_loop`.
* **Phase 3 (Streaming Parser + Early Dispatch):**
  * `src/inference/stream_parser.py` — `IncrementalCommandParser` emitting complete `ActionCommand` objects the millisecond `}` arrives (handles arbitrary splits, fences, escaped quotes, nested braces).
  * `src/inference/streaming_client.py` — `GeminiStreamingClient` reading discovered model from `config.yaml` via `ApiGuard`.
  * `tests/test_stream_parser.py` — 2 tests proving dispatch happens before trailing text.
* **Phase 4 (Stale-Click Guard):**
  * `src/execution/stale_guard.py` — `StaleClickGuard` checking SHA-256 + normalized ROI diff around `(x, y)` before clicking.
  * `src/execution/executor.py` — `ActionExecutor` enforcing kill switch, `intent_version`, and stale-click guard with `RecordingBackend` and `PyAutoGUIBackend`.
  * `tests/test_stale_guard.py` — 2 tests (unrelated change allowed; popup over target aborted).
* **Phase 5 (`intent_version` + Cancellation + Idle Gating):**
  * `src/inference/intent.py` — monotonic `IntentState` + `mock_speech_stream`.
  * `src/inference/agent.py` — `DecoupledAgent` running `observe()`, `listen()`, `infer()`, `execute()` concurrently with cancellation, stale-action queue flush, idle gating, and per-module ablation flags.
  * `tests/test_intent_cancel.py` — 2 tests (mid-sentence cancellation + idle gating).
* **Phase 6 (Full Benchmark + `README.md`):**
  * `benchmarks/results.json` — generated with `seed=42`, `trials=60`.
  * `README.md` — GitHub-ready overview, results table, per-module breakdown, quickstart, and honest caveats.

## How I Run It
One exact command (full test suite + benchmark):
```powershell
Set-Location "C:\Users\K KIRAN KUMAR\.gemini\antigravity\scratch\skydive-ot"; & "C:\Users\K KIRAN KUMAR\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -v tests; & "C:\Users\K KIRAN KUMAR\AppData\Local\Programs\Python\Python312\python.exe" benchmarks/harness.py --seed 42 --trials 60
```

## Actual Output
* **Tests:** `16 passed in 55.26s` (0 failures).
* **Benchmark (`benchmarks/results.json`):**
```text
Variant                        P50 (ms)   P95 (ms)   Abort%    Miss%    Tok/min
--------------------------------------------------------------------------------
sequential_baseline              1299.7     2440.7     0.0%    25.0%    15900.0
+conflating_and_diff_gate        1136.4     2268.6     0.0%    25.0%    15900.0
+early_dispatch_parser            578.6     1660.3     0.0%    25.0%    14250.0
+stale_click_guard                578.6     1660.3    25.0%     0.0%    14250.0
decoupled_full                    560.4      641.8    20.0%     0.0%     8850.0
--------------------------------------------------------------------------------
P50 speedup: 739.3 ms (2.32x faster) | Token savings: 44.3%
```

## API Calls Used
* **0** (all tests and the full ablation benchmark ran offline with zero API spend because `.env` has not been created inside the project folder).
