"""Unit tests for the benchmark harness and deterministic results."""

from pathlib import Path

from benchmarks.harness import run_benchmark


def test_benchmark_is_deterministic_and_shows_speedup(tmp_path: Path):
    out1 = tmp_path / "r1.json"
    out2 = tmp_path / "r2.json"
    s1 = run_benchmark(seed=42, trials=30, out_path=out1)
    s2 = run_benchmark(seed=42, trials=30, out_path=out2)

    assert s1["results"] == s2["results"]
    base = s1["results"][0]
    decoupled = s1["results"][-1]
    assert decoupled["p50_ttfa_ms"] < base["p50_ttfa_ms"]
    assert decoupled["p50_ttfa_ms"] < 1000.0
    assert decoupled["tokens_per_min"] < base["tokens_per_min"]
    assert decoupled["misclick_rate"] == 0.0
