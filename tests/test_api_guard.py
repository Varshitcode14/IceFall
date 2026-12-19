"""Unit tests for ApiGuard (cap, 429 backoff, JSONL logging)."""

import json
from pathlib import Path

import pytest

from src.inference.api_guard import ApiGuard, RequestCapExceeded


class FakeResp:
    def __init__(self, in_tok: int = 10, out_tok: int = 2) -> None:
        self.usage_metadata = type(
            "U", (), {"prompt_token_count": in_tok, "candidates_token_count": out_tok}
        )()


def test_api_guard_logs_and_enforces_cap(tmp_path: Path):
    log_path = tmp_path / "usage_log.jsonl"
    sleeps = []
    guard = ApiGuard(
        max_requests=2,
        rpm_limit=60,
        log_path=log_path,
        sleeper=lambda s: sleeps.append(s),
    )

    guard.call("test-model", "p1", lambda: FakeResp(5, 1))
    guard.call("test-model", "p2", lambda: FakeResp(7, 2))
    assert guard.request_count == 2

    with pytest.raises(RequestCapExceeded):
        guard.call("test-model", "p3", lambda: FakeResp(1, 1))

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["status"] == "ok"
    assert lines[0]["input_tokens"] == 5
    assert lines[1]["output_tokens"] == 2


def test_api_guard_retries_on_429(tmp_path: Path):
    log_path = tmp_path / "usage_log.jsonl"
    attempts = {"n": 0}
    sleeps = []

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
        return FakeResp(3, 1)

    guard = ApiGuard(
        max_requests=5,
        rpm_limit=600,
        log_path=log_path,
        max_retries=2,
        base_backoff_s=0.1,
        sleeper=lambda s: sleeps.append(s),
    )
    resp = guard.call("test-model", "retry_test", flaky)
    assert resp.usage_metadata.prompt_token_count == 3
    assert attempts["n"] == 2
    assert len(sleeps) >= 1

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in lines] == ["rate_limited", "ok"]
