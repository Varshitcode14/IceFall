"""Rate limiter, exponential backoff, usage logger, and hard request cap."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Optional, TypeVar

T = TypeVar("T")


class RequestCapExceeded(RuntimeError):
    """Raised before making an API call that would exceed max_requests."""


@dataclass
class UsageRecord:
    timestamp: str
    model: str
    purpose: str
    status: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    attempt: int = 1
    error_type: Optional[str] = None


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "resourceexhausted" in name
        or "rate limit" in msg
        or "quota" in msg
    )


class ApiGuard:
    """Wraps Gemini API calls with cap, RPM pacing, 429 backoff, and JSONL logging."""

    def __init__(
        self,
        max_requests: int = 20,
        rpm_limit: int = 15,
        log_path: str | Path = "usage_log.jsonl",
        max_retries: int = 3,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests < 0:
            raise ValueError("max_requests must be >= 0")
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be > 0")
        self.max_requests = max_requests
        self.rpm_limit = rpm_limit
        self.min_interval_s = 60.0 / float(rpm_limit)
        self.log_path = Path(log_path)
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self._clock = clock
        self._sleep = sleeper
        self._lock = threading.Lock()
        self._request_count = 0
        self._recent_ts: Deque[float] = deque()

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._request_count

    def _acquire_slot(self) -> None:
        while True:
            wait_s = 0.0
            with self._lock:
                if self._request_count >= self.max_requests:
                    raise RequestCapExceeded(
                        f"API request cap reached ({self.max_requests}). Refusing further calls."
                    )
                now = self._clock()
                while self._recent_ts and (now - self._recent_ts[0]) >= 60.0:
                    self._recent_ts.popleft()
                if len(self._recent_ts) >= self.rpm_limit:
                    wait_s = 60.0 - (now - self._recent_ts[0])
                elif self._recent_ts:
                    elapsed = now - self._recent_ts[-1]
                    if elapsed < self.min_interval_s:
                        wait_s = self.min_interval_s - elapsed
                if wait_s <= 0:
                    self._request_count += 1
                    self._recent_ts.append(now)
                    return
            self._sleep(wait_s)

    def _write_log(self, record: UsageRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    @staticmethod
    def _extract_tokens(response: Any) -> tuple[int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return 0, 0
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return in_tok, out_tok

    def call(
        self,
        model: str,
        purpose: str,
        fn: Callable[[], T],
        extract_tokens: Optional[Callable[[T], tuple[int, int]]] = None,
    ) -> T:
        """Execute ``fn()`` under cap, rate limiting, retries on 429, and logging."""
        token_fn = extract_tokens or self._extract_tokens
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            self._acquire_slot()
            t0 = self._clock()
            ts = datetime.now(timezone.utc).isoformat()
            try:
                result = fn()
                latency_ms = (self._clock() - t0) * 1000.0
                in_tok, out_tok = token_fn(result)
                self._write_log(
                    UsageRecord(
                        timestamp=ts,
                        model=model,
                        purpose=purpose,
                        status="ok",
                        latency_ms=round(latency_ms, 2),
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        attempt=attempt,
                    )
                )
                return result
            except Exception as exc:
                latency_ms = (self._clock() - t0) * 1000.0
                is_429 = _is_rate_limit_error(exc)
                self._write_log(
                    UsageRecord(
                        timestamp=ts,
                        model=model,
                        purpose=purpose,
                        status="rate_limited" if is_429 else "error",
                        latency_ms=round(latency_ms, 2),
                        attempt=attempt,
                        error_type=type(exc).__name__,
                    )
                )
                last_exc = exc
                if not is_429 or attempt > self.max_retries:
                    raise
                backoff = min(self.max_backoff_s, self.base_backoff_s * (2 ** (attempt - 1)))
                backoff += random.uniform(0.0, 0.25 * backoff)
                self._sleep(backoff)
        assert last_exc is not None
        raise last_exc
