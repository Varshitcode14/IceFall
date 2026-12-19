"""Intent versioning and mock streaming speech input for mid-sentence cancellation."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional, Sequence


@dataclass(frozen=True)
class IntentSnapshot:
    version: int
    text: str
    active: bool
    updated_at: float


class IntentState:
    """Thread-safe monotonic intent version manager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version = 0
        self._text = ""
        self._active = False
        self._updated_at = time.monotonic()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._event: Optional[asyncio.Event] = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._event = asyncio.Event()
        if self._active:
            self._event.set()

    def _notify(self) -> None:
        loop = self._loop
        event = self._event
        if event is None or loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            event.set()
        else:
            loop.call_soon_threadsafe(event.set)

    def update(self, text: str, active: bool = True) -> IntentSnapshot:
        """Bump ``intent_version`` and notify listeners immediately."""
        with self._lock:
            self._version += 1
            self._text = text.strip()
            self._active = active and bool(self._text)
            self._updated_at = time.monotonic()
            snap = IntentSnapshot(self._version, self._text, self._active, self._updated_at)
        self._notify()
        return snap

    def clear(self) -> IntentSnapshot:
        with self._lock:
            self._version += 1
            self._text = ""
            self._active = False
            self._updated_at = time.monotonic()
            snap = IntentSnapshot(self._version, self._text, self._active, self._updated_at)
        self._notify()
        return snap

    def snapshot(self) -> IntentSnapshot:
        with self._lock:
            return IntentSnapshot(self._version, self._text, self._active, self._updated_at)

    def is_current(self, version: int) -> bool:
        with self._lock:
            return self._active and version == self._version

    async def wait_for_change(self, last_seen_version: int, timeout: float = 0.05) -> IntentSnapshot:
        if self._event is None:
            self.attach_loop(asyncio.get_running_loop())
        snap = self.snapshot()
        if snap.version != last_seen_version:
            return snap
        assert self._event is not None
        self._event.clear()
        try:
            await asyncio.wait_for(self._event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self.snapshot()


@dataclass(frozen=True)
class UtteranceEvent:
    delay_s: float
    text: str


async def mock_speech_stream(
    events: Sequence[UtteranceEvent],
) -> AsyncIterator[str]:
    """Yield partial/corrected speech instructions at scheduled offsets."""
    for ev in events:
        if ev.delay_s > 0:
            await asyncio.sleep(ev.delay_s)
        yield ev.text
