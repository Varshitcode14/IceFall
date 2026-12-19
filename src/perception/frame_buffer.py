"""1-slot conflating frame buffer + cheap pixel-diff gate + optional mss capture."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class Frame:
    """Immutable frame snapshot stamped with monotonic ID and timestamp."""

    frame_id: int
    timestamp: float
    image: np.ndarray  # HxWxC uint8
    diff_score: float = 0.0

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class DiffGate:
    """Cheap downscaled pixel-diff gate using pure NumPy strided subsampling."""

    def __init__(self, threshold: float = 0.015, downsample: int = 16) -> None:
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        if downsample < 1:
            raise ValueError("downsample must be >= 1")
        self.threshold = threshold
        self.downsample = downsample
        self._last_thumb: Optional[np.ndarray] = None

    def _thumbnail(self, image: np.ndarray) -> np.ndarray:
        thumb = image[:: self.downsample, :: self.downsample]
        return thumb.astype(np.float32)

    def evaluate(self, image: np.ndarray) -> tuple[bool, float]:
        """Return ``(changed, diff_score)`` where score is in [0.0, 1.0]."""
        thumb = self._thumbnail(image)
        if self._last_thumb is None or self._last_thumb.shape != thumb.shape:
            self._last_thumb = thumb
            return True, 1.0
        diff = float(np.mean(np.abs(thumb - self._last_thumb)) / 255.0)
        if diff >= self.threshold:
            self._last_thumb = thumb
            return True, diff
        return False, diff

    def reset(self) -> None:
        self._last_thumb = None


class ConflatingFrameBuffer:
    """1-slot overwrite-in-place latest-frame buffer (zero FIFO backlog)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._unread: bool = False
        self._next_id: int = 1
        self._pushed: int = 0
        self._dropped: int = 0
        self._consumed: int = 0
        self._event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach an asyncio loop so ``push()`` wakes ``wait_for_frame()``."""
        self._loop = loop
        self._event = asyncio.Event()
        if self._unread:
            self._event.set()

    def push(
        self,
        image: np.ndarray,
        timestamp: Optional[float] = None,
        diff_score: float = 0.0,
    ) -> Frame:
        """Store ``image`` as the latest frame, dropping any unconsumed older frame."""
        ts = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            frame = Frame(
                frame_id=self._next_id,
                timestamp=ts,
                image=image,
                diff_score=diff_score,
            )
            self._next_id += 1
            if self._unread:
                self._dropped += 1
            self._latest = frame
            self._unread = True
            self._pushed += 1
            loop = self._loop
            event = self._event
        if event is not None and loop is not None:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                event.set()
            else:
                loop.call_soon_threadsafe(event.set)
        return frame

    def peek_latest(self) -> Optional[Frame]:
        """Inspect the newest frame without marking it consumed."""
        with self._lock:
            return self._latest

    def get_latest(self) -> Optional[Frame]:
        """Pop/mark the newest frame as consumed (returns None if nothing unread)."""
        with self._lock:
            if not self._unread or self._latest is None:
                return None
            self._unread = False
            self._consumed += 1
            if self._event is not None:
                self._event.clear()
            return self._latest

    async def wait_for_frame(self, timeout: Optional[float] = None) -> Optional[Frame]:
        """Await the next unread frame (always returns the freshest one)."""
        if self._event is None:
            self.attach_loop(asyncio.get_running_loop())
        frame = self.get_latest()
        if frame is not None:
            return frame
        assert self._event is not None
        try:
            if timeout is None:
                await self._event.wait()
            else:
                await asyncio.wait_for(self._event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        return self.get_latest()

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "pushed": self._pushed,
                "dropped": self._dropped,
                "consumed": self._consumed,
                "unread": 1 if self._unread else 0,
            }


async def observe_loop(
    buffer: ConflatingFrameBuffer,
    diff_gate: DiffGate,
    frame_source: Callable[[], np.ndarray],
    stop_event: asyncio.Event,
    target_fps: float = 30.0,
) -> dict[str, int]:
    """Capture frames continuously, drop unchanged via DiffGate, overwrite 1-slot buffer."""
    interval = 1.0 / max(1.0, target_fps)
    captured = 0
    gated_out = 0
    while not stop_event.is_set():
        t0 = time.monotonic()
        img = frame_source()
        captured += 1
        changed, score = diff_gate.evaluate(img)
        if changed:
            buffer.push(img, timestamp=t0, diff_score=score)
        else:
            gated_out += 1
        elapsed = time.monotonic() - t0
        sleep_s = max(0.0, interval - elapsed)
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)
        else:
            await asyncio.sleep(0)
    return {"captured": captured, "gated_out": gated_out, **buffer.stats}


def make_mss_source(monitor_index: int = 1) -> Callable[[], np.ndarray]:
    """Create a fast screen capture callable backed by ``mss``."""
    import mss  # type: ignore

    sct = mss.mss()
    monitor = sct.monitors[monitor_index]

    def grab() -> np.ndarray:
        shot = sct.grab(monitor)
        arr = np.asarray(shot, dtype=np.uint8)
        return arr[:, :, :3]  # BGR without alpha

    return grab
