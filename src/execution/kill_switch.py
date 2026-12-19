"""Double-Escape emergency kill switch for skydive-ot.

Pressing Esc twice within ``window_s`` (default 0.6s) trips the kill switch,
sets ``stopped``, invokes any registered callbacks, and (when
``hard_exit=True``) terminates the process immediately.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


class DoubleEscDetector:
    """Pure state machine detecting two Esc presses within ``window_s``."""

    def __init__(
        self,
        window_s: float = 0.6,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.window_s = window_s
        self._clock = clock
        self._last_esc_ts: Optional[float] = None
        self._lock = threading.Lock()
        self.triggered = False

    def register_esc(self) -> bool:
        """Record an Esc press. Returns True on the double-press that triggers."""
        now = self._clock()
        with self._lock:
            if self.triggered:
                return True
            if self._last_esc_ts is not None and (now - self._last_esc_ts) <= self.window_s:
                self.triggered = True
                return True
            self._last_esc_ts = now
            return False

    def reset(self) -> None:
        """Clear detector state (useful for tests)."""
        with self._lock:
            self._last_esc_ts = None
            self.triggered = False


class KillSwitch:
    """Global double-Esc keyboard kill switch backed by pynput."""

    def __init__(
        self,
        window_s: float = 0.6,
        hard_exit: bool = False,
        on_kill: Optional[Callable[[], None]] = None,
    ) -> None:
        self.detector = DoubleEscDetector(window_s=window_s)
        self.hard_exit = hard_exit
        self.stopped = threading.Event()
        self._callbacks: List[Callable[[], None]] = []
        if on_kill is not None:
            self._callbacks.append(on_kill)
        self._listener = None

    def add_callback(self, cb: Callable[[], None]) -> None:
        self._callbacks.append(cb)

    def trip(self) -> None:
        """Manually or automatically trip the kill switch."""
        if self.stopped.is_set():
            return
        self.stopped.set()
        logger.warning("KILL SWITCH TRIGGERED (double-Esc). Stopping agent.")
        for cb in list(self._callbacks):
            try:
                cb()
            except Exception:
                logger.exception("Error inside kill switch callback")
        if self.hard_exit:
            os._exit(130)

    def _handle_key_press(self, key: object) -> None:
        try:
            from pynput import keyboard  # type: ignore

            is_esc = key == keyboard.Key.esc
        except Exception:
            is_esc = str(key) == "Key.esc"
        if is_esc and self.detector.register_esc():
            self.trip()

    def start(self) -> "KillSwitch":
        """Start listening globally for double-Esc."""
        from pynput import keyboard  # type: ignore

        if self._listener is not None:
            return self
        self._listener = keyboard.Listener(on_press=self._handle_key_press)
        self._listener.daemon = True
        self._listener.start()
        return self

    def stop(self) -> None:
        """Stop the background keyboard listener."""
        if self._listener is not None:
            try:
                self._listener.stop()
            finally:
                self._listener = None

    def __enter__(self) -> "KillSwitch":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
