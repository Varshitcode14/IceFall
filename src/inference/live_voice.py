"""Optional Phase 7: Gemini Live voice + screen session adapter.

Respects documented Gemini Live API free-tier limits:
- Audio-only session max: 15 minutes (900s)
- Audio + video session max: 2 minutes (120s)
- Single connection max: ~10 minutes (600s)
- Recommended video input: 1 FPS, 768x768
- Function calling supported; structured JSON output is NOT supported.

This module decouples session lifecycle & safety caps from the live SDK so
it can be unit-tested completely offline with zero API calls.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from src.inference.intent import IntentState

AUDIO_ONLY_MAX_S = 15 * 60
AUDIO_VIDEO_MAX_S = 2 * 60
CONNECTION_MAX_S = 10 * 60
RECOMMENDED_VIDEO_FPS = 1.0
RECOMMENDED_VIDEO_SIZE = (768, 768)


@dataclass(frozen=True)
class LiveSessionLimits:
    """Enforces documented Live API session caps."""

    with_video: bool = True
    video_fps: float = RECOMMENDED_VIDEO_FPS
    video_size: tuple[int, int] = RECOMMENDED_VIDEO_SIZE

    @property
    def max_duration_s(self) -> float:
        base = AUDIO_VIDEO_MAX_S if self.with_video else AUDIO_ONLY_MAX_S
        return float(min(base, CONNECTION_MAX_S))

    def validate(self) -> None:
        if self.video_fps > RECOMMENDED_VIDEO_FPS:
            raise ValueError(
                f"video_fps={self.video_fps} exceeds Live API recommended {RECOMMENDED_VIDEO_FPS} FPS"
            )


class LiveVoiceBridge:
    """Bridges streaming Live API transcripts/interruptions into IntentState.

    Handles:
    - Session duration enforcement (auto-closes before hitting API cap).
    - Barge-in / mid-sentence interruption detection -> bumps ``intent_version``.
    - Partial transcript updates -> cancels stale in-flight actions.
    """

    def __init__(
        self,
        intent_state: IntentState,
        limits: Optional[LiveSessionLimits] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.intent_state = intent_state
        self.limits = limits or LiveSessionLimits()
        self.limits.validate()
        self._clock = clock
        self.started_at: Optional[float] = None
        self.events_received = 0
        self.interruptions = 0

    def is_expired(self) -> bool:
        if self.started_at is None:
            return False
        return (self._clock() - self.started_at) >= self.limits.max_duration_s

    def handle_server_event(self, event: dict[str, Any]) -> bool:
        """Process one normalized Live API server event.

        Returns True if the event bumped ``intent_version`` (interruption or new transcript).
        """
        self.events_received += 1
        if event.get("interrupted"):
            self.interruptions += 1
            self.intent_state.clear()
            return True

        transcript = (event.get("transcript") or "").strip()
        if transcript:
            self.intent_state.update(transcript, active=True)
            return True

        return False

    async def consume_events(
        self,
        event_iter: Any,
        on_expire: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> dict[str, Any]:
        """Consume Live API events until stream ends or session cap expires."""
        self.started_at = self._clock()
        expired = False
        async for event in event_iter:
            if self.is_expired():
                expired = True
                if on_expire is not None:
                    await on_expire()
                break
            self.handle_server_event(event)
            await asyncio.sleep(0)
        return {
            "expired": expired,
            "events_received": self.events_received,
            "interruptions": self.interruptions,
            "final_intent": self.intent_state.snapshot().text,
            "final_version": self.intent_state.snapshot().version,
        }
