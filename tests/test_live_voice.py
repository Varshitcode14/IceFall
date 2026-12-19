"""Offline unit tests for Phase 7: LiveVoiceBridge limits and interruption handling."""

import asyncio

import pytest

from src.inference.intent import IntentState
from src.inference.live_voice import (
    AUDIO_VIDEO_MAX_S,
    CONNECTION_MAX_S,
    LiveSessionLimits,
    LiveVoiceBridge,
)


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_live_limits_enforced():
    assert LiveSessionLimits(with_video=True).max_duration_s == AUDIO_VIDEO_MAX_S
    assert LiveSessionLimits(with_video=False).max_duration_s == CONNECTION_MAX_S
    with pytest.raises(ValueError):
        LiveSessionLimits(with_video=True, video_fps=5.0).validate()


def test_live_bridge_handles_transcripts_interruptions_and_expiry():
    async def run():
        clock = FakeClock()
        intent = IntentState()
        bridge = LiveVoiceBridge(intent, limits=LiveSessionLimits(with_video=True), clock=clock)
        expired_called = []

        async def fake_stream():
            yield {"transcript": "click the blue button"}
            clock.t += 10.0
            yield {"interrupted": True}
            clock.t += 5.0
            yield {"transcript": "click the red button"}
            clock.t += 200.0  # past 120s video+audio limit
            yield {"transcript": "should not be processed"}

        async def on_expire():
            expired_called.append(True)

        summary = await bridge.consume_events(fake_stream(), on_expire=on_expire)
        assert summary["expired"] is True
        assert expired_called == [True]
        assert summary["interruptions"] == 1
        assert summary["final_intent"] == "click the red button"
        assert summary["final_version"] == 3

    asyncio.run(run())
