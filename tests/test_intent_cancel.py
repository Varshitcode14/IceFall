"""Offline unit tests for Phase 5: intent_version cancellation & stale action flush."""

import asyncio
import numpy as np

from src.execution.executor import ActionExecutor, RecordingBackend
from src.inference.agent import DecoupledAgent, DecoupledConfig
from src.inference.intent import IntentState
from src.inference.stream_parser import ActionCommand


class SlowCancelableModel:
    """Streams an action after a delay, then trailing tokens, to test cancellation."""

    def __init__(self) -> None:
        self.started: list[tuple[int, str]] = []

    async def stream_actions(self, image, intent, frame_id, intent_version, early_dispatch=True):
        self.started.append((intent_version, intent))
        # First instruction is slow; mid-sentence correction should cancel it
        if "blue" in intent:
            await asyncio.sleep(0.25)
            yield ActionCommand(action="click", x=10, y=10, frame_id=frame_id, intent_version=intent_version)
        else:
            await asyncio.sleep(0.02)
            yield ActionCommand(action="click", x=200, y=200, frame_id=frame_id, intent_version=intent_version)


def test_mid_sentence_change_cancels_old_inference_and_drops_old_actions():
    async def run():
        intent = IntentState()
        backend = RecordingBackend()
        executor = ActionExecutor(backend=backend, intent_state=intent)
        model = SlowCancelableModel()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        agent = DecoupledAgent(
            model=model,
            executor=executor,
            frame_source=lambda: frame,
            intent_state=intent,
            config=DecoupledConfig(enable_diff_gate=False, enable_stale_guard=False, target_fps=20.0),
        )

        async def mock_listen():
            intent.update("click the blue button")
            await asyncio.sleep(0.05)  # old inference is now in-flight
            intent.update("wait actually click the red button")

        metrics = await agent.run(duration_s=0.30, listen_coro=mock_listen())

        assert metrics.inferences_cancelled >= 1
        # Only the corrected red-button click (200, 200) should have executed
        assert any(e["x"] == 200 and e["y"] == 200 for e in backend.events)
        assert not any(e["x"] == 10 and e["y"] == 10 for e in backend.events)

    asyncio.run(run())


def test_idle_gating_prevents_inference_without_active_intent():
    async def run():
        intent = IntentState()  # inactive
        backend = RecordingBackend()
        executor = ActionExecutor(backend=backend, intent_state=intent)
        model = SlowCancelableModel()
        frame = np.full((100, 100, 3), 50, dtype=np.uint8)
        agent = DecoupledAgent(
            model=model,
            executor=executor,
            frame_source=lambda: frame,
            intent_state=intent,
            config=DecoupledConfig(enable_idle_gate=True, target_fps=20.0),
        )
        metrics = await agent.run(duration_s=0.12)
        assert metrics.inferences_started == 0
        assert backend.events == []

    asyncio.run(run())
