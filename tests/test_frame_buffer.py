"""Offline unit tests for Phase 2: ConflatingFrameBuffer and DiffGate."""

import asyncio
import numpy as np

from src.perception.frame_buffer import ConflatingFrameBuffer, DiffGate, observe_loop


def test_conflating_buffer_drops_stale_frames():
    buf = ConflatingFrameBuffer()
    img1 = np.zeros((32, 32, 3), dtype=np.uint8)
    img2 = np.full((32, 32, 3), 100, dtype=np.uint8)
    img3 = np.full((32, 32, 3), 255, dtype=np.uint8)

    buf.push(img1)
    buf.push(img2)
    f3 = buf.push(img3)

    got = buf.get_latest()
    assert got is not None
    assert got.frame_id == f3.frame_id
    assert int(got.image[0, 0, 0]) == 255
    assert buf.get_latest() is None
    assert buf.stats == {"pushed": 3, "dropped": 2, "consumed": 1, "unread": 0}


def test_diff_gate_skips_identical_and_passes_changed():
    gate = DiffGate(threshold=0.02, downsample=4)
    blank = np.zeros((64, 64, 3), dtype=np.uint8)

    changed1, score1 = gate.evaluate(blank)
    assert changed1 is True and score1 == 1.0

    # Identical frame should be gated out
    changed2, score2 = gate.evaluate(blank.copy())
    assert changed2 is False and score2 == 0.0

    # Tiny noise below threshold should be gated out
    noisy = blank.copy()
    noisy[0, 0] = 200
    changed3, _ = gate.evaluate(noisy)
    assert changed3 is False

    # Big change should pass
    bright = np.full((64, 64, 3), 120, dtype=np.uint8)
    changed4, score4 = gate.evaluate(bright)
    assert changed4 is True and score4 > 0.4


def test_observe_loop_backpressure_and_gating():
    async def run():
        buf = ConflatingFrameBuffer()
        gate = DiffGate(threshold=0.05, downsample=8)
        stop = asyncio.Event()
        seq = [
            np.zeros((64, 64, 3), dtype=np.uint8),
            np.zeros((64, 64, 3), dtype=np.uint8),  # identical -> gated
            np.full((64, 64, 3), 180, dtype=np.uint8),  # changed -> push #2
            np.full((64, 64, 3), 180, dtype=np.uint8),  # identical -> gated
            np.full((64, 64, 3), 255, dtype=np.uint8),  # changed -> push #3 (drops #2)
        ]
        idx = {"i": 0}

        def source():
            img = seq[idx["i"]]
            idx["i"] += 1
            if idx["i"] >= len(seq):
                stop.set()
            return img

        stats = await observe_loop(buf, gate, source, stop, target_fps=1000.0)
        assert stats["captured"] == 5
        assert stats["gated_out"] == 2
        assert stats["pushed"] == 3
        assert stats["dropped"] == 2
        latest = buf.get_latest()
        assert latest is not None and int(latest.image[0, 0, 0]) == 255

    asyncio.run(run())
