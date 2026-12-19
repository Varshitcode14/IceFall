"""Offline unit tests for Phase 4: StaleClickGuard."""

import numpy as np

from src.execution.stale_guard import StaleClickGuard


def test_stale_guard_allows_unchanged_roi():
    guard = StaleClickGuard(radius=24, diff_threshold=0.05)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[80:120, 80:120] = (56, 189, 248)  # target button

    # Unrelated change far away should NOT abort the click
    current = frame.copy()
    current[0:30, 0:30] = 255
    valid, diff, reason = guard.is_valid(frame, current, x=100, y=100, frame_id=1)
    assert valid is True
    assert diff == 0.0
    assert reason == "hash_match"


def test_stale_guard_aborts_when_popup_covers_target():
    guard = StaleClickGuard(radius=24, diff_threshold=0.05)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[80:120, 80:120] = (56, 189, 248)

    # Popup covers the click ROI
    popup_frame = frame.copy()
    popup_frame[60:140, 60:140] = (244, 63, 94)

    valid, diff, reason = guard.is_valid(frame, popup_frame, x=100, y=100, frame_id=1)
    assert valid is False
    assert diff > 0.2
    assert reason.startswith("roi_changed_")
    assert guard.aborts == 1
    assert guard.abort_rate == 1.0
