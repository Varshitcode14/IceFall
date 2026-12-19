"""Stale-click guard: verifies target ROI hasn't changed between infer & execute."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ROISnapshot:
    frame_id: int
    x: int
    y: int
    radius: int
    roi_hash: str
    patch: np.ndarray


def extract_roi(image: np.ndarray, x: int, y: int, radius: int = 32) -> np.ndarray:
    """Extract a clamped square ROI around ``(x, y)``."""
    h, w = image.shape[:2]
    x0 = max(0, x - radius)
    x1 = min(w, x + radius)
    y0 = max(0, y - radius)
    y1 = min(h, y + radius)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1, image.shape[2] if image.ndim == 3 else 1), dtype=np.uint8)
    return image[y0:y1, x0:x1].copy()


def hash_roi(patch: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hash of a downsampled ROI patch."""
    small = patch[::4, ::4] if patch.shape[0] >= 4 and patch.shape[1] >= 4 else patch
    return hashlib.sha256(small.tobytes()).hexdigest()


def snapshot_roi(
    frame_id: int, image: np.ndarray, x: int, y: int, radius: int = 32
) -> ROISnapshot:
    patch = extract_roi(image, x, y, radius=radius)
    return ROISnapshot(
        frame_id=frame_id,
        x=x,
        y=y,
        radius=radius,
        roi_hash=hash_roi(patch),
        patch=patch,
    )


class StaleClickGuard:
    """Aborts a click when the target ROI changed significantly since inference."""

    def __init__(self, radius: int = 32, diff_threshold: float = 0.05) -> None:
        self.radius = radius
        self.diff_threshold = diff_threshold
        self.checks = 0
        self.aborts = 0

    def is_valid(
        self,
        reference_frame: Optional[np.ndarray],
        current_frame: Optional[np.ndarray],
        x: int,
        y: int,
        frame_id: int = 0,
    ) -> tuple[bool, float, str]:
        """Return ``(valid, diff_score, reason)`` for clicking ``(x, y)``."""
        self.checks += 1
        if reference_frame is None or current_frame is None:
            return True, 0.0, "no_reference_frame"

        ref = snapshot_roi(frame_id, reference_frame, x, y, radius=self.radius)
        cur_patch = extract_roi(current_frame, x, y, radius=self.radius)
        cur_hash = hash_roi(cur_patch)

        if cur_hash == ref.roi_hash:
            return True, 0.0, "hash_match"

        if cur_patch.shape != ref.patch.shape:
            self.aborts += 1
            return False, 1.0, "roi_shape_changed"

        diff = float(
            np.mean(np.abs(cur_patch.astype(np.float32) - ref.patch.astype(np.float32))) / 255.0
        )
        if diff >= self.diff_threshold:
            self.aborts += 1
            return False, diff, f"roi_changed_{diff:.3f}"
        return True, diff, "within_threshold"

    @property
    def abort_rate(self) -> float:
        return (self.aborts / self.checks) if self.checks else 0.0
