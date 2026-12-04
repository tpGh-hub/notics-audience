"""Per-frame image quality assessment and a health state machine (all in RAM, on a small downscaled copy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from src.pipeline.enhancement import compute_luminance

_MAX_SIDE = 320
_Health = Literal["ok", "degraded", "unreliable"]


@dataclass(slots=True)
class FrameQuality:
    luminance: float  # median HSV-V inside the ROI, 0-255
    clipped_ratio: float  # fraction of ROI pixels with V > 250
    noise_sigma: float  # ~ true white-noise sigma (MAD vs 3x3 median, x2.5 calibrated on Gaussian noise)
    haze_score: float  # 10th-percentile dark channel / 255: even the darkest regions are bright when hazy
    is_grayscale: bool  # IR / night-vision style frame
    score: float  # 0-1 usability for the vision models
    conditions: tuple[str, ...]


def downscale_for_analysis(frame: np.ndarray) -> np.ndarray:
    """Copy of the frame with its longest side at most _MAX_SIDE px (statistics do not need full resolution)."""
    h, w = frame.shape[:2]
    scale = _MAX_SIDE / max(h, w, 1)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def assess_frame(
    frame: np.ndarray,
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    dark_threshold: float = 75.0,
    haze_above: float = 0.35,
) -> FrameQuality:
    small = downscale_for_analysis(frame)
    sh, sw = small.shape[:2]
    rx1, ry1, rx2, ry2 = roi_norm
    x1, y1 = min(int(rx1 * sw), sw - 1), min(int(ry1 * sh), sh - 1)
    x2, y2 = max(int(rx2 * sw), x1 + 1), max(int(ry2 * sh), y1 + 1)
    roi = small[y1:y2, x1:x2]

    v = roi.max(axis=2)
    luminance = compute_luminance(frame, roi_norm, "median")
    clipped_ratio = float((v > 250).mean())
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    noise_sigma = float(2.5 * np.median(np.abs(gray.astype(np.int16) - cv2.medianBlur(gray, 3).astype(np.int16))))
    dark = cv2.erode(roi.min(axis=2), np.ones((15, 15), np.uint8))
    # Percentile, not mean: a bright but clean scene (sunlit wall/sky) has a high MEAN dark channel yet still contains dark
    # regions. Calibrated per frame on the sample clips: clean <= 0.28, real and synthetic haze >= 0.45.
    haze_score = float(np.percentile(dark, 10) / 255.0)
    # Grayscale/IR needs BOTH tiny absolute chroma (haze/glare keep a few levels) and tiny chroma relative to brightness
    # (darkened colour video has small absolute chroma but is not IR). Checked on the sample clips: haze/glare/dark 0.2 stay colour.
    chroma = (v.astype(np.int16) - roi.min(axis=2)).astype(np.float32)
    is_grayscale = bool(chroma.mean() < 4.0 and (chroma / np.maximum(v, 40)).mean() < 0.05)

    score = min(
        float(np.clip(luminance / 60.0, 0.0, 1.0)),
        1.0 - min(1.0, clipped_ratio * 2.0),
        1.0 - min(1.0, noise_sigma / 20.0),
    )
    conditions = tuple(
        name
        for name, hit in (
            ("low_light", luminance < dark_threshold),
            ("glare", clipped_ratio > 0.08),
            ("noisy", noise_sigma > 8.0),
            ("haze", haze_score > haze_above and luminance > 100.0),
            ("grayscale", is_grayscale),
        )
        if hit
    )
    return FrameQuality(luminance, clipped_ratio, noise_sigma, haze_score, is_grayscale, round(score, 3), conditions)


class HealthMonitor:
    """ok -> degraded when quality dips; unreliable only after a sustained very-low stretch."""

    def __init__(self, degraded_below: float = 0.6, unreliable_below: float = 0.3, unreliable_after_sec: float = 5.0) -> None:
        self.degraded_below = degraded_below
        self.unreliable_below = unreliable_below
        self.unreliable_after_sec = unreliable_after_sec
        self._low_since: float | None = None

    def update(self, score: float, now_ts: float) -> _Health:
        if score >= self.unreliable_below:
            self._low_since = None
        elif self._low_since is None:
            self._low_since = now_ts
        if self._low_since is not None and (now_ts - self._low_since) >= self.unreliable_after_sec:
            return "unreliable"
        return "ok" if score >= self.degraded_below else "degraded"

    def reset(self) -> None:
        self._low_since = None
