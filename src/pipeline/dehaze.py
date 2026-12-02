"""Dark-channel-prior dehazing at 1/4 resolution with a box-filter guided filter (no opencv-contrib)."""

from __future__ import annotations

import cv2
import numpy as np


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    k = (2 * radius + 1, 2 * radius + 1)
    mean = lambda a: cv2.boxFilter(a, -1, k)  # noqa: E731
    mean_g, mean_s = mean(guide), mean(src)
    cov = mean(guide * src) - mean_g * mean_s
    var = mean(guide * guide) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return mean(a) * guide + mean(b)


def dehaze_dcp(frame: np.ndarray, omega: float = 0.9, t0: float = 0.25, patch: int = 15) -> np.ndarray:
    """Return a BGR uint8 frame of the same shape with atmospheric haze removed."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    kernel = np.ones((patch, patch), np.uint8)

    dark = cv2.erode(small.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))
    brightest = np.argpartition(dark.ravel(), -n)[-n:]
    airlight = np.clip(small.reshape(-1, 3)[brightest].mean(axis=0), 0.3, 1.0)

    transmission = 1.0 - omega * cv2.erode((small / airlight).min(axis=2), kernel)
    guide = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    transmission = np.clip(_guided_filter(guide, transmission.astype(np.float32), radius=8, eps=1e-3), t0, 1.0)

    t_full = cv2.resize(transmission, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    recovered = (frame.astype(np.float32) / 255.0 - airlight) / t_full + airlight
    return np.clip(recovered * 255.0, 0, 255).astype(np.uint8)
