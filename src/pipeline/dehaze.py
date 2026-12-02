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

    # J = (I - A)/t + A in 3 cv2 passes (numpy (H,W,1)*(H,W,3) broadcasting was the hot spot at 1080p).
    inv_t = (1.0 / cv2.resize(transmission, (w, h), interpolation=cv2.INTER_LINEAR)).astype(np.float32)
    a255 = tuple(float(v) for v in 255.0 * airlight) + (0.0,)
    out = cv2.subtract(frame.astype(np.float32), a255)
    out = cv2.multiply(out, cv2.merge([inv_t, inv_t, inv_t]))
    out = cv2.add(out, a255)
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)
