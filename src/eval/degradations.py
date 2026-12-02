"""Deterministic synthetic harsh-condition degradations for OFFLINE evaluation (never imported by runtime code)."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

Degradation = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)


def _scale(frame: np.ndarray, factor: float) -> np.ndarray:
    return _u8(frame.astype(np.float32) * factor)


def dark(frame, rng):
    return _scale(frame, 0.15)


def very_dark(frame, rng):
    return _scale(frame, 0.05)


def noisy_dark(frame, rng):
    return _u8(_scale(frame, 0.15).astype(np.float32) + rng.normal(0, 10, frame.shape))


def motion_blur(frame, rng):
    kernel = np.zeros((15, 15), np.float32)
    kernel[7, :] = 1.0 / 15
    return cv2.filter2D(frame, -1, kernel)


def jpeg_low(frame, rng):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 15])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else frame


def grayscale(frame, rng):
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def haze(frame, rng):
    return _u8(frame.astype(np.float32) * 0.5 + 230.0 * 0.5)


def glare(frame, rng):
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.float32)
    center = (int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4)))
    cv2.ellipse(mask, center, (max(2, w // 6), max(2, h // 5)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, w / 40))
    return _u8(frame.astype(np.float32) + 255.0 * mask[..., None])


def sodium_cast(frame, rng):
    return _scale(frame.astype(np.float32) * np.array([0.5, 0.8, 1.2], np.float32), 0.4)


DEGRADATIONS: dict[str, Degradation] = {
    "dark": dark,
    "very_dark": very_dark,
    "noisy_dark": noisy_dark,
    "motion_blur": motion_blur,
    "jpeg_low": jpeg_low,
    "grayscale": grayscale,
    "haze": haze,
    "glare": glare,
    "sodium_cast": sodium_cast,
}
