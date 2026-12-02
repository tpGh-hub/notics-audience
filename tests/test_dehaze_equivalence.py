import numpy as np

from src.pipeline import dehaze as dz


def _reference(frame, omega=0.9, t0=0.25, patch=15):
    """The straightforward formula (J = (I - A)/t + A) that the optimised dehaze_dcp must keep matching."""
    import cv2

    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    kernel = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(small.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))
    airlight = np.clip(small.reshape(-1, 3)[np.argpartition(dark.ravel(), -n)[-n:]].mean(axis=0), 0.3, 1.0)
    t = 1.0 - omega * cv2.erode((small / airlight).min(axis=2), kernel)
    t = np.clip(dz._guided_filter(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), t.astype(np.float32), radius=8, eps=1e-3), t0, 1.0)
    t_full = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(((frame.astype(np.float32) / 255.0 - airlight) / t_full + airlight) * 255.0, 0, 255).astype(np.uint8)


def test_dehaze_matches_reference_formula():
    rng = np.random.default_rng(1)
    frame = np.clip(rng.normal(170, 25, (180, 240, 3)), 0, 255).astype(np.uint8)
    diff = np.abs(dz.dehaze_dcp(frame).astype(int) - _reference(frame).astype(int))
    assert diff.max() <= 1
