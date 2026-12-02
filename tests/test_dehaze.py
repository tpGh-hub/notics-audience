import cv2
import numpy as np

from src.pipeline.dehaze import dehaze_dcp
from src.pipeline.enhancement import AdaptiveEnhancer
from src.pipeline.quality import assess_frame


def _scene():
    h, w = 160, 240
    y, x = np.mgrid[0:h, 0:w]
    base = (30 + 120 * (x / w) + 40 * (y / h)).astype(np.float32)
    img = np.stack([base, base * 0.8, base * 0.6], axis=-1)
    cv2.rectangle(img, (30, 30), (110, 120), (20, 90, 200), -1)
    cv2.circle(img, (170, 90), 30, (200, 60, 30), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def _hazy(t=0.5, a=230.0):
    return np.clip(_scene().astype(np.float32) * t + a * (1 - t), 0, 255).astype(np.uint8)


def test_dehaze_increases_contrast_and_lowers_haze_score():
    hazy = _hazy()
    out = dehaze_dcp(hazy)
    assert out.shape == hazy.shape and out.dtype == np.uint8
    assert out.std() > hazy.std() * 1.3
    assert assess_frame(out).haze_score < assess_frame(hazy).haze_score


def test_auto_routes_haze_to_dehaze():
    hazy = _hazy()
    q = assess_frame(hazy)
    assert "haze" in q.conditions
    res = AdaptiveEnhancer(mode="auto", device="cpu", dehaze=True).enhance(hazy, quality=q)
    assert "dehaze" in res.mode_used
    off = AdaptiveEnhancer(mode="auto", device="cpu", dehaze=False).enhance(hazy, quality=q)
    assert off.mode_used == "passthrough"
