import cv2
import numpy as np
import pytest

from src.eval.degradations import DEGRADATIONS
from src.eval.harness import build_report, run_cell
from src.pipeline.enhancement import AdaptiveEnhancer, compute_luminance
from src.pipeline.quality import assess_frame


def _scene(h=120, w=160):
    y, x = np.mgrid[0:h, 0:w]
    base = (40 + 120 * (x / w) + 40 * (y / h)).astype(np.float32)
    img = np.stack([base, base * 0.8, base * 0.6], axis=-1)
    cv2.rectangle(img, (20, 20), (70, 90), (20, 90, 200), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", sorted(DEGRADATIONS))
def test_each_degradation_preserves_shape_and_dtype(name):
    out = DEGRADATIONS[name](_scene(), np.random.default_rng(0))
    assert out.shape == _scene().shape and out.dtype == np.uint8


@pytest.mark.parametrize("name", sorted(DEGRADATIONS))
def test_degradations_are_deterministic_for_seed(name):
    a = DEGRADATIONS[name](_scene(), np.random.default_rng(7))
    b = DEGRADATIONS[name](_scene(), np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_dark_degradation_lowers_luminance():
    f = _scene()
    assert compute_luminance(DEGRADATIONS["dark"](f, np.random.default_rng(0))) < compute_luminance(f) * 0.3


def test_grayscale_degradation_has_zero_channel_spread():
    out = DEGRADATIONS["grayscale"](_scene(), np.random.default_rng(0))
    assert assess_frame(out).is_grayscale


def test_haze_degradation_raises_dark_channel():
    f = _scene()
    assert assess_frame(DEGRADATIONS["haze"](f, np.random.default_rng(0))).haze_score > assess_frame(f).haze_score


def test_run_cell_and_report_use_aggregates_only():
    class Tracker:
        def update(self, frame):
            return [object()] * (2 if frame.mean() > 60 else 1)

    frames = [_scene() for _ in range(4)]
    enh = AdaptiveEnhancer(mode="off", device="cpu")
    clean = run_cell(frames, None, enh, Tracker(), seed=0)
    dark = run_cell(frames, DEGRADATIONS["very_dark"], enh, Tracker(), seed=0)
    assert clean["mean_persons"] == 2.0 and dark["mean_persons"] == 1.0
    assert set(clean) == {"mean_persons", "enhance_ms", "fps", "health_share"}
    cells = [
        {**clean, "degradation": "clean", "config": "legacy"},
        {**dark, "degradation": "very_dark", "config": "legacy"},
    ]
    report = build_report(cells, "x.mp4", fps_floor=1e9)
    assert "0.50" in report and "⚠" in report
