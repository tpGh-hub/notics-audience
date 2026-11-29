import numpy as np
import pytest
from src.pipeline.ingestion import FrameSource, FrameSourceError, apply_demo_darkener
from src.pipeline.enhancement import AdaptiveEnhancer, compute_luminance


def test_bright_frame_skips_enhancement():
    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="auto", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(bright)
    assert res.is_low_light is False
    assert res.mode_used == "passthrough"
    assert res.luminance > 150.0


def test_dark_frame_triggers_clahe_gamma_and_brightens():
    dark = np.random.default_rng(42).integers(5, 35, size=(120, 160, 3), dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="clahe_gamma", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(dark)
    assert res.is_low_light is True
    assert res.mode_used == "clahe_gamma"
    assert compute_luminance(res.frame) > res.luminance


def test_zero_dce_enhances_dark_frame():
    dark = np.full((128, 128, 3), 20, dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="zero_dce", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(dark)
    assert res.is_low_light is True
    assert res.mode_used == "zero_dce"
    assert res.frame.shape == dark.shape
    assert res.frame.dtype == np.uint8


def test_demo_darkener_reduces_luminance():
    bright = np.full((64, 64, 3), 200, dtype=np.uint8)
    dimmed = apply_demo_darkener(bright, factor=0.25)
    assert compute_luminance(dimmed) < 75.0


def test_missing_video_source_raises_typed_error():
    with pytest.raises(FrameSourceError):
        FrameSource(source="nonexistent_file_12345.mp4")
