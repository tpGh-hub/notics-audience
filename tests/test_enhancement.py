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


def test_zero_dce_default_init_preserves_color_uniformity_and_brightens():
    dark = np.full((64, 64, 3), 30, dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="zero_dce", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(dark)
    assert compute_luminance(res.frame) > 45.0
    # Neutral gray input should remain uniform across channels (no random RGB artifacts)
    channel_means = res.frame.mean(axis=(0, 1))
    assert np.max(channel_means) - np.min(channel_means) < 5.0


def test_corrupt_video_file_raises_frame_source_error_on_read(tmp_path):
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a real mp4 file")
    with pytest.raises(FrameSourceError):
        with FrameSource(source=str(bad_file)) as src:
            src.read()


def test_frame_source_reports_duration_and_seeks_accurately(tmp_path):
    import cv2

    video_path = tmp_path / "seek_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(30):
        # Distinct brightness per frame so we can verify seek position
        writer.write(np.full((120, 160, 3), min(250, i * 8), dtype=np.uint8))
    writer.release()

    with FrameSource(source=str(video_path), loop_video=False) as src:
        assert src.is_file is True
        assert src.total_frames == 30
        assert abs(src.duration_sec - 3.0) < 0.2
        pos = src.seek_sec(2.0)
        assert pos >= 1.8
        frame = src.read()
        assert frame is not None
        assert compute_luminance(frame) > 120.0
