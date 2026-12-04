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


def _uniform(v):
    return np.full((60, 80, 3), v, dtype=np.uint8)


def test_dark_state_has_hysteresis():
    seq = [70, 78, 72, 80, 74]
    smooth = AdaptiveEnhancer(mode="clahe_gamma", dark_threshold=75.0, device="cpu", ema_alpha=1.0, dark_hysteresis=8.0)
    assert [smooth.enhance(_uniform(v)).is_low_light for v in seq] == [True] * 5
    legacy = AdaptiveEnhancer(mode="clahe_gamma", dark_threshold=75.0, device="cpu", ema_alpha=1.0, dark_hysteresis=0.0)
    flags = [legacy.enhance(_uniform(v)).is_low_light for v in seq]
    assert flags == [True, False, True, False, True]
    # leaving dark needs more than threshold + hysteresis
    assert smooth.enhance(_uniform(90)).is_low_light is False


def test_ema_smooths_single_bright_flash():
    enh = AdaptiveEnhancer(mode="clahe_gamma", dark_threshold=75.0, device="cpu", ema_alpha=0.3, dark_hysteresis=0.0)
    flags = [enh.enhance(_uniform(v)).is_low_light for v in (30, 30, 30, 120, 30)]
    assert flags == [True] * 5


def test_median_stat_ignores_bright_sign():
    frame = _uniform(20)
    frame[:, 52:] = 250  # ~35% of the frame is a bright sign: mean says "not dark", median says dark
    mean_enh = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", luminance_stat="mean", ema_alpha=1.0)
    med_enh = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", luminance_stat="median", ema_alpha=1.0)
    assert mean_enh.enhance(frame).is_low_light is False
    assert med_enh.enhance(frame).is_low_light is True


def test_lab_gamma_preserves_chroma_better_than_bgr():
    import cv2

    dark = np.full((64, 64, 3), (30, 45, 70), dtype=np.uint8)  # dark skin-like BGR

    def ab(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)
        return lab[1:]

    ref = ab(dark)
    drift = {}
    for space in ("bgr", "lab_l"):
        out = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", gamma_space=space).enhance(dark).frame
        drift[space] = float(np.abs(ab(out) - ref).sum())
    assert drift["lab_l"] < drift["bgr"]


def test_reset_clears_dark_state_and_ema():
    enh = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", ema_alpha=1.0, dark_hysteresis=8.0)
    assert enh.enhance(_uniform(30)).is_low_light is True
    assert enh.enhance(_uniform(80)).is_low_light is True  # inside hysteresis band
    enh.reset()
    assert enh.enhance(_uniform(80)).is_low_light is False


def test_denoise_only_when_noisy():
    from src.pipeline.quality import FrameQuality

    rng = np.random.default_rng(1)
    noisy = np.clip(_uniform(25).astype(np.float32) + rng.normal(0, 6, (60, 80, 3)), 0, 255).astype(np.uint8)

    def q(sigma):
        return FrameQuality(25.0, 0.0, sigma, 0.0, False, 0.5, ())

    on = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", denoise=True, noisy_above_sigma=8.0)
    off = AdaptiveEnhancer(mode="clahe_gamma", device="cpu", denoise=False)
    calm = on.enhance(noisy, quality=q(2.0)).frame
    assert np.array_equal(calm, off.enhance(noisy, quality=q(2.0)).frame)
    on.reset()
    off.reset()
    loud = on.enhance(noisy, quality=q(15.0))
    assert "denoise" in loud.mode_used
    assert not np.array_equal(loud.frame, off.enhance(noisy, quality=q(15.0)).frame)


def test_detector_only_passes_raw_frame_to_demographics(tmp_path):
    from src.config import AppConfig
    from src.pipeline.runner import AnalyticsPipeline

    seen = {}

    class Src:
        is_file = False

        def read(self):
            return np.full((120, 160, 3), 20, dtype=np.uint8)

        def release(self):
            pass

    class Tracker:
        def update(self, frame):
            return []

    class Demo:
        def process(self, frame, tracks, frame_idx):
            seen["mean"] = float(frame.mean())
            return {}

        def purge_ids(self, ids):
            pass

    means = {}
    for mode in ("both", "detector_only"):
        cfg = AppConfig()
        cfg.storage.db_path = str(tmp_path / f"{mode}.db")
        cfg.enhancement.apply_to = mode
        pipe = AnalyticsPipeline(
            cfg, tracker=Tracker(), demographics=Demo(), source_factory=lambda s, d: Src()
        )
        pipe.step_once()
        pipe.stop()
        means[mode] = seen["mean"]
    assert means["both"] > means["detector_only"] + 10
    assert abs(means["detector_only"] - 20.0) < 1.0


def test_frame_source_sets_just_looped_only_on_wrap(tmp_path):
    import cv2

    video_path = tmp_path / "loop_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(3):
        writer.write(np.full((120, 160, 3), 40 + i * 20, dtype=np.uint8))
    writer.release()

    with FrameSource(source=str(video_path), loop_video=True) as src:
        flags = []
        for _ in range(5):
            frame = src.read()
            assert frame is not None
            flags.append(src.just_looped)
        assert flags == [False, False, False, True, False]
