"""Crowd/high-resolution behaviour: detector input size reaches YOLO, and big frames are downscaled once up front."""

import numpy as np
import pytest

from src.config import AppConfig, DetectorConfig, InputConfig
from src.pipeline.runner import AnalyticsPipeline


def test_scaling_config_defaults_and_bounds():
    assert DetectorConfig().imgsz == 960  # 640 (YOLO default) misses distant people in 1080p crowds
    assert InputConfig().max_side == 1280
    with pytest.raises(ValueError):
        DetectorConfig(imgsz=100)
    with pytest.raises(ValueError):
        InputConfig(max_side=100)
    assert InputConfig(max_side=0).max_side == 0  # 0 = keep native resolution


def test_imgsz_reaches_yolo_predict():
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    seen = {}

    class FakeYOLO:
        def predict(self, frame, **kwargs):
            seen.update(kwargs)
            return []

    b = UltralyticsTrackerBackend.__new__(UltralyticsTrackerBackend)
    b.device, b.conf_thresh, b.target_classes, b.model = "cpu", 0.25, [0, 1], FakeYOLO()
    b.imgsz = 1280
    b.track(np.zeros((720, 1280, 3), np.uint8))  # big enough that the cap does not apply
    assert seen["imgsz"] == 1280


class _Src:
    is_file = False

    def __init__(self, frame):
        self.frame = frame

    def read(self):
        return self.frame.copy()

    def release(self):
        pass


class _ShapeTracker:
    def __init__(self):
        self.shapes = []

    def update(self, frame):
        self.shapes.append(frame.shape)
        return []


class _Demo:
    def process(self, frame, tracks, frame_idx):
        return {}

    def purge_ids(self, ids):
        pass


def _run(tmp_path, frame, max_side):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "s.db")
    cfg.input.max_side = max_side
    tracker = _ShapeTracker()
    pipe = AnalyticsPipeline(cfg, tracker=tracker, demographics=_Demo(), source_factory=lambda s, d: _Src(frame))
    pipe.step_once()
    pipe.stop()
    return tracker.shapes[0]


def test_big_frames_are_downscaled_before_processing(tmp_path):
    frame = np.random.default_rng(0).integers(60, 200, (1080, 1920, 3), dtype=np.uint8)
    assert _run(tmp_path, frame, 1280) == (720, 1280, 3)
    assert _run(tmp_path, frame, 0) == (1080, 1920, 3)
    small = frame[:240, :320].copy()
    assert _run(tmp_path, small, 1280) == (240, 320, 3)  # never upscaled


def _predict_imgsz(frame_hw, imgsz):
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    seen = {}

    class FakeYOLO:
        def predict(self, frame, **kwargs):
            seen.update(kwargs)
            return []

    b = UltralyticsTrackerBackend.__new__(UltralyticsTrackerBackend)
    b.device, b.conf_thresh, b.target_classes, b.model, b.imgsz = "cpu", 0.25, [0, 1], FakeYOLO(), imgsz
    b.track(np.zeros((*frame_hw, 3), np.uint8))
    return seen["imgsz"]


def test_imgsz_never_upscales_small_frames():
    assert _predict_imgsz((480, 640), 960) == 640  # webcam: YOLO letterbox would otherwise upscale to 960
    assert _predict_imgsz((1080, 1920), 960) == 960
    assert _predict_imgsz((720, 1280), 1280) == 1280
    assert _predict_imgsz((100, 100), 960) == 128  # rounded up to the model stride (32)


def test_pixel_thresholds_follow_the_downscale_factor():
    from src.pipeline.demographics import DemographicEstimator
    from src.pipeline.detector_tracker import TrackedPerson
    from src.pipeline.engagement import EngagementTracker

    et = EngagementTracker()  # min_face_attention_px=16
    person = [TrackedPerson(1, (0, 0, 100, 200), 0.9, (10, 10, 21, 21), 0.9)]  # 11 px face
    assert et.update(person, (240, 320), now_ts=1.0).tracks[1].attention is False
    et2 = EngagementTracker()
    et2.px_scale = 2 / 3  # frame was shrunk to 2/3: a 16 px native face is now ~11 px
    assert et2.update(person, (240, 320), now_ts=1.0).tracks[1].attention is True

    est = DemographicEstimator(min_crop_px=24, backend=object())
    frame = np.zeros((100, 100, 3), np.uint8)
    assert est._safe_crop(frame, (0, 0, 18, 18), 24) is None
    est.px_scale = 2 / 3
    assert est._safe_crop(frame, (0, 0, 18, 18), 24) is not None


def test_pipeline_pushes_downscale_factor_to_pixel_threshold_stages(tmp_path):
    class Demo(_Demo):
        px_scale = 1.0

    def run(frame):
        cfg = AppConfig()
        cfg.storage.db_path = str(tmp_path / "p.db")
        demo = Demo()
        pipe = AnalyticsPipeline(cfg, tracker=_ShapeTracker(), demographics=demo, source_factory=lambda s, d: _Src(frame))
        pipe.step_once()
        pipe.stop()
        return pipe.engagement.px_scale, demo.px_scale

    # smooth gradient: a clean frame (random noise would be rated unusable and demographics would not run)
    big = np.broadcast_to(
        (np.linspace(80, 180, 1920)[None, :, None] + np.linspace(0, 20, 1080)[:, None, None]).astype(np.uint8), (1080, 1920, 3)
    ).copy()
    assert run(big) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert run(big[:240, :320].copy()) == (1.0, 1.0)


def test_demographics_crops_come_from_full_resolution_frame_when_downscaled(tmp_path):
    from src.pipeline.demographics import DemographicEstimator
    from src.pipeline.detector_tracker import TrackedPerson

    seen_shapes = []

    class CaptureBackend:
        def predict_batch_conf(self, faces, bodies):
            seen_shapes.append((faces[0].shape[:2], bodies[0].shape[:2]))
            return [(28.0, "female", 0.95)]

    class OnePersonTracker:
        def update(self, frame):
            # Tracked on the 1280x720 downscaled frame: 10x10 face (=15x15 in 1080p!) and 60x120 body (=90x180 in 1080p)
            return [TrackedPerson(1, (100, 100, 160, 220), 0.9, (120, 110, 130, 120), 0.9)]

    # Clean bright 1080p scene (dark shadows keep haze_score low -> enhancer passthrough)
    big = np.broadcast_to(
        (np.linspace(20, 200, 1920)[None, :, None] + np.linspace(0, 20, 1080)[:, None, None]).astype(np.uint8),
        (1080, 1920, 3),
    ).copy()

    for apply_to, frame_in in (("both", big), ("detector_only", np.full((1080, 1920, 3), 25, dtype=np.uint8))):
        seen_shapes.clear()
        cfg = AppConfig()
        cfg.storage.db_path = str(tmp_path / f"fullcrop_{apply_to}.db")
        cfg.demographics.async_inference = False
        cfg.enhancement.apply_to = apply_to
        demo = DemographicEstimator(min_crop_px=24, backend=CaptureBackend())
        pipe = AnalyticsPipeline(
            cfg, tracker=OnePersonTracker(), demographics=demo, source_factory=lambda s, d, fr=frame_in: _Src(fr)
        )
        pipe.step_once()
        pipe.stop()

        assert len(seen_shapes) == 1
        assert seen_shapes[0] == ((15, 15), (180, 90))
