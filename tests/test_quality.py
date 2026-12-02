import cv2
import numpy as np

from src.config import AppConfig
from src.pipeline.quality import HealthMonitor, assess_frame
from src.pipeline.runner import AnalyticsPipeline


def _textured(h=240, w=320, scale=1.0):
    y, x = np.mgrid[0:h, 0:w]
    base = (40 + 100 * (x / w) + 40 * (y / h)).astype(np.float32)
    frame = np.stack([base, base * 0.9, base * 0.8], axis=-1)
    cv2.rectangle(frame, (40, 40), (140, 160), (200, 120, 60), -1)
    cv2.circle(frame, (230, 120), 40, (50, 160, 220), -1)
    return np.clip(frame * scale, 0, 255).astype(np.uint8)


def test_quality_good_frame_scores_high():
    q = assess_frame(_textured())
    assert q.score > 0.8
    assert q.conditions == ()


def test_quality_dark_noisy_frame_flags_conditions():
    rng = np.random.default_rng(0)
    dark = _textured(scale=0.25).astype(np.float32) + rng.normal(0, 15, (240, 320, 3))
    q = assess_frame(np.clip(dark, 0, 255).astype(np.uint8))
    assert "low_light" in q.conditions and "noisy" in q.conditions
    assert q.score < 0.5


def test_quality_detects_grayscale():
    gray = cv2.cvtColor(cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    q = assess_frame(gray)
    assert q.is_grayscale and "grayscale" in q.conditions
    assert not assess_frame(_textured()).is_grayscale


def test_quality_degenerate_frames_do_not_raise():
    for frame in (
        np.zeros((8, 8, 3), np.uint8),
        np.full((480, 640, 3), 255, np.uint8),
        np.zeros((1, 1, 3), np.uint8),
    ):
        q = assess_frame(frame)
        assert 0.0 <= q.score <= 1.0


def test_quality_roi_ignores_bright_area_outside_roi():
    frame = _textured(scale=0.1)
    frame[:, 160:] = 250  # bright sign on the right half
    full = assess_frame(frame)
    left_only = assess_frame(frame, roi_norm=(0.0, 0.0, 0.5, 1.0))
    assert left_only.luminance < full.luminance
    assert "low_light" in left_only.conditions


def test_health_monitor_transitions():
    m = HealthMonitor(degraded_below=0.6, unreliable_below=0.3, unreliable_after_sec=5.0)
    assert m.update(0.2, 0.0) == "degraded"
    assert m.update(0.2, 3.0) == "degraded"
    assert m.update(0.2, 5.1) == "unreliable"
    assert m.update(0.5, 5.2) == "degraded"
    assert m.update(0.9, 6.0) == "ok"
    m.update(0.1, 7.0)
    m.reset()
    assert m.update(0.9, 8.0) == "ok"


class _Src:
    is_file = False

    def __init__(self, frame):
        self.frame = frame

    def read(self):
        return self.frame.copy()

    def release(self):
        pass


class _Tracker:
    def update(self, frame):
        return []


class _Demo:
    def process(self, frame, tracks, frame_idx):
        return {}

    def purge_ids(self, ids):
        pass


def _pipeline(tmp_path, frame):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "q.db")
    cfg.quality.unreliable_after_sec = 0.0
    return AnalyticsPipeline(
        cfg, tracker=_Tracker(), demographics=_Demo(), source_factory=lambda s, d: _Src(frame)
    )


def test_pipeline_black_frames_go_unreliable_and_fallback(tmp_path):
    pipe = _pipeline(tmp_path, np.zeros((120, 160, 3), np.uint8))
    pipe.step_once()
    t = pipe.step_once()
    pipe.stop()
    assert t.health == "unreliable"
    assert t.targeting_mode == "fallback"
    assert t.current_ad.segment == "default_ambient"


def test_enhanced_dark_scene_is_not_unreliable(tmp_path):
    pipe = _pipeline(tmp_path, _textured(120, 160, scale=0.08))
    pipe.step_once()
    t = pipe.step_once()
    pipe.stop()
    assert t.health != "unreliable"
    assert t.targeting_mode == "targeted"


class _SeqSrc:
    is_file = False

    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return (self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]).copy()

    def release(self):
        pass


class _OneTracker:
    def update(self, frame):
        from src.pipeline.detector_tracker import TrackedPerson

        return [TrackedPerson(1, (20, 20, 100, 110), 0.9, None, None)]


class _CountingDemo:
    def __init__(self, gender="male"):
        self.calls = 0
        self.gender = gender

    def process(self, frame, tracks, frame_idx):
        from src.pipeline.demographics import DemographicEstimate

        self.calls += 1
        return {t.track_id: DemographicEstimate(30.0, "young_adult", self.gender, 1, False) for t in tracks}

    def purge_ids(self, ids):
        pass


def _demo_pipeline(tmp_path, frames, demo):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "d.db")
    src = _SeqSrc(frames)
    return AnalyticsPipeline(cfg, tracker=_OneTracker(), demographics=demo, source_factory=lambda s, d: src)


def test_low_quality_frames_skip_inference_and_keep_estimates(tmp_path):
    demo = _CountingDemo()
    pipe = _demo_pipeline(tmp_path, [_textured(120, 160), np.zeros((120, 160, 3), np.uint8)], demo)
    t1 = pipe.step_once()
    assert demo.calls == 1 and t1.age_bucket_counts == {"young_adult": 1}
    t2 = pipe.step_once()
    pipe.stop()
    assert demo.calls == 1
    assert t2.demographics_active is False
    assert t2.age_bucket_counts == {"young_adult": 1}


def test_grayscale_pipeline_reports_unknown_gender_and_keeps_counting(tmp_path):
    gray = cv2.cvtColor(cv2.cvtColor(_textured(120, 160), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    pipe = _demo_pipeline(tmp_path, [gray], _CountingDemo("male"))
    t = pipe.step_once()
    pipe.stop()
    assert t.gender_counts == {"unknown": 1}
    assert t.active_count == 1


def test_dark_colour_frame_is_not_grayscale():
    import numpy as np

    from src.pipeline.quality import assess_frame

    dark_colour = np.full((120, 160, 3), (12, 11, 10), np.uint8)  # darkened colour video: tiny absolute chroma
    assert "grayscale" not in assess_frame(dark_colour).conditions
    assert "grayscale" in assess_frame(np.full((120, 160, 3), 30, np.uint8)).conditions


def test_bright_washed_out_colour_frame_is_not_grayscale():
    import numpy as np

    from src.pipeline.quality import assess_frame

    hazy = np.full((120, 160, 3), (210, 214, 218), np.uint8)  # haze/glare: low saturation but real colour (chroma 8)
    assert "grayscale" not in assess_frame(hazy).conditions
