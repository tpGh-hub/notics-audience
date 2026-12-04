"""Per-frame analysis must not redo work: luminance on a small copy, and one quality check when nothing was enhanced."""

import numpy as np

import src.pipeline.runner as runner_mod
from src.config import AppConfig
from src.pipeline.enhancement import compute_luminance
from src.pipeline.runner import AnalyticsPipeline


def _scene(h=720, w=1280, scale=1.0):
    x = np.linspace(40, 200, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 30, h, dtype=np.float32)[:, None, None]
    f = np.broadcast_to(x + y, (h, w, 3)).copy()
    f[h // 3 : h // 2, w // 4 : w // 3] = 25  # dark object, so the median is not trivial
    return np.clip(f * scale, 0, 255).astype(np.uint8)


def test_luminance_on_a_small_copy_matches_the_full_resolution_value():
    f = _scene()
    for roi in ((0.0, 0.0, 1.0, 1.0), (0.25, 0.25, 0.75, 0.75)):
        h, w = f.shape[:2]
        x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
        v = f[y1:y2, x1:x2].max(axis=2)
        assert abs(compute_luminance(f, roi, "median") - float(np.median(v))) < 3.0
        assert abs(compute_luminance(f, roi, "mean") - float(v.mean())) < 3.0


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


def _assess_calls(tmp_path, frame, monkeypatch):
    calls = []
    real = runner_mod.assess_frame
    monkeypatch.setattr(runner_mod, "assess_frame", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / f"c{len(frame)}{frame.mean():.0f}.db")
    pipe = AnalyticsPipeline(cfg, tracker=_Tracker(), demographics=_Demo(), source_factory=lambda s, d: _Src(frame))
    t = pipe.step_once()
    pipe.stop()
    return len(calls), t


def test_one_quality_check_when_nothing_was_enhanced(tmp_path, monkeypatch):
    n, t = _assess_calls(tmp_path, _scene(), monkeypatch)  # bright, clean: the enhancer leaves the frame alone
    assert t.enhancer_mode_used == "passthrough"
    assert n == 1


def test_enhanced_frames_are_assessed_again(tmp_path, monkeypatch):
    n, t = _assess_calls(tmp_path, _scene(scale=0.15), monkeypatch)  # dark: CLAHE changes the frame
    assert "clahe_gamma" in t.enhancer_mode_used
    assert n == 2


def test_luminance_is_not_biased_low_by_channel_noise():
    """Averaging pixels before taking the brightest channel loses noisy-sensor brightness (dark threshold would drift)."""
    rng = np.random.default_rng(0)
    f = np.clip(72 + rng.normal(0, 10, (720, 1280, 3)), 0, 255).astype(np.uint8)  # dim scene, per-channel sensor noise
    full = float(np.median(f.max(axis=2)))
    assert abs(compute_luminance(f, (0.0, 0.0, 1.0, 1.0), "median") - full) < 2.0
    assert abs(compute_luminance(f, (0.0, 0.0, 1.0, 1.0), "mean") - float(f.max(axis=2).mean())) < 2.0


def test_luminance_not_computed_twice_on_raw_frame(tmp_path, monkeypatch):
    import src.pipeline.enhancement as enh_mod
    import src.pipeline.quality as qual_mod

    calls = []
    real = enh_mod.compute_luminance

    def tracked(frame, roi_norm=(0.0, 0.0, 1.0, 1.0), stat="mean"):
        calls.append(1)
        return real(frame, roi_norm, stat)

    monkeypatch.setattr(enh_mod, "compute_luminance", tracked)
    monkeypatch.setattr(qual_mod, "compute_luminance", tracked)

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "lum_once.db")
    pipe = AnalyticsPipeline(cfg, tracker=_Tracker(), demographics=_Demo(), source_factory=lambda s, d: _Src(_scene()))
    pipe.step_once()
    pipe.stop()
    assert len(calls) == 1
