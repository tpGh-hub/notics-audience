"""Haze must be detected from how bright the DARKEST regions are, not from average brightness."""

import numpy as np

from src.config import AppConfig, QualityConfig
from src.eval.degradations import DEGRADATIONS
from src.pipeline.quality import assess_frame
from src.pipeline.runner import AnalyticsPipeline


def _bright_scene_with_dark_objects():
    """Sunlit wall/sky with dark objects: bright on average (old rule: 'haze') but clearly not hazy."""
    f = np.full((120, 160, 3), 230, np.uint8)
    f[:, :50] = 20
    f[30:80, 100:130] = 35
    return f


def test_bright_clean_scene_with_dark_objects_is_not_haze():
    q = assess_frame(_bright_scene_with_dark_objects())
    assert "haze" not in q.conditions


def test_same_scene_with_haze_is_flagged():
    hazy = DEGRADATIONS["haze"](_bright_scene_with_dark_objects(), np.random.default_rng(0))
    assert "haze" in assess_frame(hazy).conditions


def test_haze_threshold_is_configurable_and_defaults_to_the_calibrated_value():
    assert QualityConfig().haze_above == 0.35
    hazy = DEGRADATIONS["haze"](_bright_scene_with_dark_objects(), np.random.default_rng(0))
    assert "haze" not in assess_frame(hazy, haze_above=0.99).conditions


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


def test_pipeline_uses_the_configured_haze_threshold(tmp_path):
    hazy = DEGRADATIONS["haze"](_bright_scene_with_dark_objects(), np.random.default_rng(0))

    def conditions(haze_above):
        cfg = AppConfig()
        cfg.storage.db_path = str(tmp_path / f"h{haze_above}.db")
        cfg.quality.haze_above = haze_above
        pipe = AnalyticsPipeline(cfg, tracker=_Tracker(), demographics=_Demo(), source_factory=lambda s, d: _Src(hazy))
        t = pipe.step_once()
        pipe.stop()
        return t.conditions

    assert "haze" in conditions(0.35)
    assert "haze" not in conditions(0.99)
