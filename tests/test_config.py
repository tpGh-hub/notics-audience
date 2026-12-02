from pathlib import Path
import pytest
from pydantic import ValidationError
from src.config import AppConfig, load_config


def test_load_default_config():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.privacy.privacy_blur is True
    assert cfg.ads.min_display_sec == 12.0
    assert cfg.ads.switch_margin == 1.2
    assert cfg.engagement.lost_ttl_sec == 3.0


def test_config_rejects_invalid_thresholds():
    with pytest.raises(ValidationError):
        AppConfig(enhancement={"dark_threshold": 300})
    with pytest.raises(ValidationError):
        AppConfig(ads={"min_display_sec": -1.0})


def test_age_bounds_must_ascend_and_default_matches_legacy():
    assert AppConfig().demographics.age_bounds == (13.0, 18.0, 31.0, 51.0)
    with pytest.raises(ValidationError):
        AppConfig(demographics={"age_bounds": (18, 13, 31, 51)})


def test_tracker_thresholds_default_to_ultralytics_values():
    d = AppConfig().detector
    assert (d.track_high_thresh, d.track_low_thresh, d.new_track_thresh, d.match_thresh) == (0.25, 0.1, 0.25, 0.8)


def test_load_config_merges_region_profile():
    cfg = load_config(Path("configs/default.yaml"), region="vn")
    assert cfg.demographics.age_bounds == (16.0, 18.0, 31.0, 60.0)
    assert cfg.ui.language == "vi"
    assert cfg.ads.catalog_path.endswith("ads_vn.yaml")
    assert "senior" in cfg.ads.family_adult_buckets
    assert cfg.enhancement.dark_threshold == 75.0  # untouched keys keep base values
    assert load_config(Path("configs/default.yaml")).ui.language == "en"


def test_load_config_unknown_region_raises():
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/default.yaml"), region="atlantis")
