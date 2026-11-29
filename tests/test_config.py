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
