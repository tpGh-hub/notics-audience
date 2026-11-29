"""Typed configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class InputConfig(BaseModel):
    source: int | str = 0
    demo_darken_factor: float = Field(default=1.0, ge=0.1, le=1.0)
    target_fps: float = Field(default=25.0, gt=0.0, le=120.0)


class EnhancementConfig(BaseModel):
    enhancer_mode: Literal["auto", "clahe_gamma", "zero_dce", "off"] = "auto"
    dark_threshold: float = Field(default=75.0, ge=0.0, le=255.0)
    gamma: float = Field(default=1.6, ge=0.5, le=5.0)
    clahe_clip_limit: float = Field(default=2.5, ge=0.5, le=10.0)
    zero_dce_weights: str | None = None


class DetectorConfig(BaseModel):
    weights: str = "models/yolov8x_person_face.pt"
    fallback_weights: str = "yolov8n.pt"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    conf_thresh: float = Field(default=0.25, ge=0.05, le=0.95)
    tracker_cfg: str = "bytetrack.yaml"
    track_buffer: int = Field(default=60, ge=10, le=300)
    ioa_threshold: float = Field(default=0.6, ge=0.1, le=1.0)


class DemographicsConfig(BaseModel):
    model_id: str = "iitolstykh/mivolo_v2"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    infer_interval_frames: int = Field(default=15, ge=1, le=300)
    max_samples_per_id: int = Field(default=5, ge=1, le=50)
    min_crop_px: int = Field(default=24, ge=8, le=256)


class EngagementConfig(BaseModel):
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    lost_ttl_sec: float = Field(default=3.0, gt=0.0, le=60.0)
    line_y_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    min_face_attention_px: int = Field(default=16, ge=4, le=256)


class AdsConfig(BaseModel):
    window_sec: float = Field(default=5.0, gt=0.5, le=120.0)
    min_display_sec: float = Field(default=12.0, ge=0.0, le=300.0)
    switch_margin: float = Field(default=1.2, ge=1.0, le=10.0)


class PrivacyConfig(BaseModel):
    privacy_blur: bool = True
    blur_kernel: int = Field(default=51, ge=3, le=199)


class StorageConfig(BaseModel):
    db_path: str = "data/analytics.db"
    flush_interval_sec: float = Field(default=10.0, ge=0.0, le=3600.0)


class AppConfig(BaseModel):
    input: InputConfig = Field(default_factory=InputConfig)
    enhancement: EnhancementConfig = Field(default_factory=EnhancementConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    demographics: DemographicsConfig = Field(default_factory=DemographicsConfig)
    engagement: EngagementConfig = Field(default_factory=EngagementConfig)
    ads: AdsConfig = Field(default_factory=AdsConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def load_config(path: Path | str = "configs/default.yaml") -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return AppConfig(**raw)
