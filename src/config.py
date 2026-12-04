"""Typed configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class InputConfig(BaseModel):
    source: int | str = 0
    demo_darken_factor: float = Field(default=1.0, ge=0.1, le=1.0)
    target_fps: float = Field(default=25.0, gt=0.0, le=120.0)
    # Frames larger than this (longest side) are downscaled once up front; enhancement cost scales with pixels. 0 = native.
    max_side: int = 1280

    @field_validator("max_side")
    @classmethod
    def _max_side_ok(cls, v: int) -> int:
        if v != 0 and not 320 <= v <= 7680:
            raise ValueError("max_side must be 0 (native) or between 320 and 7680")
        return v


class EnhancementConfig(BaseModel):
    enhancer_mode: Literal["auto", "clahe_gamma", "zero_dce", "off"] = "auto"
    dark_threshold: float = Field(default=75.0, ge=0.0, le=255.0)
    gamma: float = Field(default=1.6, ge=0.5, le=5.0)
    clahe_clip_limit: float = Field(default=2.5, ge=0.5, le=10.0)
    zero_dce_weights: str | None = None
    luminance_stat: Literal["mean", "median"] = "median"  # median inside engagement.roi_norm ignores bright signs
    luminance_ema_alpha: float = Field(default=0.3, ge=0.05, le=1.0)  # 1.0 = no smoothing
    dark_hysteresis: float = Field(default=8.0, ge=0.0, le=100.0)
    gamma_space: Literal["bgr", "lab_l"] = "lab_l"  # "bgr" = legacy per-channel gamma
    denoise: bool = True
    dehaze: bool = True
    apply_to: Literal["both", "detector_only"] = "both"  # detector_only: demographics sees the raw frame


class DetectorConfig(BaseModel):
    weights: str = "models/yolov8x_person_face.pt"
    fallback_weights: str = "yolov8n.pt"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    conf_thresh: float = Field(default=0.25, ge=0.05, le=0.95)
    imgsz: int = Field(default=960, ge=320, le=2560)  # YOLO input size; 640 misses distant people in 1080p crowds
    tracker_cfg: str = "bytetrack.yaml"
    track_buffer: int = Field(default=60, ge=10, le=300)
    ioa_threshold: float = Field(default=0.6, ge=0.1, le=1.0)
    track_high_thresh: float = Field(default=0.25, ge=0.01, le=0.99)
    track_low_thresh: float = Field(default=0.1, ge=0.01, le=0.99)
    new_track_thresh: float = Field(default=0.25, ge=0.01, le=0.99)
    match_thresh: float = Field(default=0.8, ge=0.01, le=0.99)


class DemographicsConfig(BaseModel):
    model_id: str = "iitolstykh/mivolo_v2"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    # Minimum frames between refreshes of one person; with max_infer_per_frame small and a crowd it takes longer, and
    # fail-closed restricted ads stay blocked until a crowd's first estimates arrive.
    infer_interval_frames: int = Field(default=15, ge=1, le=300)
    max_samples_per_id: int = Field(default=5, ge=1, le=50)
    min_crop_px: int = Field(default=24, ge=8, le=256)
    # Run MiVOLO on a background thread so the video loop never waits for it (estimates lag by one batch).
    async_inference: bool = True
    # Max people per MiVOLO batch. A call costs ~14 ms + ~20 ms/person: with async_inference off, big batches stall the
    # loop for 0.5 s+ in crowds (use 1); with it on, a bigger batch only delays the next refresh, and is more efficient.
    # Default 8: with 1 a crowd of 36 got a gender for 6 people in 300 frames, with 8 for 11-12, at ~15-20% lower FPS (18 -> 15).
    max_infer_per_frame: int = Field(default=8, ge=1, le=64)
    # Upper bounds of child/teen/young_adult/adult; everything above is "senior". Bucket names stay fixed.
    age_bounds: tuple[float, float, float, float] = (13.0, 18.0, 31.0, 51.0)
    bucket_hysteresis_years: float = Field(default=1.5, ge=0.0, le=10.0)
    # Abstention: say "unknown" instead of guessing when the evidence is weak or contradictory.
    max_age_dispersion_years: float = Field(default=12.0, ge=1.0, le=60.0)
    min_gender_vote_share: float = Field(default=0.7, ge=0.5, le=1.0)
    min_samples_for_estimate: int = Field(default=1, ge=1, le=50)
    # Gender is the weakest output (near chance on small body-only crops in crowds), so it needs confident evidence:
    # a sample votes only if 2*p-1 >= gender_min_confidence, and at least min_gender_samples samples must vote.
    # Age keeps using every sample. Unknown gender is handled safely by the ad engine.
    gender_min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    min_gender_samples: int = Field(default=2, ge=1, le=20)
    # Stricter bar for body-only samples (no face crop): a body can look confidently like the wrong gender.
    gender_body_min_confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    # Skip body-only demographic inference when ByteTrack only recovered a very weak/occluded box (no face).
    min_body_conf: float = Field(default=0.25, ge=0.0, le=1.0)

    @field_validator("age_bounds")
    @classmethod
    def _bounds_ascend(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if v[0] <= 0 or not all(a < b for a, b in zip(v, v[1:])):
            raise ValueError("age_bounds must be positive and strictly ascending")
        return v


class EngagementConfig(BaseModel):
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    lost_ttl_sec: float = Field(default=3.0, gt=0.0, le=60.0)
    line_y_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    min_face_attention_px: int = Field(default=16, ge=4, le=256)


class AdsConfig(BaseModel):
    window_sec: float = Field(default=5.0, gt=0.5, le=120.0)
    min_display_sec: float = Field(default=12.0, ge=0.0, le=300.0)
    switch_margin: float = Field(default=1.2, ge=1.0, le=10.0)
    catalog_path: str | None = None  # YAML ad catalog; None = built-in default catalog
    # Age buckets that count as "family" when a child is also in view (multi-generation groups: add "senior").
    family_adult_buckets: list[Literal["teen", "young_adult", "adult", "senior"]] = ["young_adult", "adult"]
    # Extra years on top of an ad's min_audience_age, because age estimates are noisy.
    minor_safety_margin_years: float = Field(default=5.0, ge=0.0, le=30.0)


class PrivacyConfig(BaseModel):
    privacy_blur: bool = True
    blur_kernel: int = Field(default=51, ge=3, le=199)


class StorageConfig(BaseModel):
    db_path: str = "data/analytics.db"
    flush_interval_sec: float = Field(default=10.0, ge=0.0, le=3600.0)


class QualityConfig(BaseModel):
    degraded_below: float = Field(default=0.6, ge=0.0, le=1.0)
    unreliable_below: float = Field(default=0.3, ge=0.0, le=1.0)
    unreliable_after_sec: float = Field(default=5.0, ge=0.0, le=300.0)
    min_for_demographics: float = Field(default=0.35, ge=0.0, le=1.0)
    fallback_on_unreliable: bool = True
    haze_above: float = Field(default=0.35, ge=0.0, le=1.0)  # on the 10th-percentile dark channel, see quality.py
    noisy_above_sigma: float = Field(default=8.0, ge=0.0, le=100.0)


class UIConfig(BaseModel):
    language: Literal["en", "vi"] = "en"


class AppConfig(BaseModel):
    ui: UIConfig = Field(default_factory=UIConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    enhancement: EnhancementConfig = Field(default_factory=EnhancementConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    demographics: DemographicsConfig = Field(default_factory=DemographicsConfig)
    engagement: EngagementConfig = Field(default_factory=EngagementConfig)
    ads: AdsConfig = Field(default_factory=AdsConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | str = "configs/default.yaml", region: str | None = None) -> AppConfig:
    """Load and validate an AppConfig from YAML; `region` deep-merges configs/regions/<region>.yaml over it."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if region:
        region_path = cfg_path.parent / "regions" / f"{region}.yaml"
        if not region_path.exists():
            raise FileNotFoundError(f"Region profile not found: {region_path}")
        raw = _deep_merge(raw, yaml.safe_load(region_path.read_text(encoding="utf-8")) or {})
    return AppConfig(**raw)
