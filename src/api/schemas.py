"""Pydantic request and telemetry schemas for the FastAPI server."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AdItemSchema(BaseModel):
    ad_id: str
    title: str
    segment: str
    media_url: str
    media_type: str
    tagline: str


class AdSwitchEventSchema(BaseModel):
    timestamp_iso: str
    ad_id: str
    title: str
    segment: str
    reason: str


class TelemetryPayload(BaseModel):
    timestamp_iso: str
    status: str = "running"
    fps: float = 0.0
    avg_fps: float = 0.0
    low_1_pct_fps: float = 0.0
    frame_time_ms: float = 0.0
    frame_times_ms: list[float] = Field(default_factory=list)
    luminance: float = 0.0
    is_low_light: bool = False
    enhancer_mode_used: str = "passthrough"
    active_count: int = 0
    unique_visitors_total: int = 0
    avg_dwell_sec: float = 0.0
    attention_rate: float = 0.0
    in_count: int = 0
    out_count: int = 0
    age_bucket_counts: dict[str, int] = Field(default_factory=dict)
    gender_counts: dict[str, int] = Field(default_factory=dict)
    current_ad: AdItemSchema
    ad_reason: str = ""
    segment_scores: dict[str, float] = Field(default_factory=dict)
    ad_history: list[AdSwitchEventSchema] = Field(default_factory=list)
    is_video_file: bool = False
    video_paused: bool = False
    video_position_sec: float = 0.0
    video_duration_sec: float = 0.0
    playback_speed: float = 1.0
    loop_video: bool = True
    frame_quality: float = 1.0
    conditions: list[str] = Field(default_factory=list)
    health: str = "ok"
    demographics_active: bool = True
    targeting_mode: str = "targeted"
    demographics_error: str = ""  # last failure of the demographics model, empty when healthy


class VideoControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "play",
        "pause",
        "toggle",
        "seek",
        "step_back",
        "step_forward",
        "set_speed",
        "set_loop",
    ]
    position_sec: float | None = Field(default=None, ge=0.0)
    delta_sec: float | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    loop: bool | None = None


class RuntimeConfigView(BaseModel):
    source: int | str
    demo_darken_factor: float
    enhancer_mode: str
    dark_threshold: float
    privacy_blur: bool
    min_display_sec: float
    language: str = "en"


class RuntimeConfigPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: int | str | None = None
    demo_darken_factor: float | None = Field(default=None, ge=0.1, le=1.0)
    enhancer_mode: Literal["auto", "clahe_gamma", "zero_dce", "off"] | None = None
    dark_threshold: float | None = Field(default=None, ge=0.0, le=255.0)
    privacy_blur: bool | None = None
    min_display_sec: float | None = Field(default=None, ge=0.0, le=300.0)

    @field_validator("source")
    @classmethod
    def validate_source_path(cls, value: int | str | None) -> int | str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("source cannot be a boolean")
        if isinstance(value, int):
            if value < 0:
                raise ValueError("webcam index must be >= 0")
            return value
        s = str(value).strip()
        if not s:
            raise ValueError("source cannot be empty")
        if s.isdigit():
            return int(s)
        if s.startswith(("rtsp://", "http://", "https://")):
            return s
        p = Path(s)
        if not p.is_file():
            raise ValueError(f"Video source file does not exist: {s}")
        return s
