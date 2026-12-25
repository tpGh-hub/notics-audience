"""Background pipeline orchestrator connecting ingestion, vision models, ads, privacy, and DB."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import cv2
import numpy as np

from src.ads.catalog import AdItem, default_ad_catalog, load_catalog
from src.ads.engine import AdDecisionEngine
from src.api.schemas import (
    AdItemSchema,
    AdSwitchEventSchema,
    RuntimeConfigPatch,
    RuntimeConfigView,
    TelemetryPayload,
    VideoControlRequest,
)
from src.config import AppConfig
from src.pipeline.demographics import DemographicEstimate, DemographicEstimator
from src.pipeline.detector_tracker import PersonFaceTracker, TrackedPerson
from src.pipeline.engagement import EngagementSummary, EngagementTracker
from src.pipeline.enhancement import AdaptiveEnhancer
from src.pipeline.ingestion import FrameSource, FrameSourceError
from src.pipeline.privacy import PrivacyGuard
from src.pipeline.quality import HealthMonitor, assess_frame
from src.storage.db import AnalyticsDB, RollupRecord


logger = logging.getLogger(__name__)


def _ad_to_schema(ad: AdItem) -> AdItemSchema:
    return AdItemSchema(
        ad_id=ad.ad_id,
        title=ad.title,
        segment=ad.segment,
        media_url=ad.media_url,
        media_type=ad.media_type,
        tagline=ad.tagline,
    )


@dataclass(slots=True)
class PipelineSnapshot:
    jpeg_bytes: bytes | None
    telemetry: TelemetryPayload
    frame_seq: int = 0


class AnalyticsPipeline:
    """Runs real-time low-light DOOH analytics purely in RAM with anonymized DB rollups."""

    def __init__(
        self,
        cfg: AppConfig,
        db: AnalyticsDB | None = None,
        source_factory=None,
        tracker=None,
        demographics=None,
    ) -> None:
        self.cfg = cfg
        self.db = db or AnalyticsDB(cfg.storage.db_path)
        self._loop_video = True
        self._source_factory = source_factory or (
            lambda src, darken: FrameSource(source=src, demo_darken_factor=darken, loop_video=self._loop_video)
        )
        self._source: FrameSource | None = None

        self.enhancer = AdaptiveEnhancer(
            mode=cfg.enhancement.enhancer_mode,
            dark_threshold=cfg.enhancement.dark_threshold,
            gamma=cfg.enhancement.gamma,
            clahe_clip_limit=cfg.enhancement.clahe_clip_limit,
            device=cfg.detector.device,
            zero_dce_weights=cfg.enhancement.zero_dce_weights,
            luminance_stat=cfg.enhancement.luminance_stat,
            ema_alpha=cfg.enhancement.luminance_ema_alpha,
            dark_hysteresis=cfg.enhancement.dark_hysteresis,
            gamma_space=cfg.enhancement.gamma_space,
            denoise=cfg.enhancement.denoise,
            dehaze=cfg.enhancement.dehaze,
            roi_norm=cfg.engagement.roi_norm,
            noisy_above_sigma=cfg.quality.noisy_above_sigma,
        )
        self._tracker = tracker
        self._demographics = demographics
        self.engagement = EngagementTracker(
            roi_norm=cfg.engagement.roi_norm,
            lost_ttl_sec=cfg.engagement.lost_ttl_sec,
            line_y_norm=cfg.engagement.line_y_norm,
            min_face_attention_px=cfg.engagement.min_face_attention_px,
        )
        self._health = HealthMonitor(
            degraded_below=cfg.quality.degraded_below,
            unreliable_below=cfg.quality.unreliable_below,
            unreliable_after_sec=cfg.quality.unreliable_after_sec,
        )
        self.privacy = PrivacyGuard(
            privacy_blur=cfg.privacy.privacy_blur,
            blur_kernel=cfg.privacy.blur_kernel,
        )
        self.catalog = load_catalog(cfg.ads.catalog_path) if cfg.ads.catalog_path else default_ad_catalog()
        self.ad_engine = AdDecisionEngine(
            catalog=self.catalog,
            window_sec=cfg.ads.window_sec,
            min_display_sec=cfg.ads.min_display_sec,
            switch_margin=cfg.ads.switch_margin,
            family_adult_buckets=tuple(cfg.ads.family_adult_buckets),
            minor_safety_margin_years=cfg.ads.minor_safety_margin_years,
        )

        # Held for a whole frame (read + analysis) and by seek / source switch, so an old frame never lands in reset state.
        # Taken before _source_lock and _lock. pause_source() must not wait for it: a frame can be stuck loading a model.
        self._process_lock = threading.Lock()
        self._lock = threading.Lock()
        self._source_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._warmup_thread: threading.Thread | None = None
        self._paused = False
        self._playback_paused = False
        self._playback_speed = 1.0
        self._frame_idx = 0
        self._clock = time.monotonic()  # audience time in seconds, see _tick()
        self._last_tick: float | None = None
        self._last_flush_ts = time.monotonic()
        self._last_flushed_visitors = 0
        self._low_light_samples: list[int] = []
        self._ad_history: deque[AdSwitchEventSchema] = deque(maxlen=20)
        self._frame_times_ms: deque[float] = deque(maxlen=200)
        self._latest_jpeg: bytes | None = None
        self._jpeg_seq = 0

        initial_ad = self.ad_engine.default_ad
        self._latest_telemetry = TelemetryPayload(
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            status="idle",
            current_ad=_ad_to_schema(initial_ad),
            ad_reason="Awaiting video frames",
        )
        self._latest_summary: EngagementSummary | None = None
        self._latest_demos: dict[int, DemographicEstimate] = {}
        self._latest_ad_id: str = initial_ad.ad_id

    def _get_tracker(self):
        with self._init_lock:
            if self._tracker is None:
                self._tracker = PersonFaceTracker(
                    weights=self.cfg.detector.weights,
                    fallback_weights=self.cfg.detector.fallback_weights,
                    device=self.cfg.detector.device,
                    conf_thresh=self.cfg.detector.conf_thresh,
                    tracker_cfg=self.cfg.detector.tracker_cfg,
                    track_buffer=self.cfg.detector.track_buffer,
                    ioa_threshold=self.cfg.detector.ioa_threshold,
                    track_high_thresh=self.cfg.detector.track_high_thresh,
                    track_low_thresh=self.cfg.detector.track_low_thresh,
                    new_track_thresh=self.cfg.detector.new_track_thresh,
                    match_thresh=self.cfg.detector.match_thresh,
                    imgsz=self.cfg.detector.imgsz,
                )
            return self._tracker

    def _get_demographics(self):
        with self._init_lock:
            if self._demographics is None:
                self._demographics = DemographicEstimator(
                    model_id=self.cfg.demographics.model_id,
                    device=self.cfg.demographics.device,
                    infer_interval_frames=self.cfg.demographics.infer_interval_frames,
                    max_samples_per_id=self.cfg.demographics.max_samples_per_id,
                    min_crop_px=self.cfg.demographics.min_crop_px,
                    max_infer_per_frame=self.cfg.demographics.max_infer_per_frame,
                    async_inference=self.cfg.demographics.async_inference,
                    gender_min_confidence=self.cfg.demographics.gender_min_confidence,
                    min_gender_samples=self.cfg.demographics.min_gender_samples,
                    gender_body_min_confidence=self.cfg.demographics.gender_body_min_confidence,
                    age_bounds=self.cfg.demographics.age_bounds,
                    bucket_hysteresis_years=self.cfg.demographics.bucket_hysteresis_years,
                    max_age_dispersion_years=self.cfg.demographics.max_age_dispersion_years,
                    min_gender_vote_share=self.cfg.demographics.min_gender_vote_share,
                    min_samples_for_estimate=self.cfg.demographics.min_samples_for_estimate,
                    min_body_conf=self.cfg.demographics.min_body_conf,
                )
            return self._demographics

    def _release_source_locked(self) -> None:
        if self._source is not None:
            self._source.release()
            self._source = None

    def _source_meta(self) -> tuple[bool, float, float, float]:
        """Return (is_video_file, position_sec, duration_sec, fps)."""
        if self._source is None:
            return (False, 0.0, 0.0, self.cfg.input.target_fps)
        is_file = bool(getattr(self._source, "is_file", False))
        pos = float(getattr(self._source, "position_sec", 0.0))
        dur = float(getattr(self._source, "duration_sec", 0.0))
        fps = float(getattr(self._source, "fps", self.cfg.input.target_fps))
        return (is_file, pos, dur, fps)

    def _read_next_frame(self) -> tuple[np.ndarray | None, tuple[bool, float, float, float], bool]:
        with self._source_lock:
            if self._source is None:
                if self._paused:  # stopped while this frame was waiting for the lock: do not reopen the camera
                    return None, self._source_meta(), False
                self._source = self._source_factory(
                    self.cfg.input.source,
                    self.cfg.input.demo_darken_factor,
                )
            if hasattr(self._source, "loop_video"):
                self._source.loop_video = self._loop_video
            try:
                frame = self._source.read()
            except FrameSourceError:
                self._release_source_locked()
                raise
            looped = bool(getattr(self._source, "just_looped", False))
            meta = self._source_meta()
            if frame is None and not meta[0]:
                self._release_source_locked()
            return frame, meta, looped

    def _tick(self, is_file: bool, fps: float) -> float:
        """Advance audience time: one frame of video for files (whatever the processing speed or pauses), else wall time."""
        with self._lock:
            now = time.monotonic()
            if is_file:
                self._clock += 1.0 / max(1.0, fps)
            elif self._last_tick is not None:
                self._clock += now - self._last_tick
            self._last_tick = None if self._paused or is_file else now
            return self._clock

    @staticmethod
    def format_track_label(
        person: TrackedPerson,
        est: DemographicEstimate | None,
        eng,
    ) -> str:
        demo_str = (
            f"{est.age_bucket} (~{round(est.age)}y) {est.gender[0].upper()}"
            if est is not None
            else "scanning..."
        )
        dwell_str = f"{eng.roi_dwell_sec:.1f}s" if eng is not None else "0.0s"
        return f"ID#{person.track_id} | {demo_str} | {dwell_str}"

    @classmethod
    def _annotate_preview(
        cls,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        demos: dict[int, DemographicEstimate],
        summary: EngagementSummary,
    ) -> np.ndarray:
        for person in tracks:
            x1, y1, x2, y2 = person.body_box
            eng = summary.tracks.get(person.track_id)
            attn = eng.attention if eng else False
            color = (34, 197, 94) if attn else (245, 158, 11)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = cls.format_track_label(person, demos.get(person.track_id), eng)
            cv2.putText(
                frame,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame

    def _process_frame(
        self,
        raw_frame: np.ndarray,
        meta: tuple[bool, float, float, float],
        t_start: float,
    ) -> TelemetryPayload:
        now_iso = datetime.now(timezone.utc).isoformat()
        is_video_file, pos_sec, dur_sec, src_fps = meta
        now_ts = self._tick(is_video_file, src_fps)
        orig_frame = raw_frame
        max_side = self.cfg.input.max_side
        big = max(raw_frame.shape[:2])
        px_scale = 1.0
        if max_side and big > max_side:  # enhancement/blur cost scales with pixels; detector input is capped anyway
            scale = px_scale = max_side / big
            raw_frame = cv2.resize(
                raw_frame, (round(raw_frame.shape[1] * scale), round(raw_frame.shape[0] * scale)), interpolation=cv2.INTER_AREA
            )

        qcfg = self.cfg.quality
        roi = self.cfg.engagement.roi_norm
        raw_q = assess_frame(raw_frame, roi, self.cfg.enhancement.dark_threshold, qcfg.haze_above)
        enh = self.enhancer.enhance(raw_frame, quality=raw_q)
        lum = round(enh.luminance, 1)
        is_low_light = enh.is_low_light
        enh_mode_used = enh.mode_used
        work_frame = enh.frame
        # Health follows the *enhanced* frame: a dark scene the enhancer recovers is still usable.
        # Nothing was enhanced (the enhancer returned the very same frame): the first assessment already describes it.
        if work_frame is raw_frame:
            enh_q = raw_q
        else:
            enh_q = assess_frame(work_frame, roi, self.cfg.enhancement.dark_threshold, qcfg.haze_above)
        health = self._health.update(enh_q.score, now_ts)
        demographics_active = enh_q.score >= qcfg.min_for_demographics
        fallback = qcfg.fallback_on_unreliable and health == "unreliable"

        tracks = self._get_tracker().update(work_frame)
        self.engagement.px_scale = px_scale
        summary = self.engagement.update(tracks, work_frame.shape[:2], now_ts=now_ts)
        if demographics_active:
            demo_frame = raw_frame if self.cfg.enhancement.apply_to == "detector_only" else work_frame
            demographics = self._get_demographics()
            if hasattr(demographics, "px_scale"):
                demographics.px_scale = px_scale
            use_full_res = (
                px_scale < 1.0
                and isinstance(demographics, DemographicEstimator)
                and (self.cfg.enhancement.apply_to == "detector_only" or work_frame is raw_frame)
            )
            demo_est = (
                demographics.process(demo_frame, tracks, self._frame_idx, full_frame=orig_frame)
                if use_full_res
                else demographics.process(demo_frame, tracks, self._frame_idx)
            )
        else:  # keep what we already know about people still in view; run no new inference on a bad frame
            present = {t.track_id for t in tracks}
            demo_est = {tid: est for tid, est in self._latest_demos.items() if tid in present}
        if raw_q.is_grayscale:  # IR/night-vision: colour cues are gone, don't claim a gender
            demo_est = {tid: replace(est, gender="unknown") for tid, est in demo_est.items()}

        expired = self.engagement.pop_expired_ids()
        if expired:
            self._get_demographics().purge_ids(expired)

        decision = self.ad_engine.decide(summary, demo_est, now_ts=now_ts, force_default=fallback)

        age_counts = dict(Counter(est.age_bucket for est in demo_est.values()))
        gender_counts = dict(Counter(est.gender for est in demo_est.values()))

        preview = self.privacy.apply(work_frame, tracks)
        preview = self._annotate_preview(preview, tracks, demo_est, summary)
        ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        jpeg_bytes = buf.tobytes() if ok else None

        del orig_frame, raw_frame, enh, work_frame, preview

        elapsed = max(1e-4, time.perf_counter() - t_start)
        fps = round(1.0 / elapsed, 1)
        frame_time_ms = round(elapsed * 1000.0, 1)

        with self._lock:
            if self._paused:  # stopped while this frame was being analysed: keep the "paused" status and image
                return self._latest_telemetry
            self._frame_idx += 1
            self._low_light_samples.append(1 if is_low_light else 0)
            self._frame_times_ms.append(frame_time_ms)
            avg_fps, low_1_pct_fps, frameline = self._fps_metrics(self._frame_times_ms)
            if decision.switched:
                self._ad_history.appendleft(
                    AdSwitchEventSchema(
                        timestamp_iso=now_iso,
                        ad_id=decision.ad.ad_id,
                        title=decision.ad.title,
                        segment=decision.ad.segment,
                        reason=decision.reason,
                    )
                )
            self._latest_jpeg = jpeg_bytes
            if jpeg_bytes is not None:
                self._jpeg_seq += 1
            self._latest_summary = summary
            self._latest_demos = demo_est
            self._latest_ad_id = decision.ad.ad_id
            self._latest_telemetry = TelemetryPayload(
                timestamp_iso=now_iso,
                status="video_paused" if self._playback_paused else "running",
                fps=0.0 if self._playback_paused else fps,
                avg_fps=avg_fps,
                low_1_pct_fps=low_1_pct_fps,
                frame_time_ms=0.0 if self._playback_paused else frame_time_ms,
                frame_times_ms=frameline,
                luminance=lum,
                is_low_light=is_low_light,
                enhancer_mode_used=enh_mode_used,
                active_count=summary.active_count,
                unique_visitors_total=summary.unique_visitors_total,
                avg_dwell_sec=summary.avg_dwell_sec,
                attention_rate=summary.attention_rate,
                in_count=summary.in_count,
                out_count=summary.out_count,
                age_bucket_counts=age_counts,
                gender_counts=gender_counts,
                current_ad=_ad_to_schema(decision.ad),
                ad_reason=decision.reason,
                segment_scores=decision.segment_scores,
                ad_history=list(self._ad_history),
                is_video_file=is_video_file,
                video_paused=self._playback_paused,
                video_position_sec=pos_sec,
                video_duration_sec=dur_sec,
                playback_speed=self._playback_speed,
                loop_video=self._loop_video,
                frame_quality=enh_q.score,
                conditions=list(raw_q.conditions),
                health=health,
                demographics_active=demographics_active,
                targeting_mode="fallback" if fallback else "targeted",
                demographics_error=str(getattr(self._demographics, "last_error", "") or ""),
            )
            telemetry_out = self._latest_telemetry

        self.flush_rollup(force=False)
        return telemetry_out

    def step_once(self) -> TelemetryPayload:
        with self._process_lock:
            return self._step()

    def _step(self) -> TelemetryPayload:
        with self._lock:
            if self._paused or self._playback_paused:
                return self._latest_telemetry

        t_start = time.perf_counter()
        now_iso = datetime.now(timezone.utc).isoformat()

        try:
            raw_frame, meta, looped = self._read_next_frame()
        except FrameSourceError as exc:
            with self._lock:
                if self._paused:
                    return self._latest_telemetry
                self._latest_telemetry = self._latest_telemetry.model_copy(
                    update={
                        "timestamp_iso": now_iso,
                        "status": f"source_error: {exc}",
                        "active_count": 0,
                        "fps": 0.0,
                    }
                )
                return self._latest_telemetry

        if raw_frame is None:
            is_file, pos_sec, dur_sec, _ = meta
            with self._lock:
                if self._paused:
                    return self._latest_telemetry
                if is_file:
                    self._playback_paused = True
                self._latest_telemetry = self._latest_telemetry.model_copy(
                    update={
                        "timestamp_iso": now_iso,
                        "status": "end_of_stream",
                        "active_count": 0,
                        "fps": 0.0,
                        "is_video_file": is_file,
                        "video_paused": is_file,
                        "video_position_sec": dur_sec if is_file else pos_sec,
                        "video_duration_sec": dur_sec,
                    }
                )
                return self._latest_telemetry

        if looped:
            self._flush_and_reset()

        return self._process_frame(raw_frame, meta, t_start)

    def flush_rollup(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_flush_ts) < self.cfg.storage.flush_interval_sec:
            return
        with self._lock:
            if self._latest_summary is None or not self._low_light_samples:
                return
            summary = self._latest_summary
            demos = dict(self._latest_demos)
            ad_id = self._latest_ad_id
            samples = list(self._low_light_samples)
            self._low_light_samples.clear()
            delta_visitors = max(0, summary.unique_visitors_total - self._last_flushed_visitors)
            self._last_flushed_visitors = summary.unique_visitors_total
            self._last_flush_ts = now

        low_light_ratio = round(sum(samples) / len(samples), 3) if samples else 0.0
        rec = RollupRecord(
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            active_count=summary.active_count,
            unique_visitors_delta=delta_visitors,
            avg_dwell_sec=summary.avg_dwell_sec,
            attention_rate=summary.attention_rate,
            age_bucket_counts=dict(Counter(e.age_bucket for e in demos.values())),
            gender_counts=dict(Counter(e.gender for e in demos.values())),
            current_ad_id=ad_id,
            low_light_ratio=low_light_ratio,
        )
        self.db.insert_rollup(rec)

    def get_snapshot(self) -> PipelineSnapshot:
        with self._lock:
            return PipelineSnapshot(
                jpeg_bytes=self._latest_jpeg,
                telemetry=self._latest_telemetry,
                frame_seq=self._jpeg_seq,
            )

    def get_runtime_config(self) -> RuntimeConfigView:
        with self._lock:
            return RuntimeConfigView(
                source=self.cfg.input.source,
                demo_darken_factor=self.cfg.input.demo_darken_factor,
                enhancer_mode=self.cfg.enhancement.enhancer_mode,
                dark_threshold=self.cfg.enhancement.dark_threshold,
                privacy_blur=self.cfg.privacy.privacy_blur,
                min_display_sec=self.cfg.ads.min_display_sec,
                language=self.cfg.ui.language,
            )

    @staticmethod
    def _fps_metrics(times_ms: deque[float]) -> tuple[float, float, list[float]]:
        """Compute harmonic mean Avg FPS, 1% Low FPS (mean FPS of slowest 1% frames), and recent frametimes."""
        if not times_ms:
            return 0.0, 0.0, []
        vals = list(times_ms)
        total_ms = sum(vals)
        avg_fps = round((1000.0 * len(vals)) / total_ms, 1) if total_ms > 0 else 0.0
        k = max(1, math.ceil(len(vals) * 0.01))
        slowest = sorted(vals, reverse=True)[:k]
        avg_slow_ms = sum(slowest) / k
        low_1_pct = round(1000.0 / avg_slow_ms, 1) if avg_slow_ms > 0 else 0.0
        return avg_fps, low_1_pct, vals[-60:]

    @staticmethod
    def _make_paused_jpeg() -> bytes | None:
        canvas = np.full((360, 640, 3), 18, dtype=np.uint8)
        cv2.putText(
            canvas,
            "Camera / Source Stopped",
            (155, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (148, 163, 184),
            2,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else None

    def _flush_and_reset(self) -> None:
        """Save visitors counted since the last rollup, then forget every track. Call with _process_lock held."""
        try:
            self.flush_rollup(force=True)
        except Exception:  # a failed DB write must not leave the old video's tracks in the new one
            logger.exception("rollup flush before reset failed")
        with self._lock:
            self._reset_tracking_state_locked()

    def _reset_tracking_state_locked(self) -> None:
        self.engagement.reset()
        self._health.reset()
        self.enhancer.reset()
        if self._tracker is not None and hasattr(self._tracker, "reset"):
            self._tracker.reset()
        if self._demographics is not None:
            if hasattr(self._demographics, "reset"):
                self._demographics.reset()  # also discards a batch still running on the worker
            elif hasattr(self._demographics, "_states"):
                self._demographics._states.clear()
        self._last_flushed_visitors = 0
        self._low_light_samples.clear()
        self._latest_summary = None
        self._latest_demos = {}

    def pause_source(self) -> TelemetryPayload:
        """Stop capturing and release the active camera/video handle immediately."""
        paused_jpeg = self._make_paused_jpeg()
        # Flag first, release second: the loop checks _paused before opening a source, so it cannot reopen the camera.
        with self._lock:
            self._paused = True
            self._playback_paused = False
            self._last_tick = None  # time spent stopped is not dwell time
            self._frame_times_ms.clear()
            self._latest_jpeg = paused_jpeg
            if paused_jpeg is not None:
                self._jpeg_seq += 1
            self._latest_telemetry = self._latest_telemetry.model_copy(
                update={
                    "timestamp_iso": datetime.now(timezone.utc).isoformat(),
                    "status": "paused",
                    "active_count": 0,
                    "fps": 0.0,
                    "avg_fps": 0.0,
                    "low_1_pct_fps": 0.0,
                    "frame_time_ms": 0.0,
                    "frame_times_ms": [],
                    "is_video_file": False,
                    "video_paused": False,
                    "video_position_sec": 0.0,
                    "video_duration_sec": 0.0,
                }
            )
            telemetry = self._latest_telemetry
        with self._source_lock:
            self._release_source_locked()
        return telemetry

    def control_video(self, req: VideoControlRequest) -> TelemetryPayload:
        """Handle YouTube-style playback controls (play/pause/seek/step/speed/loop) on active video."""
        action = req.action
        if action == "set_speed" and req.speed is not None:
            with self._lock:
                self._playback_speed = float(req.speed)
                self._latest_telemetry = self._latest_telemetry.model_copy(
                    update={"playback_speed": self._playback_speed}
                )
                return self._latest_telemetry

        if action == "set_loop" and req.loop is not None:
            with self._source_lock:
                self._loop_video = bool(req.loop)
                if self._source is not None and hasattr(self._source, "loop_video"):
                    self._source.loop_video = self._loop_video
            with self._lock:
                self._latest_telemetry = self._latest_telemetry.model_copy(
                    update={"loop_video": self._loop_video}
                )
                return self._latest_telemetry

        if action in ("play", "pause", "toggle"):
            with self._lock:
                new_paused = (
                    False
                    if action == "play"
                    else (True if action == "pause" else not self._playback_paused)
                )
                was_eos = self._latest_telemetry.status == "end_of_stream"
            if not new_paused and was_eos:  # rewind before unpausing, or the loop reads the end of the file again
                with self._process_lock:
                    with self._source_lock:
                        if self._source is not None and hasattr(self._source, "seek_sec"):
                            self._source.seek_sec(0.0)
                    self._flush_and_reset()
            with self._lock:
                self._playback_paused = new_paused
                if not new_paused:
                    self._paused = False
                self._latest_telemetry = self._latest_telemetry.model_copy(
                    update={
                        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
                        "video_paused": self._playback_paused,
                        "status": "video_paused" if self._playback_paused else "running",
                        "fps": 0.0 if self._playback_paused else self._latest_telemetry.fps,
                    }
                )
                return self._latest_telemetry

        with self._process_lock:
            return self._seek(req)

    def _seek(self, req: VideoControlRequest) -> TelemetryPayload:
        """seek / step_back / step_forward: jump and immediately analyze the target frame."""
        action = req.action
        t_start = time.perf_counter()
        raw_frame = None
        meta = (False, 0.0, 0.0, self.cfg.input.target_fps)
        with self._source_lock:
            if self._source is not None and getattr(self._source, "is_file", False):
                if action == "seek" and req.position_sec is not None:
                    target = req.position_sec
                elif action == "step_back":
                    target = self._source.position_sec - abs(req.delta_sec or 5.0)
                else:
                    target = self._source.position_sec + abs(req.delta_sec or 5.0)
                self._source.seek_sec(target)
                raw_frame = self._source.read()
                meta = self._source_meta()

        if raw_frame is None:
            with self._lock:
                return self._latest_telemetry

        self._flush_and_reset()
        return self._process_frame(raw_frame, meta, t_start)

    def update_config(self, patch: RuntimeConfigPatch) -> RuntimeConfigView:
        new_source = None
        if patch.source is not None and patch.source != self.cfg.input.source:
            darken = (
                patch.demo_darken_factor
                if patch.demo_darken_factor is not None
                else self.cfg.input.demo_darken_factor
            )
            new_source = self._source_factory(patch.source, darken)

        if patch.source is None:
            return self._apply_patch(patch, None)
        with self._process_lock:
            return self._apply_patch(patch, new_source)

    def _apply_patch(self, patch: RuntimeConfigPatch, new_source: FrameSource | None) -> RuntimeConfigView:
        if new_source is not None:
            self._flush_and_reset()
        with self._source_lock:
            if patch.source is not None:
                with self._lock:  # before the slow release below, so a Stop arriving during the switch still wins
                    self._paused = False
                    self._playback_paused = False
                    if new_source is not None:
                        self._frame_times_ms.clear()
                        self._latest_jpeg = None
            if new_source is not None:
                self._release_source_locked()
                self._source = new_source
            elif patch.demo_darken_factor is not None and self._source is not None:
                self._source.demo_darken_factor = patch.demo_darken_factor

        with self._lock:
            if patch.source is not None:
                self.cfg.input.source = patch.source
            if patch.demo_darken_factor is not None:
                self.cfg.input.demo_darken_factor = patch.demo_darken_factor
            if patch.enhancer_mode is not None:
                self.cfg.enhancement.enhancer_mode = patch.enhancer_mode
                self.enhancer.mode = patch.enhancer_mode
            if patch.dark_threshold is not None:
                self.cfg.enhancement.dark_threshold = patch.dark_threshold
                self.enhancer.dark_threshold = patch.dark_threshold
            if patch.privacy_blur is not None:
                self.cfg.privacy.privacy_blur = patch.privacy_blur
                self.privacy.privacy_blur = patch.privacy_blur
            if patch.min_display_sec is not None:
                self.cfg.ads.min_display_sec = patch.min_display_sec
                self.ad_engine.min_display_sec = patch.min_display_sec
        return self.get_runtime_config()

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                try:
                    self._get_tracker()  # may download weights: do it before step_once() takes _process_lock
                    telemetry = self.step_once()
                except Exception as exc:
                    with self._lock:
                        self._latest_telemetry = self._latest_telemetry.model_copy(
                            update={
                                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
                                "status": f"pipeline_error: {exc}",
                                "active_count": 0,
                                "fps": 0.0,
                            }
                        )
                    self._stop_event.wait(1.0)
                    continue
                if telemetry.status in ("paused", "video_paused"):
                    self._stop_event.wait(0.15)
                    continue
                if telemetry.status == "end_of_stream" or telemetry.status.startswith("source_error"):
                    self._stop_event.wait(1.0)
                    continue

                with self._source_lock:
                    is_file, _, _, src_fps = self._source_meta()
                base_fps = src_fps if is_file else self.cfg.input.target_fps
                interval = 1.0 / max(1.0, base_fps * self._playback_speed)
                dt = time.perf_counter() - t0
                sleep_for = interval - dt
                if sleep_for > 0:
                    self._stop_event.wait(sleep_for)
                else:
                    time.sleep(0.001)  # let a waiting seek / source switch get _process_lock
        finally:
            with self._source_lock:
                self._release_source_locked()

    def _warmup_models(self) -> None:
        if self._stop_event.is_set():
            return

        def _warm_tracker() -> None:
            try:
                self._get_tracker()
            except Exception:
                pass

        t_trk = threading.Thread(target=_warm_tracker, name="tracker-warmup", daemon=True)
        t_trk.start()
        try:
            demo = self._get_demographics()
            if hasattr(demo, "warmup"):
                demo.warmup()
        except Exception:
            pass
        t_trk.join(timeout=1.0)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        if self._warmup_thread is None or not self._warmup_thread.is_alive():
            self._warmup_thread = threading.Thread(
                target=self._warmup_models, name="model-warmup", daemon=True
            )
            self._warmup_thread.start()
        self._thread = threading.Thread(target=self._run_loop, name="analytics-pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._thread is None or not self._thread.is_alive():
            with self._source_lock:
                self._release_source_locked()
            # After the pipeline thread has stopped, so it cannot start a new worker behind our back.
            if self._demographics is not None and hasattr(self._demographics, "close"):
                self._demographics.close()
