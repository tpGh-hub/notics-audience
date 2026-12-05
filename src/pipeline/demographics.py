"""Periodic batched MiVOLO v2 demographic estimation with quality-weighted voting and body-only fallback."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
import torch

from src.pipeline.detector_tracker import Box, TrackedPerson, clamp_box


logger = logging.getLogger(__name__)

BUCKET_NAMES = ("child", "teen", "young_adult", "adult", "senior")
DEFAULT_AGE_BOUNDS = (13.0, 18.0, 31.0, 51.0)
AgeBounds = tuple[float, float, float, float]


def age_to_bucket(age: float, bounds: AgeBounds = DEFAULT_AGE_BOUNDS) -> str:
    """Map continuous predicted age into discrete DOOH audience buckets (bounds = upper edges of the first four)."""
    for name, upper in zip(BUCKET_NAMES, bounds):
        if age < upper:
            return name
    return BUCKET_NAMES[-1]


def _bucket_range(bucket: str, bounds: AgeBounds) -> tuple[float, float]:
    idx = BUCKET_NAMES.index(bucket)
    low = -1e9 if idx == 0 else bounds[idx - 1]
    high = 1e9 if idx == len(bounds) else bounds[idx]
    return low, high


def _resolve_bucket_with_hysteresis(
    age: float,
    prev_bucket: str | None,
    margin: float = 1.5,
    bounds: AgeBounds = DEFAULT_AGE_BOUNDS,
) -> str:
    """Keep previous bucket within +-margin of its boundary to prevent boundary jitter."""
    if prev_bucket in BUCKET_NAMES:
        low, high = _bucket_range(prev_bucket, bounds)
        if (low - margin) <= age < (high + margin):
            return prev_bucket
    return age_to_bucket(age, bounds)


def _weighted_median(samples: list[tuple[float, float]]) -> float:
    """Return weighted median of (value, weight) pairs."""
    ordered = sorted(samples, key=lambda s: s[0])
    total_w = sum(w for _, w in ordered)
    if total_w <= 0:
        return ordered[len(ordered) // 2][0]
    acc = 0.0
    half = total_w * 0.5
    for idx, (val, w) in enumerate(ordered):
        acc += w
        if abs(acc - half) < 1e-9 and idx + 1 < len(ordered):
            return (val + ordered[idx + 1][0]) * 0.5
        if acc >= half:
            return val
    return ordered[-1][0]


@dataclass(slots=True)
class DemographicEstimate:
    age: float
    age_bucket: str
    gender: str
    sample_count: int
    used_face: bool


@dataclass(slots=True)
class _IdVoteState:
    # (age, gender, weight, gender confidence, face crop used)
    samples: list[tuple[float, str, float, float, bool]] = field(default_factory=list)
    recovery_tries: int = 0  # extra samples taken while the track still lacks enough confident gender votes
    current_bucket: str | None = None
    last_infer_frame: int = -10_000
    had_face_sample: bool = False
    had_confident_face: bool = False
    best_face_px: int = 0


def _letterbox_bgr(im: np.ndarray, size: int) -> np.ndarray:
    """Resize preserving aspect ratio and pad with zeros to (size, size), matching MiVOLOImageProcessor."""
    h, w = im.shape[:2]
    if h == size and w == size:
        return im
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) * 0.5, (size - nh) * 0.5
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


class DemographicBackend(Protocol):
    def predict_batch(
        self,
        face_crops: list[np.ndarray | None],
        body_crops: list[np.ndarray],
    ) -> list[tuple[float, str]]:
        """Return list of (age, gender) predictions for each (face, body) pair."""


class MiVOLOBackend:
    """Hugging Face iitolstykh/mivolo_v2 FP16/FP32 inference backend."""

    def __init__(self, model_id: str = "iitolstykh/mivolo_v2", device: str = "auto") -> None:
        import inspect
        import timm.models._factory as _timm_factory
        import timm.models._helpers as _timm_helpers
        import timm.models._pretrained as _timm_pretrained
        import timm.models.volo as _timm_volo
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

        if not hasattr(_timm_helpers, "remap_checkpoint") and hasattr(_timm_helpers, "remap_state_dict"):
            _timm_helpers.remap_checkpoint = _timm_helpers.remap_state_dict
        if not hasattr(_timm_pretrained, "split_model_name_tag") and hasattr(_timm_factory, "split_model_name_tag"):
            _timm_pretrained.split_model_name_tag = _timm_factory.split_model_name_tag

        # timm >= 0.9 inserted pos_drop_rate into VOLO.__init__; mivolo passes 21 positional args
        if "pos_drop_rate" in inspect.signature(_timm_volo.VOLO.__init__).parameters and not getattr(
            _timm_volo.VOLO.__init__, "_mivolo_patched", False
        ):
            _orig_volo_init = _timm_volo.VOLO.__init__

            def _patched_volo_init(volo_self, *args, **kwargs):
                if len(args) == 21 and "pos_drop_rate" not in kwargs and isinstance(args[16], type):
                    args = args[:14] + (0.0,) + args[14:]
                return _orig_volo_init(volo_self, *args, **kwargs)

            _patched_volo_init._mivolo_patched = True
            _timm_volo.VOLO.__init__ = _patched_volo_init

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        def _load_local_first(loader, **kw):
            try:
                return loader.from_pretrained(model_id, local_files_only=True, **kw)
            except OSError:
                return loader.from_pretrained(model_id, **kw)

        self.config = _load_local_first(AutoConfig, trust_remote_code=True)
        self.processor = _load_local_first(AutoImageProcessor, trust_remote_code=True)
        self.model = _load_local_first(
            AutoModelForImageClassification,
            trust_remote_code=True,
            dtype=dtype,
        ).to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        self.model.eval()
        self.dtype = dtype
        self._input_size = int(getattr(self.processor, "input_size", 384))
        mean = getattr(self.processor, "mean", [0.485, 0.456, 0.406])
        std = getattr(self.processor, "std", [0.229, 0.224, 0.225])
        self._mean_t = torch.tensor(mean, device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self._std_t = torch.tensor(std, device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self._fast_prep = True

    def _prepare_batch_fast(self, crops: list[np.ndarray | None]) -> torch.Tensor:
        """Letterbox in uint8 and fuse BGR->RGB + normalize directly on target device (None stays zero)."""
        sz = self._input_size
        out = torch.zeros((len(crops), 3, sz, sz), device=self.device, dtype=self.dtype)
        valid_idx = [i for i, img in enumerate(crops) if img is not None]
        if valid_idx:
            arr = np.stack([_letterbox_bgr(crops[i], sz) for i in valid_idx])
            t = torch.from_numpy(arr).to(self.device)
            t = t[:, :, :, [2, 1, 0]].permute(0, 3, 1, 2).to(dtype=self.dtype).div_(255.0)
            t = t.sub_(self._mean_t).div_(self._std_t)
            out[valid_idx] = t
        if self.device.type == "cuda":
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def predict_batch(
        self,
        face_crops: list[np.ndarray | None],
        body_crops: list[np.ndarray],
    ) -> list[tuple[float, str]]:
        return [(age, gender) for age, gender, _ in self.predict_batch_conf(face_crops, body_crops)]

    @torch.inference_mode()
    def predict_batch_conf(
        self,
        face_crops: list[np.ndarray | None],
        body_crops: list[np.ndarray],
    ) -> list[tuple[float, str, float]]:
        """(age, gender, gender_confidence) per crop; confidence = 2*p(chosen class) - 1 in [0, 1], 0 when unknown."""
        if not body_crops:
            return []

        if getattr(self, "_fast_prep", False):
            body_px = self._prepare_batch_fast(body_crops)
            face_px = self._prepare_batch_fast(face_crops)
        else:
            blank = np.zeros((64, 64, 3), dtype=np.uint8)
            bgr_bodies = list(body_crops)
            bgr_faces = [f if f is not None else blank for f in face_crops]

            body_px = self.processor(images=bgr_bodies)["pixel_values"].to(self.device, dtype=self.dtype)
            face_px = self.processor(images=bgr_faces)["pixel_values"].to(self.device, dtype=self.dtype)
            for idx, f in enumerate(face_crops):
                if f is None:
                    face_px[idx].zero_()

        outputs = self.model(faces_input=face_px, body_input=body_px)
        ages = outputs.age_output.detach().float().cpu().view(-1).tolist()
        gender_probs = (
            outputs.gender_class_idx.detach().cpu().view(-1).tolist()
            if hasattr(outputs, "gender_class_idx")
            else None
        )
        if gender_probs is None and hasattr(outputs, "gender_output"):
            g_tensor = outputs.gender_output.detach().float().cpu()
            if g_tensor.ndim == 2 and g_tensor.shape[-1] >= 2:
                gender_probs = g_tensor.argmax(dim=-1).tolist()
            else:
                gender_probs = [1 if float(v) >= 0.5 else 0 for v in g_tensor.view(-1).tolist()]

        chosen_p = None
        if hasattr(outputs, "gender_probs"):  # probability of the predicted class (softmax over the two logits)
            chosen_p = outputs.gender_probs.detach().float().cpu().view(-1).tolist()
        results: list[tuple[float, str, float]] = []
        id2label = getattr(self.config, "gender_id2label", None) or getattr(
            self.config, "id2label", {0: "male", 1: "female"}
        )
        # No gender output (or an unrecognised label) means "unknown", never a silent default to male.
        for i, (age_val, g_idx) in enumerate(zip(ages, gender_probs or [None] * len(ages))):
            label = ""
            if g_idx is not None:
                idx_int = int(g_idx)
                label = str(id2label.get(idx_int, id2label.get(str(idx_int), ""))).lower()
            gender = "female" if "female" in label else ("male" if "male" in label else "unknown")
            if gender == "unknown":
                conf = 0.0
            elif chosen_p is not None and i < len(chosen_p):
                conf = max(0.0, min(1.0, 2.0 * float(chosen_p[i]) - 1.0))
            else:
                conf = 1.0  # backend gives no probability: do not gate on it
            results.append((max(1.0, min(100.0, float(age_val))), gender, conf))
        return results


@dataclass(slots=True)
class _Job:
    """One batch of crops for the model, cut on the pipeline thread (crops are copies, safe to use elsewhere)."""

    epoch: int
    frame_idx: int
    ids: list[int] = field(default_factory=list)
    faces: list[np.ndarray | None] = field(default_factory=list)
    bodies: list[np.ndarray] = field(default_factory=list)
    has_face: list[bool] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    face_px: list[int] = field(default_factory=list)


class DemographicEstimator:
    """Schedules periodic batched MiVOLO inference and stabilizes per-ID estimates via quality-weighted voting."""

    px_scale: float = 1.0  # runner sets this when it downscales frames, so pixel thresholds keep their native meaning

    def __init__(
        self,
        model_id: str = "iitolstykh/mivolo_v2",
        device: str = "auto",
        infer_interval_frames: int = 15,
        max_samples_per_id: int = 5,
        min_crop_px: int = 24,
        edge_margin_px: int = 4,
        backend: DemographicBackend | None = None,
        age_bounds: AgeBounds = DEFAULT_AGE_BOUNDS,
        bucket_hysteresis_years: float = 1.5,
        max_age_dispersion_years: float = 12.0,
        min_gender_vote_share: float = 0.7,
        min_samples_for_estimate: int = 1,
        max_infer_per_frame: int = 64,
        async_inference: bool = False,
        failure_backoff_sec: float = 1.0,
        gender_min_confidence: float = 0.0,
        min_gender_samples: int = 1,
        gender_body_min_confidence: float = 0.0,
        min_body_conf: float = 0.0,
    ) -> None:
        # Body-only crops can be confidently wrong (measured: 0.75 female on a man whose face gave 0.99 male), so they
        # may need a stricter confidence than face samples.
        self.gender_body_min_confidence = gender_body_min_confidence
        self.min_body_conf = min_body_conf
        # A sample votes for gender only if its confidence is high enough; gender needs min_gender_samples such votes
        # (age still uses every sample). Defaults keep the old behaviour for direct users; the config sets stricter ones.
        self.gender_min_confidence = gender_min_confidence
        self.min_gender_samples = min_gender_samples
        self.max_infer_per_frame = max_infer_per_frame
        self.async_inference = async_inference
        # One lock guards _states/_epoch/_busy: scheduling, the worker applying results, estimates, purge and reset.
        self._lock = threading.RLock()
        self._backend_lock = threading.Lock()
        self._epoch = 0  # bumped by reset(): results of jobs started before it are dropped (track ids get reused)
        self._busy = False  # a job is queued or running (async mode keeps at most one in flight)
        self._idle = threading.Event()
        self._idle.set()
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._last_error_log = 0.0
        # After a failed model call/load: no new jobs for failure_backoff_sec * 2^(streak-1) (max 30 s), so a broken
        # model is not retried every frame. last_error is shown in telemetry until a job succeeds again.
        self.failure_backoff_sec = failure_backoff_sec
        self.last_error = ""
        self._fail_streak = 0
        self._backoff_until = 0.0
        self.max_age_dispersion_years = max_age_dispersion_years
        self.min_gender_vote_share = min_gender_vote_share
        self.min_samples_for_estimate = min_samples_for_estimate
        self.age_bounds = age_bounds
        self.bucket_hysteresis_years = bucket_hysteresis_years
        self.model_id = model_id
        self.device = device
        self.infer_interval_frames = infer_interval_frames
        self.max_samples_per_id = max_samples_per_id
        self.min_crop_px = min_crop_px
        self.edge_margin_px = edge_margin_px
        self._backend = backend
        self._states: dict[int, _IdVoteState] = {}

    def _get_backend(self) -> DemographicBackend:
        with self._backend_lock:
            if self._backend is None:
                self._backend = MiVOLOBackend(model_id=self.model_id, device=self.device)
            return self._backend

    def warmup(self) -> None:
        """Pre-load the demographic backend and warm CUDA kernels so the first live batch does not stall."""
        try:
            backend = self._get_backend()
            if isinstance(backend, MiVOLOBackend) and backend.device.type == "cuda":
                backend.predict_batch_conf([None], [np.zeros((64, 64, 3), dtype=np.uint8)])
        except Exception as exc:
            with self._lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Demographic model warmup failed (will retry lazily): %s", exc)

    def _is_vote(self, sample: tuple[float, str, float, float, bool]) -> bool:
        """Does this sample count as a gender vote (a real label with enough confidence for its input type)?"""
        _, gender, _, conf, used_face = sample
        if gender not in ("male", "female"):
            return False
        need = self.gender_min_confidence if used_face else max(self.gender_min_confidence, self.gender_body_min_confidence)
        return conf >= need

    def _votes_needed(self) -> int:
        return max(1, min(self.min_gender_samples, self.max_samples_per_id))  # never more than the track can hold

    def _crop_box(
        self, frame: np.ndarray, box: Box, min_px: int, px_scale: float | None = None
    ) -> Box | None:
        """The in-frame box if it is big enough to crop, else None (no pixels copied)."""
        h, w = frame.shape[:2]
        clipped = clamp_box(box, width=w, height=h)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        scale = self.px_scale if px_scale is None else px_scale
        min_px = max(1, round(min_px * scale))
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            return None
        return clipped

    def _safe_crop(
        self, frame: np.ndarray, box: Box, min_px: int, px_scale: float | None = None
    ) -> np.ndarray | None:
        clipped = self._crop_box(frame, box, min_px, px_scale=px_scale)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        return frame[y1:y2, x1:x2].copy()

    def _compute_sample_weight(
        self,
        frame_shape: tuple[int, int],
        person: TrackedPerson,
        face_crop: np.ndarray | None,
        body_crop: np.ndarray,
        px_scale: float | None = None,
    ) -> float:
        h, w = frame_shape[:2]
        scale = self.px_scale if px_scale is None else px_scale
        m = max(1, round(self.edge_margin_px * scale))
        weight = 3.0 if face_crop is not None else 1.0

        bx1, by1, bx2, _ = person.body_box
        body_truncated = bx1 <= m or by1 <= m or bx2 >= (w - m)
        face_truncated = False
        if person.face_box is not None:
            fx1, fy1, fx2, fy2 = person.face_box
            face_truncated = fx1 <= m or fy1 <= m or fx2 >= (w - m) or fy2 >= (h - m)

        if body_truncated or face_truncated:
            weight *= 0.35

        ref_crop = face_crop if face_crop is not None else body_crop
        gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_factor = max(0.4, min(1.5, lap_var / 100.0))
        # Laplacian variance peaks on tiny noisy crops, so scale faces by size: a 16 px face counts a third of a 48 px+ one.
        size_factor = 1.0
        if face_crop is not None:
            size_factor = max(0.25, min(1.0, min(face_crop.shape[:2]) / (48.0 * scale)))
        return round(weight * sharp_factor * size_factor, 4)

    @staticmethod
    def _scale_box(box: Box, sx: float, sy: float) -> Box:
        return (round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy))

    def process(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        frame_idx: int,
        *,
        full_frame: np.ndarray | None = None,
    ) -> dict[int, DemographicEstimate]:
        """Return the current estimate per track. Inference runs inline, or on the worker when async_inference is on
        (then the estimates lag by one batch but this call never waits for the model)."""
        job: _Job | None = None
        with self._lock:
            idle = not (self.async_inference and self._busy)  # one job in flight: do not pile up stale crops
            if idle and time.monotonic() >= self._backoff_until:
                job = self._schedule(frame, tracks, frame_idx, full_frame=full_frame)
            if job is not None and self.async_inference:
                self._submit(job)
                job = None
        if job is not None:
            self._run_job(job)
        with self._lock:
            return self._assemble(tracks)

    def _schedule(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        frame_idx: int,
        full_frame: np.ndarray | None = None,
    ) -> "_Job | None":
        job = _Job(epoch=self._epoch, frame_idx=frame_idx)
        crop_src = full_frame if full_frame is not None else frame
        crop_scale = 1.0 if full_frame is not None else self.px_scale
        sx = (full_frame.shape[1] / max(1, frame.shape[1])) if full_frame is not None else 1.0
        sy = (full_frame.shape[0] / max(1, frame.shape[0])) if full_frame is not None else 1.0
        min_face_px = min(12, self.min_crop_px)
        better_face_cooldown = max(2, self.infer_interval_frames // 3)

        # Who is due this frame, most urgent first: no estimate yet, then a newly visible/much clearer face, then stalest.
        due: list[tuple[tuple[int, int], TrackedPerson, _IdVoteState, bool, int]] = []
        for person in tracks:
            crop_person = (
                TrackedPerson(
                    person.track_id,
                    self._scale_box(person.body_box, sx, sy),
                    person.body_conf,
                    self._scale_box(person.face_box, sx, sy) if person.face_box is not None else None,
                    person.face_conf,
                )
                if full_frame is not None
                else person
            )
            st = self._states.setdefault(person.track_id, _IdVoteState())
            croppable_face = (
                self._crop_box(crop_src, crop_person.face_box, min_face_px, px_scale=crop_scale)
                if crop_person.face_box is not None
                else None
            )
            # Low-confidence ByteTrack Stage 2 body-only boxes are often heavily occluded silhouettes; skip MiVOLO on them.
            if croppable_face is None and person.body_conf < self.min_body_conf:
                continue

            face_min_native = (
                round(min(croppable_face[2] - croppable_face[0], croppable_face[3] - croppable_face[1]) / max(1e-6, crop_scale))
                if croppable_face is not None
                else 0
            )
            due_initial = len(st.samples) == 0
            need_votes = sum(self._is_vote(s) for s in st.samples) < self._votes_needed()
            due_interval = (frame_idx - st.last_infer_frame) >= self.infer_interval_frames
            # Only a face we can actually crop jumps the queue: an uncroppable (tiny/clipped) one would stay "new" forever.
            due_new_face = croppable_face is not None and not st.had_face_sample
            # If the first face was tiny/blurry and failed gender confidence, reprioritize once a clearly larger face appears.
            due_better_face = (
                croppable_face is not None
                and st.had_face_sample
                and not st.had_confident_face
                and (frame_idx - st.last_infer_frame) >= better_face_cooldown
                and face_min_native >= max(24, round(st.best_face_px * 1.5))
            )
            due_face_jump = due_new_face or due_better_face
            if not (due_initial or due_interval or due_face_jump):
                continue
            rank = 0 if due_initial else (1 if due_face_jump else (2 if need_votes else 3))
            due.append(((rank, st.last_infer_frame), crop_person, st, due_face_jump, face_min_native))
        due.sort(key=lambda d: d[0])

        for _, crop_person, st, due_face_jump, face_min_native in due:
            if len(job.ids) >= self.max_infer_per_frame:
                break  # the rest stay due and are served on the next frames/batches

            body_crop = self._safe_crop(crop_src, crop_person.body_box, self.min_crop_px, px_scale=crop_scale)
            if body_crop is None:
                continue
            face_crop = (
                self._safe_crop(crop_src, crop_person.face_box, min_face_px, px_scale=crop_scale)
                if crop_person.face_box is not None
                else None
            )

            sample_w = self._compute_sample_weight(
                crop_src.shape[:2], crop_person, face_crop, body_crop, px_scale=crop_scale
            )
            if len(st.samples) >= self.max_samples_per_id:
                min_kept_w = min(s[2] for s in st.samples)
                # Still short of confident gender votes: keep trying (bounded) even with an unremarkable sample.
                short = (
                    sum(self._is_vote(s) for s in st.samples) < self._votes_needed()
                    and st.recovery_tries < self.max_samples_per_id
                )
                if not due_face_jump and not short and sample_w <= min_kept_w * 1.15:
                    st.last_infer_frame = frame_idx
                    continue
                if short:
                    st.recovery_tries += 1

            job.ids.append(crop_person.track_id)
            job.bodies.append(body_crop)
            job.faces.append(face_crop)
            job.has_face.append(face_crop is not None)
            job.face_px.append(face_min_native)
            job.weights.append(sample_w)
        return job if job.ids else None

    def _run_job(self, job: "_Job") -> None:
        try:
            backend = self._get_backend()
            with_conf = getattr(backend, "predict_batch_conf", None)  # the slow part below runs outside the lock
            raw = with_conf(job.faces, job.bodies) if with_conf else backend.predict_batch(job.faces, job.bodies)
            preds = [(p[0], p[1], p[2] if len(p) > 2 else 1.0) for p in raw]
        except Exception as exc:
            with self._lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._fail_streak += 1
                wait = min(30.0, self.failure_backoff_sec * 2 ** (self._fail_streak - 1))
                self._backoff_until = time.monotonic() + wait
                if job.epoch == self._epoch:  # push the failed tracks behind everyone else so they cannot hog the slot
                    for tid in job.ids:
                        st = self._states.get(tid)
                        if st is not None:
                            st.last_infer_frame = job.frame_idx
            raise
        with self._lock:
            self.last_error = ""
            self._fail_streak = 0
            if job.epoch != self._epoch:
                return  # reset() ran meanwhile: these ids now belong to a different video/scene
            face_px_list = job.face_px or [0] * len(job.ids)
            for tid, has_face, fpx, sample_w, (age_val, gender_val, gender_conf) in zip(
                job.ids, job.has_face, face_px_list, job.weights, preds
            ):
                st = self._states.get(tid)
                if st is None:
                    continue  # purged while the model was running: do not bring the track back
                sample = (float(age_val), gender_val, sample_w, float(gender_conf), has_face)
                st.samples.append(sample)
                if len(st.samples) > self.max_samples_per_id:
                    # Voters first, then weight: a heavy non-voting sample must not push out a confident vote.
                    st.samples.sort(key=lambda sm: (self._is_vote(sm), sm[2]), reverse=True)
                    st.samples = st.samples[: self.max_samples_per_id]
                st.last_infer_frame = job.frame_idx
                if has_face:
                    st.had_face_sample = True
                    st.best_face_px = max(st.best_face_px, fpx)
                    if self._is_vote(sample):
                        st.had_confident_face = True

    def _submit(self, job: "_Job") -> None:
        self._busy = True
        self._idle.clear()
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, name="demographics-worker", daemon=True)
            self._worker.start()
        self._jobs.put(job)

    def _worker_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._run_job(job)  # the model also loads here on first use, not on the pipeline thread
            except Exception:  # keep serving later jobs; log at most every 30 s
                now = time.monotonic()
                if now - self._last_error_log > 30.0:
                    self._last_error_log = now
                    logger.exception("demographic inference failed (will retry on later frames)")
            finally:
                with self._lock:
                    self._busy = False
                self._idle.set()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until no inference job is queued or running (mainly for tests and shutdown)."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        """Stop the worker thread (after the running job, if any)."""
        worker, self._worker = self._worker, None
        if worker is not None and worker.is_alive():
            self._jobs.put(None)
            worker.join(timeout=10.0)

    def reset(self) -> None:
        """Forget every track (source switch). Jobs already running are discarded when they finish."""
        with self._lock:
            self._epoch += 1
            self._states.clear()
            self._backoff_until = 0.0
            self._fail_streak = 0

    def _assemble(self, tracks: list[TrackedPerson]) -> dict[int, DemographicEstimate]:
        estimates: dict[int, DemographicEstimate] = {}
        for person in tracks:
            st = self._states.get(person.track_id)
            if st is None or not st.samples:
                continue
            med_age = _weighted_median([(s[0], s[2]) for s in st.samples])
            gender_weights: dict[str, float] = {}
            n_votes = 0
            for sample in st.samples:
                if self._is_vote(sample):
                    gender_weights[sample[1]] = gender_weights.get(sample[1], 0.0) + sample[2]
                    n_votes += 1
            top_gender, top_w = max(gender_weights.items(), key=lambda kv: kv[1]) if gender_weights else ("unknown", 0.0)
            total_w = sum(gender_weights.values())
            age_dispersion = _weighted_median([(abs(s[0] - med_age), s[2]) for s in st.samples])
            enough = len(st.samples) >= self.min_samples_for_estimate
            if enough and age_dispersion <= self.max_age_dispersion_years:
                bucket = _resolve_bucket_with_hysteresis(
                    med_age, st.current_bucket, self.bucket_hysteresis_years, self.age_bounds
                )
                st.current_bucket = bucket
            else:
                bucket = "unknown"  # samples disagree or too few: abstain, keep hysteresis state untouched
            if not enough or n_votes < self._votes_needed() or (
                total_w > 0 and top_w / total_w < self.min_gender_vote_share
            ):
                top_gender = "unknown"
            estimates[person.track_id] = DemographicEstimate(
                age=round(med_age, 1),
                age_bucket=bucket,
                gender=top_gender,
                sample_count=len(st.samples),
                used_face=st.had_face_sample,
            )
        return estimates

    def purge_ids(self, track_ids: list[int]) -> None:
        with self._lock:
            for tid in track_ids:
                self._states.pop(tid, None)
