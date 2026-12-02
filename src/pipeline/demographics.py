"""Periodic batched MiVOLO v2 demographic estimation with quality-weighted voting and body-only fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
import torch

from src.pipeline.detector_tracker import Box, TrackedPerson, clamp_box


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
    samples: list[tuple[float, str, float]] = field(default_factory=list)
    current_bucket: str | None = None
    last_infer_frame: int = -10_000
    had_face_sample: bool = False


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

        self.config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        self.processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()
        self.dtype = dtype

    @torch.inference_mode()
    def predict_batch(
        self,
        face_crops: list[np.ndarray | None],
        body_crops: list[np.ndarray],
    ) -> list[tuple[float, str]]:
        if not body_crops:
            return []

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

        results: list[tuple[float, str]] = []
        id2label = getattr(self.config, "gender_id2label", None) or getattr(
            self.config, "id2label", {0: "male", 1: "female"}
        )
        # No gender output (or an unrecognised label) means "unknown", never a silent default to male.
        for age_val, g_idx in zip(ages, gender_probs or [None] * len(ages)):
            label = ""
            if g_idx is not None:
                idx_int = int(g_idx)
                label = str(id2label.get(idx_int, id2label.get(str(idx_int), ""))).lower()
            gender = "female" if "female" in label else ("male" if "male" in label else "unknown")
            results.append((max(1.0, min(100.0, float(age_val))), gender))
        return results


class DemographicEstimator:
    """Schedules periodic batched MiVOLO inference and stabilizes per-ID estimates via quality-weighted voting."""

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
    ) -> None:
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
        if self._backend is None:
            self._backend = MiVOLOBackend(model_id=self.model_id, device=self.device)
        return self._backend

    def _safe_crop(self, frame: np.ndarray, box: Box, min_px: int) -> np.ndarray | None:
        h, w = frame.shape[:2]
        clipped = clamp_box(box, width=w, height=h)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _compute_sample_weight(
        self,
        frame_shape: tuple[int, int],
        person: TrackedPerson,
        face_crop: np.ndarray | None,
        body_crop: np.ndarray,
    ) -> float:
        h, w = frame_shape[:2]
        m = self.edge_margin_px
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
        return round(weight * sharp_factor, 4)

    def process(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        frame_idx: int,
    ) -> dict[int, DemographicEstimate]:
        pending_ids: list[int] = []
        pending_faces: list[np.ndarray | None] = []
        pending_bodies: list[np.ndarray] = []
        pending_has_face: list[bool] = []
        pending_weights: list[float] = []

        for person in tracks:
            st = self._states.setdefault(person.track_id, _IdVoteState())
            has_face = person.face_box is not None
            due_initial = len(st.samples) == 0
            due_interval = (frame_idx - st.last_infer_frame) >= self.infer_interval_frames
            due_new_face = has_face and not st.had_face_sample

            if not (due_initial or due_interval or due_new_face):
                continue

            body_crop = self._safe_crop(frame, person.body_box, self.min_crop_px)
            if body_crop is None:
                continue
            face_crop = (
                self._safe_crop(frame, person.face_box, min(12, self.min_crop_px))
                if person.face_box is not None
                else None
            )

            sample_w = self._compute_sample_weight(frame.shape[:2], person, face_crop, body_crop)
            if len(st.samples) >= self.max_samples_per_id:
                min_kept_w = min(s[2] for s in st.samples)
                if not due_new_face and sample_w <= min_kept_w * 1.15:
                    st.last_infer_frame = frame_idx
                    continue

            pending_ids.append(person.track_id)
            pending_bodies.append(body_crop)
            pending_faces.append(face_crop)
            pending_has_face.append(face_crop is not None)
            pending_weights.append(sample_w)

        if pending_ids:
            preds = self._get_backend().predict_batch(pending_faces, pending_bodies)
            del pending_faces, pending_bodies
            for tid, has_face, sample_w, (age_val, gender_val) in zip(
                pending_ids, pending_has_face, pending_weights, preds
            ):
                st = self._states[tid]
                st.samples.append((float(age_val), gender_val, sample_w))
                if len(st.samples) > self.max_samples_per_id:
                    st.samples.sort(key=lambda s: s[2], reverse=True)
                    st.samples = st.samples[: self.max_samples_per_id]
                st.last_infer_frame = frame_idx
                if has_face:
                    st.had_face_sample = True

        estimates: dict[int, DemographicEstimate] = {}
        for person in tracks:
            st = self._states.get(person.track_id)
            if st is None or not st.samples:
                continue
            med_age = _weighted_median([(s[0], s[2]) for s in st.samples])
            gender_weights: dict[str, float] = {}
            for _, g_label, w in st.samples:
                gender_weights[g_label] = gender_weights.get(g_label, 0.0) + w
            top_gender, top_w = max(gender_weights.items(), key=lambda kv: kv[1])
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
            if not enough or (total_w > 0 and top_w / total_w < self.min_gender_vote_share):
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
        for tid in track_ids:
            self._states.pop(tid, None)
