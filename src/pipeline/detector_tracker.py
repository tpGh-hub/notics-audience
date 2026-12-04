"""YOLOv8 person+face detection, ByteTrack/BoT-SORT tracking, face-to-body pairing, and close-up face rescue."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch


logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(slots=True)
class TrackedPerson:
    track_id: int
    body_box: Box
    body_conf: float
    face_box: Box | None
    face_conf: float | None


class TrackerBackend(Protocol):
    def track(self, frame: np.ndarray) -> tuple[list[dict], list[tuple[Box, float]]]:
        """Return (tracked_persons, detected_faces)."""


def clamp_box(box: tuple[float, float, float, float], width: int, height: int) -> Box | None:
    """Clip a floating-point box to frame bounds; return None if area is empty."""
    x1 = max(0, min(width, int(round(box[0]))))
    y1 = max(0, min(height, int(round(box[1]))))
    x2 = max(0, min(width, int(round(box[2]))))
    y2 = max(0, min(height, int(round(box[3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def synthesize_upper_body_box(face_box: Box, width: int, height: int) -> Box | None:
    """Synthesize an upper-body box around a close-up face when person detection misses."""
    fx1, fy1, fx2, fy2 = face_box
    fw = max(1, fx2 - fx1)
    fh = max(1, fy2 - fy1)
    bx1 = fx1 - 0.8 * fw
    by1 = fy1 - 0.15 * fh
    bx2 = fx2 + 0.8 * fw
    by2 = fy2 + 2.5 * fh
    return clamp_box((bx1, by1, bx2, by2), width=width, height=height)


def _box_iou(a: Box, b: Box) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(1e-6, area_a + area_b - inter)


def _ioa_face_in_body(face_box: Box, body_box: Box) -> float:
    fx1, fy1, fx2, fy2 = face_box
    bx1, by1, bx2, by2 = body_box
    ix1 = max(fx1, bx1)
    iy1 = max(fy1, by1)
    ix2 = min(fx2, bx2)
    iy2 = min(fy2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    face_area = float((fx2 - fx1) * (fy2 - fy1))
    return inter / face_area if face_area > 0 else 0.0


class _FaceRescueTracker:
    """Assigns stable negative track IDs (-1, -2, ...) to unmatched close-up faces across frames."""

    def __init__(self, iou_thresh: float = 0.25, ttl_frames: int = 30) -> None:
        self.iou_thresh = iou_thresh
        self.ttl_frames = ttl_frames
        self._next_id = -1
        self._frame_num = 0
        self._active: dict[int, tuple[Box, int]] = {}

    def match(self, unmatched_faces: list[tuple[Box, float]]) -> list[tuple[int, Box, float]]:
        self._frame_num += 1
        assigned: list[tuple[int, Box, float]] = []
        used_ids: set[int] = set()

        for f_box, f_conf in unmatched_faces:
            best_id = None
            best_iou = self.iou_thresh
            for tid, (prev_box, _) in self._active.items():
                if tid in used_ids:
                    continue
                iou = _box_iou(f_box, prev_box)
                if iou >= best_iou:
                    best_iou = iou
                    best_id = tid
            if best_id is None:
                best_id = self._next_id
                self._next_id -= 1
            used_ids.add(best_id)
            self._active[best_id] = (f_box, self._frame_num)
            assigned.append((best_id, f_box, f_conf))

        stale = [
            tid
            for tid, (_, last_seen) in self._active.items()
            if (self._frame_num - last_seen) > self.ttl_frames
        ]
        for tid in stale:
            del self._active[tid]
        return assigned

    def reset(self) -> None:
        """Clear rescued face tracks and reset the negative ID sequence."""
        self._next_id = -1
        self._frame_num = 0
        self._active.clear()


def pair_faces_to_persons(
    persons: list[dict],
    faces: list[tuple[Box, float]],
    ioa_threshold: float = 0.6,
    frame_shape: tuple[int, int] | None = None,
    rescue_tracker: _FaceRescueTracker | None = None,
) -> list[TrackedPerson]:
    """Match detected faces to tracked persons and optionally rescue unmatched close-up faces."""
    candidates: list[tuple[float, int, int]] = []
    for p_idx, p in enumerate(persons):
        body_box = p["body_box"]
        for f_idx, (face_box, face_conf) in enumerate(faces):
            ioa = _ioa_face_in_body(face_box, body_box)
            if ioa >= ioa_threshold:
                candidates.append((ioa * 10.0 + face_conf, p_idx, f_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    assigned_p: dict[int, tuple[Box, float]] = {}
    used_faces: set[int] = set()
    for _, p_idx, f_idx in candidates:
        if p_idx in assigned_p or f_idx in used_faces:
            continue
        assigned_p[p_idx] = faces[f_idx]
        used_faces.add(f_idx)

    paired: list[TrackedPerson] = []
    for p_idx, p in enumerate(persons):
        matched = assigned_p.get(p_idx)
        paired.append(
            TrackedPerson(
                track_id=int(p["track_id"]),
                body_box=p["body_box"],
                body_conf=float(p["body_conf"]),
                face_box=matched[0] if matched else None,
                face_conf=float(matched[1]) if matched else None,
            )
        )

    if rescue_tracker is not None and frame_shape is not None:
        h, w = frame_shape[:2]
        unmatched = [faces[i] for i in range(len(faces)) if i not in used_faces]
        for rescue_id, f_box, f_conf in rescue_tracker.match(unmatched):
            synth_body = synthesize_upper_body_box(f_box, width=w, height=h)
            if synth_body is None:
                continue
            paired.append(
                TrackedPerson(
                    track_id=rescue_id,
                    body_box=synth_body,
                    body_conf=float(f_conf) * 0.8,
                    face_box=f_box,
                    face_conf=float(f_conf),
                )
            )
    return paired


class UltralyticsTrackerBackend:
    """Ultralytics YOLOv8 detector paired with a person-only ByteTrack/BoT-SORT instance."""

    imgsz: int = 960  # overridden per instance by the constructor

    def __init__(
        self,
        weights: str = "models/yolov8x_person_face.pt",
        fallback_weights: str = "yolov8n.pt",
        device: str = "auto",
        conf_thresh: float = 0.25,
        tracker_cfg: str = "bytetrack.yaml",
        track_buffer: int = 60,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        match_thresh: float = 0.8,
        imgsz: int = 960,
    ) -> None:
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self._supports_quantize = "quantize" in DEFAULT_CFG_DICT

        resolved_weights = self._resolve_weights(weights, fallback_weights)
        self.model = YOLO(resolved_weights)
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.person_cls = next((k for k, v in names.items() if v == "person"), 0)
        self.face_cls = next((k for k, v in names.items() if v == "face"), None)
        self.target_classes = (
            [self.person_cls, self.face_cls] if self.face_cls is not None else [self.person_cls]
        )
        bt_args = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_cfg)))
        bt_args.track_buffer = track_buffer
        # conf_thresh only filters faces; whether a low-confidence person becomes a track is decided here.
        bt_args.track_high_thresh = track_high_thresh
        bt_args.track_low_thresh = track_low_thresh
        bt_args.new_track_thresh = new_track_thresh
        bt_args.match_thresh = match_thresh
        if "botsort" in str(tracker_cfg).lower():
            self.byte_tracker = BOTSORT(bt_args)
        else:
            self.byte_tracker = BYTETracker(bt_args)

    @staticmethod
    def _resolve_weights(weights: str, fallback_weights: str) -> str:
        w_path = Path(weights)
        if w_path.exists():
            return str(w_path)
        try:
            from huggingface_hub import hf_hub_download

            w_path.parent.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo_id="iitolstykh/YOLO-Face-Person-Detector",
                filename="yolov8x_person_face.pt",
                local_dir=str(w_path.parent),
            )
            return downloaded
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "Could not download yolov8x_person_face.pt (%s); falling back to %s (face class may be absent)",
                exc,
                fallback_weights,
            )
            return fallback_weights

    def _precision_kwargs(self) -> dict:
        if self.device == "cpu":
            return {}
        if getattr(self, "_supports_quantize", True):
            return {"quantize": "fp16"}
        return {"half": True}

    def track(self, frame: np.ndarray) -> tuple[list[dict], list[tuple[Box, float]]]:
        h, w = frame.shape[:2]
        low_conf = min(self.conf_thresh, 0.1)
        # YOLO letterboxing upscales small frames to imgsz (webcam 640x480 -> 960): cap at the frame's own size.
        imgsz = min(self.imgsz, -(-max(h, w) // 32) * 32)
        results = self.model.predict(
            frame,
            conf=low_conf,
            imgsz=imgsz,
            classes=self.target_classes,
            device=self.device,
            verbose=False,
            **self._precision_kwargs(),
        )
        persons: list[dict] = []
        faces: list[tuple[Box, float]] = []
        if not results:
            return persons, faces

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return persons, faces

        clss = boxes.cls.cpu()
        person_mask = clss == self.person_cls
        if bool(person_mask.any()):
            person_boxes = boxes[person_mask].cpu().numpy()
            tracked = self.byte_tracker.update(person_boxes, img=frame)
            for row in tracked:
                x1, y1, x2, y2, tid, score = row[0], row[1], row[2], row[3], row[4], row[5]
                clipped = clamp_box((x1, y1, x2, y2), width=w, height=h)
                if clipped is not None:
                    persons.append(
                        {"track_id": int(tid), "body_box": clipped, "body_conf": float(score)}
                    )

        if self.face_cls is not None:
            face_mask = clss == self.face_cls
            if bool(face_mask.any()):
                face_boxes = boxes[face_mask]
                for raw_box, conf in zip(face_boxes.xyxy.cpu().tolist(), face_boxes.conf.cpu().tolist()):
                    if float(conf) < self.conf_thresh:
                        continue
                    clipped = clamp_box(tuple(raw_box), width=w, height=h)
                    if clipped is not None:
                        faces.append((clipped, float(conf)))

        return persons, faces

    def reset(self) -> None:
        """Clear active, lost, and removed tracks in the underlying tracker."""
        self.byte_tracker.reset()


class PersonFaceTracker:
    """High-level tracker returning face-paired TrackedPerson items per frame."""

    def __init__(
        self,
        weights: str = "models/yolov8x_person_face.pt",
        fallback_weights: str = "yolov8n.pt",
        device: str = "auto",
        conf_thresh: float = 0.25,
        tracker_cfg: str = "bytetrack.yaml",
        track_buffer: int = 60,
        ioa_threshold: float = 0.6,
        rescue_unmatched_faces: bool = True,
        backend: TrackerBackend | None = None,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        match_thresh: float = 0.8,
        imgsz: int = 960,
    ) -> None:
        self._lock = threading.Lock()
        self.ioa_threshold = ioa_threshold
        self._rescue_tracker = _FaceRescueTracker(ttl_frames=track_buffer) if rescue_unmatched_faces else None
        self.backend = backend or UltralyticsTrackerBackend(
            weights=weights,
            fallback_weights=fallback_weights,
            device=device,
            conf_thresh=conf_thresh,
            tracker_cfg=tracker_cfg,
            track_buffer=track_buffer,
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            match_thresh=match_thresh,
            imgsz=imgsz,
        )

    def reset(self) -> None:
        """Reset person and face-rescue tracker states on source switch, seek, or loop."""
        with self._lock:
            if self._rescue_tracker is not None:
                self._rescue_tracker.reset()
            if hasattr(self.backend, "reset"):
                self.backend.reset()

    def update(self, frame: np.ndarray) -> list[TrackedPerson]:
        with self._lock:
            h, w = frame.shape[:2]
            persons, faces = self.backend.track(frame)
            clamped_persons: list[dict] = []
            for p in persons:
                clipped = clamp_box(p["body_box"], width=w, height=h)
                if clipped is not None:
                    clamped_persons.append({**p, "body_box": clipped})
            clamped_faces: list[tuple[Box, float]] = []
            for f_box, f_conf in faces:
                clipped = clamp_box(f_box, width=w, height=h)
                if clipped is not None:
                    clamped_faces.append((clipped, f_conf))
            return pair_faces_to_persons(
                clamped_persons,
                clamped_faces,
                ioa_threshold=self.ioa_threshold,
                frame_shape=(h, w),
                rescue_tracker=self._rescue_tracker,
            )
