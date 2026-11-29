"""YOLOv8 person+face detection, ByteTrack tracking, and face-to-body pairing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch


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


def pair_faces_to_persons(
    persons: list[dict],
    faces: list[tuple[Box, float]],
    ioa_threshold: float = 0.6,
) -> list[TrackedPerson]:
    """Match detected faces to tracked persons using unique highest-IoA containment."""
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
    return paired


class UltralyticsTrackerBackend:
    """Ultralytics YOLOv8 + ByteTrack backend supporting person+face or COCO person weights."""

    def __init__(
        self,
        weights: str = "models/yolov8x_person_face.pt",
        fallback_weights: str = "yolov8n.pt",
        device: str = "auto",
        conf_thresh: float = 0.25,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        from ultralytics import YOLO

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.conf_thresh = conf_thresh
        self.tracker_cfg = tracker_cfg

        resolved_weights = self._resolve_weights(weights, fallback_weights)
        self.model = YOLO(resolved_weights)
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.person_cls = next((k for k, v in names.items() if v == "person"), 0)
        self.face_cls = next((k for k, v in names.items() if v == "face"), None)
        self.target_classes = (
            [self.person_cls, self.face_cls] if self.face_cls is not None else [self.person_cls]
        )
        self._fallback_id = 100_000

    @staticmethod
    def _resolve_weights(weights: str, fallback_weights: str) -> str:
        w_path = Path(weights)
        if w_path.exists():
            return str(w_path)
        try:
            from huggingface_hub import hf_hub_download

            w_path.parent.mkdir(parents=True, exist_ok=True)
            downloaded = hf_hub_download(
                repo_id="iitolstykh/mivolo_v2",
                filename="yolov8x_person_face.pt",
                local_dir=str(w_path.parent),
            )
            return downloaded
        except Exception:
            return fallback_weights

    def track(self, frame: np.ndarray) -> tuple[list[dict], list[tuple[Box, float]]]:
        h, w = frame.shape[:2]
        results = self.model.track(
            frame,
            tracker=self.tracker_cfg,
            persist=True,
            conf=self.conf_thresh,
            classes=self.target_classes,
            device=self.device,
            half=(self.device != "cpu"),
            verbose=False,
        )
        persons: list[dict] = []
        faces: list[tuple[Box, float]] = []
        if not results:
            return persons, faces

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return persons, faces

        xyxy = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        clss = boxes.cls.cpu().tolist()
        ids = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(xyxy)

        for raw_box, conf, cls_val, tid in zip(xyxy, confs, clss, ids):
            clipped = clamp_box(tuple(raw_box), width=w, height=h)
            if clipped is None:
                continue
            cls_int = int(cls_val)
            if cls_int == self.person_cls:
                if tid is None:
                    self._fallback_id += 1
                    tid = self._fallback_id
                persons.append({"track_id": int(tid), "body_box": clipped, "body_conf": float(conf)})
            elif self.face_cls is not None and cls_int == self.face_cls:
                faces.append((clipped, float(conf)))

        return persons, faces


class PersonFaceTracker:
    """High-level tracker returning face-paired TrackedPerson items per frame."""

    def __init__(
        self,
        weights: str = "models/yolov8x_person_face.pt",
        fallback_weights: str = "yolov8n.pt",
        device: str = "auto",
        conf_thresh: float = 0.25,
        tracker_cfg: str = "bytetrack.yaml",
        ioa_threshold: float = 0.6,
        backend: TrackerBackend | None = None,
    ) -> None:
        self.ioa_threshold = ioa_threshold
        self.backend = backend or UltralyticsTrackerBackend(
            weights=weights,
            fallback_weights=fallback_weights,
            device=device,
            conf_thresh=conf_thresh,
            tracker_cfg=tracker_cfg,
        )

    def update(self, frame: np.ndarray) -> list[TrackedPerson]:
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
        return pair_faces_to_persons(clamped_persons, clamped_faces, ioa_threshold=self.ioa_threshold)
