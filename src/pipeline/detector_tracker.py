"""YOLOv8 person+face detection, ByteTrack tracking, and face-to-body pairing."""

from __future__ import annotations

import logging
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
    """Ultralytics YOLOv8 detector paired with a person-only ByteTrack instance."""

    def __init__(
        self,
        weights: str = "models/yolov8x_person_face.pt",
        fallback_weights: str = "yolov8n.pt",
        device: str = "auto",
        conf_thresh: float = 0.25,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.conf_thresh = conf_thresh

        resolved_weights = self._resolve_weights(weights, fallback_weights)
        self.model = YOLO(resolved_weights)
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.person_cls = next((k for k, v in names.items() if v == "person"), 0)
        self.face_cls = next((k for k, v in names.items() if v == "face"), None)
        self.target_classes = (
            [self.person_cls, self.face_cls] if self.face_cls is not None else [self.person_cls]
        )
        bt_args = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_cfg)))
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

    def track(self, frame: np.ndarray) -> tuple[list[dict], list[tuple[Box, float]]]:
        h, w = frame.shape[:2]
        # Run predict at <= 0.1 so ByteTrack receives low-confidence candidates for Stage-2 recovery
        low_conf = min(self.conf_thresh, 0.1)
        results = self.model.predict(
            frame,
            conf=low_conf,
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
