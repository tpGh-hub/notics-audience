"""Privacy Guard: blurs faces (or upper-body head regions) on preview frames in RAM."""

from __future__ import annotations

import cv2
import numpy as np

from src.pipeline.detector_tracker import Box, TrackedPerson


class PrivacyGuard:
    """Applies irreversible spatial blur to head/face regions before dashboard preview encoding."""

    def __init__(self, privacy_blur: bool = True, blur_kernel: int = 51) -> None:
        self.privacy_blur = privacy_blur
        k = max(3, int(blur_kernel))
        self.blur_kernel = k if k % 2 == 1 else k + 1

    @staticmethod
    def _fallback_head_box(body_box: Box) -> Box:
        x1, y1, x2, y2 = body_box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        # Partial upper-body / seated boxes (aspect ratio < 1.8) have a larger head share
        head_ratio = 0.60 if (bh / bw) < 1.8 else 0.35
        head_y2 = y1 + max(1, int(round(bh * head_ratio)))
        return (x1, y1, x2, head_y2)

    def apply(self, frame: np.ndarray, tracks: list[TrackedPerson]) -> np.ndarray:
        out = frame.copy()
        if not self.privacy_blur:
            return out

        h, w = out.shape[:2]
        for person in tracks:
            rx1, ry1, rx2, ry2 = (
                person.face_box if person.face_box is not None else self._fallback_head_box(person.body_box)
            )
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2, ry2 = min(w, rx2), min(h, ry2)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            roi = out[ry1:ry2, rx1:rx2]
            out[ry1:ry2, rx1:rx2] = cv2.GaussianBlur(roi, (self.blur_kernel, self.blur_kernel), 0)
        return out
