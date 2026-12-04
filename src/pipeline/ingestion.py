"""RAM-only video/webcam ingestion, seeking metadata, and optional synthetic demo darkener."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FrameSourceError(RuntimeError):
    """Raised when a webcam or video file cannot be opened or read."""


def apply_demo_darkener(frame: np.ndarray, factor: float) -> np.ndarray:
    """Scale image brightness in RAM to simulate low-light scenes during daytime demos."""
    if factor >= 0.999:
        return frame
    clamped = max(0.05, min(1.0, float(factor)))
    return np.clip(frame.astype(np.float32) * clamped, 0, 255).astype(np.uint8)


class FrameSource:
    """Reads frames from a webcam index or video file purely into volatile RAM."""

    def __init__(
        self,
        source: int | str = 0,
        demo_darken_factor: float = 1.0,
        loop_video: bool = False,
        max_consecutive_failures: int = 5,
    ) -> None:
        self.source = source
        self.demo_darken_factor = demo_darken_factor
        self.loop_video = loop_video
        self.max_consecutive_failures = max_consecutive_failures
        self._frames_read = 0
        self._consecutive_failures = 0
        self.is_file = isinstance(source, str) and not str(source).startswith(
            ("rtsp://", "http://", "https://")
        )

        if self.is_file and not Path(str(source)).is_file():
            raise FrameSourceError(f"Video file does not exist: {source}")

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise FrameSourceError(f"Unable to open video source: {source}")

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if raw_fps > 0.5 and raw_fps <= 240.0 else 25.0
        self.total_frames = (
            max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)) if self.is_file else 0
        )
        self._current_frame_pos = 0
        self.just_looped = False

    @property
    def duration_sec(self) -> float:
        if not self.is_file or self.total_frames <= 0:
            return 0.0
        return round(self.total_frames / self.fps, 2)

    @property
    def position_sec(self) -> float:
        if not self.is_file or self.total_frames <= 0:
            return 0.0
        return round(min(self.duration_sec, self._current_frame_pos / self.fps), 2)

    def seek_sec(self, target_sec: float) -> float:
        """Seek a video file to target_sec and return the clamped position in seconds."""
        if not self.is_file or self.total_frames <= 0:
            return 0.0
        max_sec = max(0.0, (self.total_frames - 1) / self.fps)
        clamped = max(0.0, min(max_sec, float(target_sec)))
        target_frame = max(0, min(self.total_frames - 1, int(round(clamped * self.fps))))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self._current_frame_pos = target_frame
        self.just_looped = False
        return self.position_sec

    def read(self) -> np.ndarray | None:
        """Read next frame into RAM, applying synthetic darkener if configured."""
        self.just_looped = False
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.is_file and self._frames_read == 0:
                raise FrameSourceError(f"Corrupt or empty video file: {self.source}")
            if self.is_file and self.loop_video:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._current_frame_pos = 0
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise FrameSourceError(f"Unable to loop video source: {self.source}")
                self.just_looped = True
            elif not self.is_file:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    raise FrameSourceError(f"Stream disconnected: {self.source}")
                return None
            else:
                return None

        self._consecutive_failures = 0
        self._frames_read += 1
        pos_prop = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        self._current_frame_pos = pos_prop if pos_prop > 0 else (self._current_frame_pos + 1)
        if self.demo_darken_factor < 0.999:
            frame = apply_demo_darkener(frame, self.demo_darken_factor)
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
