"""Crowd behaviour of the per-person stages: bounded demographics batches and a cheap but equivalent face blur."""

import cv2
import numpy as np

from src.config import AppConfig, DemographicsConfig
from src.pipeline.demographics import DemographicEstimator
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.privacy import PrivacyGuard


class _Batches:
    def __init__(self):
        self.sizes = []

    def predict_batch(self, faces, bodies):
        self.sizes.append(len(bodies))
        return [(30.0, "male")] * len(bodies)


def _crowd(n):
    return [TrackedPerson(i, (10 + i, 10, 90 + i, 190), 0.9, None, None) for i in range(1, n + 1)]


def test_demographics_config_cap_default_and_bounds():
    import pytest

    # 8 with the async worker: measured on supervisely-crowd, cap 1 left 6/36 people with a gender after 300 frames, cap 8 left 11-12/36
    assert DemographicsConfig().max_infer_per_frame == 8
    with pytest.raises(ValueError):
        DemographicsConfig(max_infer_per_frame=0)
    assert AppConfig().demographics.max_infer_per_frame == 8


def test_demographics_batch_is_capped_and_everyone_gets_served():
    backend = _Batches()
    est = DemographicEstimator(max_infer_per_frame=4, backend=backend)
    frame = np.full((240, 320, 3), 120, np.uint8)
    tracks = _crowd(10)
    out = {}
    for idx in range(3):
        out = est.process(frame, tracks, idx)
    assert backend.sizes == [4, 4, 2]  # no 10-person spike; every track estimated after three frames
    assert set(out) == {t.track_id for t in tracks}


def test_demographics_serves_new_tracks_before_refreshing_known_ones():
    backend = _Batches()
    est = DemographicEstimator(max_infer_per_frame=2, infer_interval_frames=1, backend=backend)
    frame = np.full((240, 320, 3), 120, np.uint8)
    est.process(frame, _crowd(2), 0)  # tracks 1,2 get their first sample
    newcomer = TrackedPerson(99, (200, 10, 280, 190), 0.9, None, None)
    est.process(frame, _crowd(2) + [newcomer], 1)  # 1,2 are due for refresh too, but 99 has no sample yet
    assert 99 in est._states and len(est._states[99].samples) == 1


def test_blur_matches_full_gaussian_and_stays_strong():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    face = (100, 60, 164, 124)  # 64 px face
    out = PrivacyGuard(privacy_blur=True, blur_kernel=51).apply(
        frame, [TrackedPerson(1, (80, 40, 200, 280), 0.9, face, 0.9)]
    )
    x1, y1, x2, y2 = face
    ref = cv2.GaussianBlur(frame[y1:y2, x1:x2], (51, 51), 0)
    assert np.abs(out[y1:y2, x1:x2].astype(int) - ref.astype(int)).mean() < 2.0
    assert out[y1:y2, x1:x2].std() < frame[y1:y2, x1:x2].std() * 0.2  # the face is actually unrecognisable
    assert np.array_equal(out[:y1], frame[:y1]) and np.array_equal(out[:, :x1], frame[:, :x1])  # nothing else touched


def test_tiny_faces_do_not_starve_everyone_else_of_refreshes():
    """A face too small to crop used to stay 'new face' forever and win the single slot on every frame."""
    backend = _Batches()
    est = DemographicEstimator(max_infer_per_frame=1, infer_interval_frames=15, backend=backend)
    frame = np.full((400, 600, 3), 120, np.uint8)
    good = [TrackedPerson(i, (10 + 60 * i, 10, 60 + 60 * i, 190), 0.9, (20 + 60 * i, 20, 50 + 60 * i, 50), 0.9) for i in range(6)]
    tiny = [TrackedPerson(10 + i, (10 + 60 * i, 200, 60 + 60 * i, 380), 0.9, (20 + 60 * i, 210, 28 + 60 * i, 218), 0.9) for i in range(2)]  # 8 px faces
    tracks = good + tiny
    for idx in range(300):
        est.process(frame, tracks, idx)
    assert all(est._states[t.track_id].last_infer_frame >= 270 for t in tracks)  # everyone is still being refreshed
