import numpy as np
from src.pipeline.detector_tracker import clamp_box, pair_faces_to_persons, PersonFaceTracker


def test_clamp_box_clips_and_drops_empty():
    assert clamp_box((-10, -5, 50, 80), width=100, height=100) == (0, 0, 50, 80)
    assert clamp_box((110, 10, 150, 50), width=100, height=100) is None
    assert clamp_box((20, 20, 20, 50), width=100, height=100) is None


def test_pair_faces_to_persons_matches_containment_and_handles_missing_face():
    persons = [
        {"track_id": 1, "body_box": (10, 10, 110, 310), "body_conf": 0.9},
        {"track_id": 2, "body_box": (200, 10, 300, 310), "body_conf": 0.85},
    ]
    faces = [((40, 20, 80, 70), 0.95)]
    paired = pair_faces_to_persons(persons, faces, ioa_threshold=0.6)
    by_id = {p.track_id: p for p in paired}
    assert by_id[1].face_box == (40, 20, 80, 70)
    assert by_id[2].face_box is None


def test_tracker_wrapper_uses_injected_backend():
    class FakeBackend:
        def track(self, frame):
            return (
                [{"track_id": 7, "body_box": (5, 5, 60, 180), "body_conf": 0.8}],
                [((20, 10, 45, 40), 0.9)],
            )

    tracker = PersonFaceTracker(weights="unused", device="cpu", conf_thresh=0.2, backend=FakeBackend())
    res = tracker.update(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(res) == 1
    assert res[0].track_id == 7
    assert res[0].face_box == (20, 10, 45, 40)
