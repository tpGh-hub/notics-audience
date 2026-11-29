import numpy as np
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.demographics import age_to_bucket, DemographicEstimator


def test_age_to_bucket_mapping():
    assert age_to_bucket(8.0) == "child"
    assert age_to_bucket(15.0) == "teen"
    assert age_to_bucket(24.0) == "young_adult"
    assert age_to_bucket(40.0) == "adult"
    assert age_to_bucket(60.0) == "senior"


def test_periodic_inference_majority_vote_and_body_only_fallback():
    calls = []

    class FakeMiVOLO:
        def predict_batch(self, face_crops, body_crops):
            calls.append((len(face_crops), face_crops[0] is None))
            idx = len(calls)
            if idx == 1:
                return [(22.0, "female")]
            return [(26.0, "male")]

    est = DemographicEstimator(
        infer_interval_frames=10,
        max_samples_per_id=3,
        min_crop_px=20,
        backend=FakeMiVOLO(),
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    p_body_only = TrackedPerson(1, (10, 10, 90, 180), 0.9, None, None)
    p_with_face = TrackedPerson(1, (10, 10, 90, 180), 0.9, (30, 15, 65, 55), 0.9)

    est.process(frame, [p_body_only], frame_idx=0)
    est.process(frame, [p_body_only], frame_idx=5)
    est.process(frame, [p_with_face], frame_idx=6)
    res = est.process(frame, [p_with_face], frame_idx=20)
    assert len(calls) == 3
    assert calls[0][1] is True
    assert res[1].gender == "male"
    assert res[1].age_bucket == "young_adult"


def test_tiny_and_out_of_bounds_crops_skipped_safely():
    class FailIfCalled:
        def predict_batch(self, face_crops, body_crops):
            raise AssertionError("Should not invoke model on tiny crop")

    est = DemographicEstimator(min_crop_px=32, backend=FailIfCalled())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tiny = TrackedPerson(2, (0, 0, 10, 10), 0.9, None, None)
    res = est.process(frame, [tiny], frame_idx=0)
    assert 2 not in res


def test_mivolo_backend_passes_bgr_crops_and_uses_gender_id2label():
    import torch
    from types import SimpleNamespace
    from src.pipeline.demographics import MiVOLOBackend

    captured = {}

    class FakeProcessor:
        def __call__(self, images):
            captured.setdefault("batches", []).append(images)
            arr = np.stack([cv2.resize(img, (16, 16)) for img in images]).astype(np.float32)
            return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}

    class FakeModel:
        def __call__(self, faces_input, body_input):
            return SimpleNamespace(
                age_output=torch.tensor([29.0]),
                gender_class_idx=torch.tensor([0]),
            )

    import cv2

    backend = MiVOLOBackend.__new__(MiVOLOBackend)
    backend.device = torch.device("cpu")
    backend.dtype = torch.float32
    backend.config = SimpleNamespace(
        id2label={0: "LABEL_0", 1: "LABEL_1"},
        gender_id2label={0: "female", 1: "male"},
    )
    backend.processor = FakeProcessor()
    backend.model = FakeModel()

    # Pure BGR blue=[200, 10, 5] -> must NOT be swapped to RGB [5, 10, 200]
    body_bgr = np.full((40, 40, 3), [200, 10, 5], dtype=np.uint8)
    face_bgr = np.full((30, 30, 3), [200, 10, 5], dtype=np.uint8)
    preds = backend.predict_batch([face_bgr], [body_bgr])

    assert preds == [(29.0, "female")]
    passed_body = captured["batches"][0][0]
    assert tuple(passed_body[0, 0].tolist()) == (200, 10, 5)


def test_quality_weighted_voting_prefers_centered_face_over_edge_truncated_body():
    class VaryingBackend:
        def __init__(self):
            self.step = 0

        def predict_batch(self, face_crops, body_crops):
            self.step += 1
            if self.step == 1:
                return [(55.0, "male")]  # noisy truncated edge body-only
            return [(24.0, "female")]    # clear centered face+body

    est = DemographicEstimator(
        infer_interval_frames=5,
        max_samples_per_id=4,
        min_crop_px=20,
        backend=VaryingBackend(),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Sample 1: truncated at top edge (y1=0), no face
    edge_person = TrackedPerson(1, (100, 0, 180, 100), 0.85, None, None)
    # Sample 2: centered person with face
    centered_person = TrackedPerson(1, (100, 30, 190, 220), 0.95, (125, 40, 165, 85), 0.95)

    est.process(frame, [edge_person], frame_idx=0)
    res = est.process(frame, [centered_person], frame_idx=1)

    assert res[1].gender == "female"
    assert res[1].age == 24.0
    assert res[1].age_bucket == "young_adult"
