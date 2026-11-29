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
