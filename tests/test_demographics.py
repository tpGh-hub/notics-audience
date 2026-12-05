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


def test_top_k_quality_replacement_upgrades_blurry_early_samples():
    class UpgradeBackend:
        def __init__(self):
            self.calls = 0

        def predict_batch(self, face_crops, body_crops):
            self.calls += 1
            if face_crops[0] is None:
                return [(45.0, "male")]
            return [(24.0, "female")]

    backend = UpgradeBackend()
    est = DemographicEstimator(
        infer_interval_frames=5,
        max_samples_per_id=2,
        min_crop_px=20,
        backend=backend,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Paint sharp textured face/body patch in center so centered crop has much higher quality weight
    rng = np.random.default_rng(7)
    frame[30:220, 100:200] = rng.integers(0, 255, size=(190, 100, 3), dtype=np.uint8)

    # First 2 samples: edge-truncated body-only (flat dark region on left edge)
    early = TrackedPerson(1, (0, 0, 60, 120), 0.85, None, None)
    est.process(frame, [early], frame_idx=0)
    r_early = est.process(frame, [early], frame_idx=5)
    assert r_early[1].gender == "male"
    assert r_early[1].age_bucket == "adult"

    # Later frames: person moves to center with sharp face -> replaces BOTH weak early samples
    clear = TrackedPerson(1, (100, 30, 200, 220), 0.95, (125, 40, 175, 90), 0.95)
    est.process(frame, [clear], frame_idx=10)
    r_upgraded = est.process(frame, [clear], frame_idx=15)
    assert r_upgraded[1].gender == "female"
    assert r_upgraded[1].age_bucket == "young_adult"
    assert r_upgraded[1].used_face is True

    # Subsequent frame at same quality should NOT trigger extra model calls
    calls_before = backend.calls
    est.process(frame, [clear], frame_idx=30)
    assert backend.calls == calls_before


def test_bucket_boundary_hysteresis_prevents_flip_flop_around_31():
    class BoundaryBackend:
        def __init__(self):
            self.step = 0

        def predict_batch(self, face_crops, body_crops):
            self.step += 1
            if self.step == 1:
                return [(29.5, "female")]
            return [(32.2, "female")]  # pulls weighted median slightly past 31.0 (to ~31.3)

    est = DemographicEstimator(
        infer_interval_frames=5,
        max_samples_per_id=2,
        min_crop_px=20,
        backend=BoundaryBackend(),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    person = TrackedPerson(1, (100, 30, 200, 220), 0.95, (125, 40, 175, 90), 0.95)
    r1 = est.process(frame, [person], frame_idx=0)
    assert r1[1].age_bucket == "young_adult"

    r2 = est.process(frame, [person], frame_idx=5)
    assert r2[1].age_bucket == "young_adult"


def test_age_bounds_vn_buckets():
    vn = (16.0, 18.0, 31.0, 60.0)
    assert age_to_bucket(15.9, vn) == "child"
    assert age_to_bucket(17.0, vn) == "teen"
    assert age_to_bucket(59.9, vn) == "adult"
    assert age_to_bucket(60.0, vn) == "senior"


def test_mivolo_backend_returns_unknown_gender_without_gender_output():
    import cv2
    import torch
    from types import SimpleNamespace
    from src.pipeline.demographics import MiVOLOBackend

    class FakeProcessor:
        def __call__(self, images):
            arr = np.stack([cv2.resize(img, (16, 16)) for img in images]).astype(np.float32)
            return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}

    class NoGenderModel:
        def __call__(self, faces_input, body_input):
            return SimpleNamespace(age_output=torch.tensor([30.0]))

    backend = MiVOLOBackend.__new__(MiVOLOBackend)
    backend.device = torch.device("cpu")
    backend.dtype = torch.float32
    backend.config = SimpleNamespace(id2label={0: "male", 1: "female"})
    backend.processor = FakeProcessor()
    backend.model = NoGenderModel()
    body = np.full((40, 40, 3), 100, dtype=np.uint8)
    assert backend.predict_batch([None], [body]) == [(30.0, "unknown")]

    class WeirdLabelModel:
        def __call__(self, faces_input, body_input):
            return SimpleNamespace(age_output=torch.tensor([30.0]), gender_class_idx=torch.tensor([0]))

    backend.model = WeirdLabelModel()
    backend.config = SimpleNamespace(id2label={0: "LABEL_0"}, gender_id2label={0: "LABEL_0"})
    assert backend.predict_batch([None], [body]) == [(30.0, "unknown")]


def _estimator_with(preds, **kw):
    it = iter(preds)

    class Seq:
        def predict_batch(self, face_crops, body_crops):
            return [next(it)]

    est = DemographicEstimator(infer_interval_frames=1, max_samples_per_id=10, min_crop_px=20, backend=Seq(), **kw)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    person = TrackedPerson(1, (10, 10, 90, 180), 0.9, None, None)
    res = {}
    for i in range(len(preds)):
        res = est.process(frame, [person], frame_idx=i * 2)
    return res[1]


def test_high_age_dispersion_yields_unknown_bucket():
    spread = _estimator_with([(20.0, "male"), (60.0, "male")])
    assert spread.age_bucket == "unknown"
    tight = _estimator_with([(28.0, "male"), (30.0, "male"), (29.0, "male")])
    assert tight.age_bucket == "young_adult"


def test_split_gender_vote_yields_unknown():
    split = _estimator_with([(30.0, "male")] * 3 + [(30.0, "female")] * 2)
    assert split.gender == "unknown"
    clear = _estimator_with([(30.0, "male")] * 4 + [(30.0, "female")])
    assert clear.gender == "male"


def test_min_samples_gate_makes_estimate_unknown():
    est = _estimator_with([(30.0, "male")], min_samples_for_estimate=2)
    assert est.age_bucket == "unknown" and est.gender == "unknown"


def test_skips_low_confidence_body_only_tracks_when_min_body_conf_set():
    seen_ids = []

    class RecordingBackend:
        def predict_batch_conf(self, faces, bodies):
            seen_ids.append(len(bodies))
            return [(28.0, "female", 0.95)] * len(bodies)

    est = DemographicEstimator(
        infer_interval_frames=5,
        min_crop_px=20,
        min_body_conf=0.25,
        backend=RecordingBackend(),
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    weak_body = TrackedPerson(1, (10, 10, 80, 160), 0.12, None, None)
    weak_body_with_face = TrackedPerson(2, (90, 10, 160, 160), 0.12, (110, 20, 140, 50), 0.8)
    strong_body = TrackedPerson(3, (10, 10, 80, 160), 0.85, None, None)

    res = est.process(frame, [weak_body, weak_body_with_face, strong_body], frame_idx=0)
    assert 1 not in res
    assert 2 in res and 3 in res
    assert seen_ids == [2]


def test_fast_tensor_prep_matches_mivolo_processor_and_zeros_missing():
    import torch
    from mivolo.data.misc import prepare_classification_images
    from src.pipeline.demographics import MiVOLOBackend

    rng = np.random.default_rng(7)
    tall_body = rng.integers(0, 255, (180, 75, 3), dtype=np.uint8)
    wide_face = rng.integers(0, 255, (40, 70, 3), dtype=np.uint8)
    crops = [wide_face, None, tall_body]

    ref = prepare_classification_images(
        crops,
        target_size=384,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    ref[1].zero_()

    backend = MiVOLOBackend.__new__(MiVOLOBackend)
    backend.device = torch.device("cpu")
    backend.dtype = torch.float32
    backend._input_size = 384
    backend._mean_t = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    backend._std_t = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    fast = backend._prepare_batch_fast(crops)
    assert fast.shape == ref.shape == (3, 3, 384, 384)
    assert torch.allclose(fast, ref, atol=1e-5)
    assert float(fast[1].abs().max()) == 0.0
