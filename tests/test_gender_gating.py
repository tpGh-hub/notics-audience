"""Gender is only reported when the evidence is good: per-sample confidence, a minimum number of confident votes,
and sample weights that no longer reward tiny noisy faces. Age keeps working from every sample."""

from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.config import AppConfig, DemographicsConfig
from src.pipeline.demographics import DemographicEstimator, MiVOLOBackend
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.runner import AnalyticsPipeline


def _run(samples, **kw):
    """Feed (age, gender, confidence) samples one per frame through the real estimator; return the final estimate."""
    it = iter(samples)

    class Seq:
        def predict_batch_conf(self, faces, bodies):
            return [next(it)]

    kw.setdefault("max_samples_per_id", 10)
    est = DemographicEstimator(infer_interval_frames=1, min_crop_px=20, backend=Seq(), **kw)
    frame = np.zeros((200, 200, 3), np.uint8)
    person = TrackedPerson(1, (10, 10, 90, 180), 0.9, None, None)
    res = {}
    for i in range(len(samples)):
        res = est.process(frame, [person], frame_idx=i * 2)
    return res[1]


def test_low_confidence_samples_do_not_vote_for_gender():
    samples = [(30.0, "male", 0.2)] * 3 + [(30.0, "female", 0.9)]
    assert _run(samples, gender_min_confidence=0.6).gender == "female"  # the shaky 'male' votes are ignored
    assert _run(samples, gender_min_confidence=0.0).gender == "male"  # without the gate they would win by count


def test_gender_needs_enough_confident_votes_but_age_does_not():
    one = _run([(30.0, "male", 0.95)], min_gender_samples=2)
    assert one.gender == "unknown" and one.age_bucket == "young_adult"
    two = _run([(30.0, "male", 0.95)] * 2, min_gender_samples=2)
    assert two.gender == "male"


def test_only_low_confidence_gender_gives_unknown_gender_with_a_known_age():
    est = _run([(30.0, "female", 0.1)] * 3, gender_min_confidence=0.6, min_gender_samples=1)
    assert est.gender == "unknown" and est.age_bucket == "young_adult"


def test_tiny_faces_no_longer_outweigh_large_ones():
    est = DemographicEstimator(backend=object())
    rng = np.random.default_rng(0)
    body = rng.integers(0, 255, (160, 60, 3), dtype=np.uint8)
    person = TrackedPerson(1, (100, 100, 160, 260), 0.9, (110, 110, 190, 190), 0.9)
    tiny = est._compute_sample_weight((400, 600), person, rng.integers(0, 255, (16, 16, 3), dtype=np.uint8), body)
    large = est._compute_sample_weight((400, 600), person, rng.integers(0, 255, (80, 80, 3), dtype=np.uint8), body)
    assert tiny < large  # before: both hit the sharpness cap and tied at 4.5


def _backend(gender_probs):
    class FakeProcessor:
        def __call__(self, images):
            arr = np.stack([cv2.resize(img, (16, 16)) for img in images]).astype(np.float32)
            return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}

    class FakeModel:
        def __call__(self, faces_input, body_input):
            return SimpleNamespace(
                age_output=torch.tensor([29.0]),
                gender_class_idx=torch.tensor([1]),
                gender_probs=torch.tensor([gender_probs]),
            )

    b = MiVOLOBackend.__new__(MiVOLOBackend)
    b.device, b.dtype = torch.device("cpu"), torch.float32
    b.config = SimpleNamespace(gender_id2label={0: "male", 1: "female"})
    b.processor, b.model = FakeProcessor(), FakeModel()
    return b


def test_mivolo_backend_reports_confidence_from_the_class_probability():
    body = np.full((40, 40, 3), 100, np.uint8)
    (age, gender, conf), = _backend(0.995).predict_batch_conf([None], [body])
    assert (age, gender) == (29.0, "female") and abs(conf - 0.99) < 1e-3
    (_, _, weak), = _backend(0.55).predict_batch_conf([None], [body])
    assert abs(weak - 0.10) < 1e-3
    assert _backend(0.995).predict_batch([None], [body]) == [(29.0, "female")]  # the old two-value API is unchanged


def test_config_defaults_and_runner_wiring(tmp_path):
    d = DemographicsConfig()
    assert d.gender_min_confidence == 0.6 and d.min_gender_samples == 2
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "g.db")
    cfg.demographics.gender_min_confidence = 0.8
    cfg.demographics.min_gender_samples = 3
    pipe = AnalyticsPipeline(cfg)
    est = pipe._get_demographics()
    assert (est.gender_min_confidence, est.min_gender_samples) == (0.8, 3)
    est.close()
    pipe.stop()


def _run_with_face(samples, face, **kw):
    it = iter(samples)

    class Seq:
        def predict_batch_conf(self, faces, bodies):
            return [next(it)]

    est = DemographicEstimator(infer_interval_frames=1, max_samples_per_id=kw.pop("max_samples_per_id", 10), min_crop_px=20, backend=Seq(), **kw)
    frame = np.zeros((200, 200, 3), np.uint8)
    person = TrackedPerson(1, (10, 10, 90, 180), 0.9, (30, 20, 70, 60) if face else None, 0.9 if face else None)
    res = {}
    for i in range(len(samples)):
        res = est.process(frame, [person], frame_idx=i * 2)
    return res[1]


def test_a_track_that_started_with_weak_samples_still_recovers_its_gender():
    """Samples used to be kept by weight only: five early low-confidence ones blocked later confident ones for good."""
    samples = [(30.0, "male", 0.3)] * 4 + [(30.0, "male", 0.95)] * 12
    est = _run(samples, gender_min_confidence=0.6, min_gender_samples=2, max_samples_per_id=5)
    assert est.gender == "male"


def test_heavy_non_voting_samples_do_not_evict_confident_votes():
    from src.pipeline.demographics import _IdVoteState, _Job

    class Weak:
        def predict_batch_conf(self, faces, bodies):
            return [(30.0, "male", 0.1)]

    est = DemographicEstimator(max_samples_per_id=5, gender_min_confidence=0.6, min_gender_samples=2, backend=Weak())
    st = est._states.setdefault(1, _IdVoteState())
    st.samples = [(30.0, "male", 1.0, 0.95, True)] * 2 + [(30.0, "male", 4.5, 0.1, True)] * 3  # light voters, heavy non-voters
    body = np.zeros((90, 40, 3), np.uint8)
    est._run_job(_Job(epoch=0, frame_idx=5, ids=[1], faces=[None], bodies=[body], has_face=[True], weights=[4.5]))
    person = TrackedPerson(1, (10, 10, 50, 100), 0.9, None, None)
    assert est._assemble([person])[1].gender == "male"  # the two confident votes survived the trim


def test_body_only_samples_need_a_stricter_confidence_than_face_samples():
    shaky = [(30.0, "female", 0.75)] * 3  # confident enough for a face, not for a body-only crop
    kw = dict(gender_min_confidence=0.6, gender_body_min_confidence=0.9, min_gender_samples=2)
    assert _run_with_face(shaky, face=False, **kw).gender == "unknown"
    assert _run_with_face(shaky, face=True, **kw).gender == "female"
    sure = [(30.0, "female", 0.97)] * 3
    assert _run_with_face(sure, face=False, **kw).gender == "female"  # a clear body-only view still counts


def test_min_gender_samples_larger_than_the_sample_cap_cannot_disable_gender():
    est = _run([(30.0, "male", 0.95)] * 3, gender_min_confidence=0.6, min_gender_samples=3, max_samples_per_id=1)
    assert est.gender == "male"


def test_body_confidence_config_default_and_wiring(tmp_path):
    assert DemographicsConfig().gender_body_min_confidence == 0.9
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "b.db")
    cfg.demographics.gender_body_min_confidence = 0.8
    pipe = AnalyticsPipeline(cfg)
    est = pipe._get_demographics()
    assert est.gender_body_min_confidence == 0.8
    est.close()
    pipe.stop()


def test_larger_clear_face_reprioritizes_track_after_weak_face_without_spam():
    calls = []

    class SeqBackend:
        def predict_batch_conf(self, faces, bodies):
            calls.append(faces[0].shape[:2])
            if len(calls) == 1:
                return [(25.0, "male", 0.1)]  # blurry small face: non-voting
            return [(25.0, "female", 0.95)]

    est = DemographicEstimator(
        infer_interval_frames=15,
        max_samples_per_id=5,
        min_crop_px=20,
        gender_min_confidence=0.6,
        min_gender_samples=1,
        backend=SeqBackend(),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    small_face = TrackedPerson(1, (20, 20, 120, 220), 0.9, (50, 30, 64, 44), 0.9)  # 14x14
    large_face = TrackedPerson(1, (20, 20, 120, 220), 0.9, (50, 30, 86, 66), 0.9)  # 36x36

    est.process(frame, [small_face], frame_idx=0)
    # Same small face on subsequent frames must NOT spam MiVOLO
    est.process(frame, [small_face], frame_idx=2)
    est.process(frame, [small_face], frame_idx=6)
    assert len(calls) == 1

    # Person turns to show a significantly larger face before infer_interval_frames=15
    res = est.process(frame, [large_face], frame_idx=7)
    assert len(calls) == 2
    assert calls[1] == (36, 36)
    assert res[1].gender == "female"


def test_unsettled_tracks_needing_gender_votes_jump_ahead_of_settled_tracks():
    from src.pipeline.demographics import _IdVoteState

    class RecordingBackend:
        def __init__(self):
            self.batches = []

        def predict_batch_conf(self, faces, bodies):
            self.batches.append(len(bodies))
            return [(28.0, "female", 0.95)] * len(bodies)

    backend = RecordingBackend()
    est = DemographicEstimator(
        infer_interval_frames=10,
        max_samples_per_id=2,
        min_crop_px=20,
        max_infer_per_frame=1,
        gender_min_confidence=0.6,
        min_gender_samples=2,
        backend=backend,
    )
    # Track 1 is already settled (2 confident votes == max_samples_per_id); Track 2 still needs its 2nd gender vote
    st1 = _IdVoteState(
        samples=[(28.0, "female", 3.0, 0.95, True), (28.0, "female", 3.0, 0.95, True)],
        last_infer_frame=0,
        had_face_sample=True,
        had_confident_face=True,
        best_face_px=40,
    )
    st2 = _IdVoteState(
        samples=[(28.0, "female", 3.0, 0.95, True)],
        last_infer_frame=2,  # newer than Track 1, so naive staleness ordering would pick Track 1 first!
        had_face_sample=True,
        had_confident_face=True,
        best_face_px=40,
    )
    est._states[1] = st1
    est._states[2] = st2

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    p1 = TrackedPerson(1, (10, 10, 90, 180), 0.9, (30, 20, 70, 60), 0.9)
    p2 = TrackedPerson(2, (110, 10, 190, 180), 0.9, (130, 20, 170, 60), 0.9)

    res = est.process(frame, [p1, p2], frame_idx=20)
    # Single slot must serve Track 2 first so Track 2 reaches min_gender_samples=2 immediately
    assert res[2].gender == "female"
    assert len(est._states[2].samples) == 2
    assert est._states[1].last_infer_frame == 0
