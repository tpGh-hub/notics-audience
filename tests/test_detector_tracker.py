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


def test_resolve_weights_uses_correct_hf_repo_and_warns_on_fallback(monkeypatch, caplog, tmp_path):
    from src.pipeline import detector_tracker as dt

    calls = []

    def fake_hf_download(repo_id, filename, local_dir):
        calls.append((repo_id, filename))
        raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_download)
    missing_path = str(tmp_path / "yolov8x_person_face.pt")
    with caplog.at_level("WARNING"):
        res = dt.UltralyticsTrackerBackend._resolve_weights(missing_path, "yolov8n.pt")

    assert calls == [("iitolstykh/YOLO-Face-Person-Detector", "yolov8x_person_face.pt")]
    assert res == "yolov8n.pt"
    assert any("falling back" in rec.message.lower() for rec in caplog.records)


def test_ultralytics_backend_tracks_only_persons_and_keeps_raw_faces(monkeypatch):
    import torch
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    class FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    # Frame 1: high conf person (0.9) + face (0.85)
    # Frame 2: low-light person drops to 0.15 (below 0.25, recovered by ByteTrack Stage 2) + new face
    frames_boxes = [
        Boxes(
            torch.tensor([[10, 10, 100, 200, 0.90, 0], [35, 20, 75, 60, 0.85, 1]], dtype=torch.float32),
            orig_shape=(240, 320),
        ),
        Boxes(
            torch.tensor([[12, 10, 102, 200, 0.15, 0], [37, 20, 77, 60, 0.80, 1]], dtype=torch.float32),
            orig_shape=(240, 320),
        ),
    ]

    backend = UltralyticsTrackerBackend.__new__(UltralyticsTrackerBackend)
    backend.device = "cpu"
    backend.conf_thresh = 0.25
    backend.person_cls = 0
    backend.face_cls = 1
    backend.target_classes = [0, 1]
    bt_cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    backend.byte_tracker = BYTETracker(bt_cfg)

    idx = {"i": 0}

    class FakeYOLO:
        def predict(self, frame, **kwargs):
            assert kwargs["conf"] <= 0.1
            out = [FakeResult(frames_boxes[idx["i"]])]
            idx["i"] += 1
            return out

    backend.model = FakeYOLO()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    p1, f1 = backend.track(frame)
    assert len(p1) == 1 and len(f1) == 1
    p2, f2 = backend.track(frame)
    assert len(p2) == 1 and p2[0]["track_id"] == p1[0]["track_id"]
    assert len(f2) == 1


def test_unmatched_face_rescued_with_synthetic_upper_body_and_stable_id():
    class CloseUpBackend:
        def __init__(self):
            self.calls = 0

        def track(self, frame):
            self.calls += 1
            dx = (self.calls - 1) * 5
            return [], [((100 + dx, 30, 160 + dx, 90), 0.92)]

    tracker = PersonFaceTracker(
        weights="unused",
        device="cpu",
        conf_thresh=0.25,
        rescue_unmatched_faces=True,
        backend=CloseUpBackend(),
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    r1 = tracker.update(frame)
    r2 = tracker.update(frame)

    assert len(r1) == 1
    assert r1[0].track_id < 0
    assert r1[0].face_box == (100, 30, 160, 90)
    # Synthetic upper-body box expands around and below face, clamped inside frame
    bx1, by1, bx2, by2 = r1[0].body_box
    assert bx1 < 100 and bx2 > 160 and by2 > 90 and by2 <= 240
    assert len(r2) == 1
    assert r2[0].track_id == r1[0].track_id


def test_detector_config_default_track_buffer():
    from src.config import DetectorConfig

    cfg = DetectorConfig()
    assert cfg.track_buffer == 60


def test_precision_kwargs_uses_quantize_fp16_on_cuda():
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    b = UltralyticsTrackerBackend.__new__(UltralyticsTrackerBackend)
    b.device = "cuda"
    b._supports_quantize = True
    assert b._precision_kwargs() == {"quantize": "fp16"}

    b.device = "cpu"
    assert b._precision_kwargs() == {}


def test_tracker_thresholds_reach_bytetrack_args(monkeypatch):
    import ultralytics
    from types import SimpleNamespace
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    class FakeYOLO:
        def __init__(self, *_a, **_k):
            self.names = {0: "person", 1: "face"}

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(UltralyticsTrackerBackend, "_resolve_weights", staticmethod(lambda w, f: "fake.pt"))
    backend = UltralyticsTrackerBackend(
        device="cpu",
        track_high_thresh=0.15,
        track_low_thresh=0.05,
        new_track_thresh=0.2,
        match_thresh=0.7,
    )
    args = backend.byte_tracker.args
    assert (args.track_high_thresh, args.track_low_thresh, args.new_track_thresh, args.match_thresh) == (
        0.15,
        0.05,
        0.2,
        0.7,
    )


def test_person_face_tracker_reset_clears_rescue_and_backend_state():
    import torch
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    from src.pipeline.detector_tracker import UltralyticsTrackerBackend

    class FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    backend = UltralyticsTrackerBackend.__new__(UltralyticsTrackerBackend)
    backend.device = "cpu"
    backend.conf_thresh = 0.25
    backend.person_cls = 0
    backend.face_cls = 1
    backend.target_classes = [0, 1]
    backend.imgsz = 640
    bt_cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    backend.byte_tracker = BYTETracker(bt_cfg)

    box_person = Boxes(torch.tensor([[10, 10, 100, 200, 0.9, 0]], dtype=torch.float32), orig_shape=(240, 320))
    box_unmatched_face = Boxes(torch.tensor([[200, 30, 250, 80, 0.9, 1]], dtype=torch.float32), orig_shape=(240, 320))

    class SeqYOLO:
        def __init__(self):
            self.step = 0

        def predict(self, frame, **kwargs):
            self.step += 1
            if self.step == 1:
                return [FakeResult(box_person)]
            return [FakeResult(box_unmatched_face)]

    backend.model = SeqYOLO()
    tracker = PersonFaceTracker(weights="unused", device="cpu", rescue_unmatched_faces=True, backend=backend)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    r1 = tracker.update(frame)
    r2 = tracker.update(frame)
    assert [p.track_id for p in r1] == [1]
    assert [p.track_id for p in r2] == [-1]

    tracker.reset()
    assert backend.byte_tracker.tracked_stracks == []
    assert backend.byte_tracker.lost_stracks == []

    backend.model.step = 0
    r3 = tracker.update(frame)
    r4 = tracker.update(frame)
    assert [p.track_id for p in r3] == [1]
    assert [p.track_id for p in r4] == [-1]
