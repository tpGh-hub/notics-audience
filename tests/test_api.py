from fastapi.testclient import TestClient
from src.api.app import create_app
from src.config import AppConfig


def test_api_health_stats_ads_and_config_validation(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "test.db")
    app = create_app(cfg=cfg, start_pipeline=False)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/ads").status_code == 200
    assert client.get("/api/stats").status_code == 200

    bad = client.patch("/api/config", json={"dark_threshold": 999})
    assert bad.status_code == 422

    bad_src = client.patch("/api/config", json={"source": "missing_video_xyz.mp4"})
    assert bad_src.status_code == 422

    ok = client.patch("/api/config", json={"privacy_blur": True, "enhancer_mode": "clahe_gamma"})
    assert ok.status_code == 200
    assert ok.json()["enhancer_mode"] == "clahe_gamma"


def test_api_config_rejects_empty_dir_negative_bool_and_unknown_keys(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "test.db")
    app = create_app(cfg=cfg, start_pipeline=False)
    client = TestClient(app)

    for payload in [
        {"source": ""},
        {"source": "src"},
        {"source": -1},
        {"source": True},
        {"unknown_key": 123},
    ]:
        resp = client.patch("/api/config", json=payload)
        assert resp.status_code == 422, f"Expected 422 for {payload}, got {resp.status_code}"


def test_concurrent_step_and_source_switch_plus_eos_reset(tmp_path):
    import cv2
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from src.api.schemas import RuntimeConfigPatch
    from src.pipeline.runner import AnalyticsPipeline

    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    for p in (v1, v2):
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for _ in range(3):
            w.write(np.full((120, 160, 3), 20, dtype=np.uint8))
        w.release()

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.input.source = str(v1)
    cfg.storage.db_path = str(tmp_path / "conc.db")
    pipe = AnalyticsPipeline(cfg, tracker=StubTracker(), demographics=StubDemo())

    def step_worker():
        for _ in range(10):
            pipe.step_once()

    def cfg_worker():
        for idx in range(6):
            pipe.update_config(RuntimeConfigPatch(source=str(v2 if idx % 2 == 0 else v1)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(step_worker)
        f2 = pool.submit(cfg_worker)
        f1.result()
        f2.result()
    pipe.stop()


def test_upload_video_switches_source_and_rejects_bad_extensions(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(3):
        writer.write(np.full((120, 160, 3), 40, dtype=np.uint8))
    writer.release()

    monkeypatch.chdir(tmp_path)
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "up.db")

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    pipe = AnalyticsPipeline(cfg, tracker=StubTracker(), demographics=StubDemo())
    app = create_app(cfg=cfg, pipeline=pipe, start_pipeline=False)
    client = TestClient(app)

    bad = client.post(
        "/api/upload-video",
        files={"file": ("malware.exe", b"not a video", "application/octet-stream")},
    )
    assert bad.status_code == 422

    ok = client.post(
        "/api/upload-video",
        files={"file": ("crowd_night.mp4", video_path.read_bytes(), "video/mp4")},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["filename"] == "crowd_night.mp4"
    assert "uploads" in data["source"]
    pipe.stop()


def test_reupload_never_overwrites_the_file_the_running_source_reads(tmp_path, monkeypatch):
    """Uploading used to rewrite data/uploads/active_demo.<ext> in place while the capture still had it open
    (FFmpeg 'marker does not match f_code' errors), and a same-extension re-upload never even reopened the source."""
    import cv2
    import numpy as np
    from pathlib import Path
    from src.pipeline.runner import AnalyticsPipeline

    def make_video(name, size):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
        for _ in range(3):
            writer.write(np.full((size[1], size[0], 3), 40, dtype=np.uint8))
        writer.release()
        return path.read_bytes()

    first, second = make_video("a.mp4", (160, 120)), make_video("b.mp4", (80, 60))

    monkeypatch.chdir(tmp_path)
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "re.db")

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    pipe = AnalyticsPipeline(cfg, tracker=StubTracker(), demographics=StubDemo())
    client = TestClient(create_app(cfg=cfg, pipeline=pipe, start_pipeline=False))

    one = client.post("/api/upload-video", files={"file": ("a.mp4", first, "video/mp4")}).json()["source"]
    two = client.post("/api/upload-video", files={"file": ("b.mp4", second, "video/mp4")}).json()["source"]
    assert two != one  # a new file, so the open capture of the first one is never rewritten
    assert pipe.cfg.input.source == two
    assert Path(two).read_bytes() == second
    assert not Path(one).exists()  # superseded uploads are cleaned up, only one demo file stays
    assert len(list(Path("data/uploads").iterdir())) == 1

    bad = client.post("/api/upload-video", files={"file": ("junk.mp4", b"not a video at all", "video/mp4")})
    assert bad.status_code == 422
    assert Path(two).read_bytes() == second and pipe.cfg.input.source == two  # a failed upload leaves the playing one alone
    assert len(list(Path("data/uploads").iterdir())) == 1
    pipe.stop()


def test_stop_source_releases_capture_and_sets_paused_status(tmp_path):
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    released = {"count": 0}

    class FakeSource:
        def __init__(self, src, darken):
            self.demo_darken_factor = darken

        def read(self):
            return np.full((120, 160, 3), 100, dtype=np.uint8)

        def release(self):
            released["count"] += 1

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "stop.db")
    pipe = AnalyticsPipeline(
        cfg,
        source_factory=lambda s, d: FakeSource(s, d),
        tracker=StubTracker(),
        demographics=StubDemo(),
    )
    app = create_app(cfg=cfg, pipeline=pipe, start_pipeline=False)
    client = TestClient(app)

    t1 = pipe.step_once()
    assert t1.status == "running"

    resp = client.post("/api/source/stop")
    assert resp.status_code == 200
    assert resp.json()["status"] == "paused"
    assert released["count"] == 1

    t2 = pipe.step_once()
    assert t2.status == "paused"

    # Switching back via /api/config automatically resumes running
    ok = client.patch("/api/config", json={"source": 0})
    assert ok.status_code == 200
    t3 = pipe.step_once()
    assert t3.status == "running"
    pipe.stop()


def test_video_control_play_pause_seek_speed_and_loop(tmp_path):
    import cv2
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    video_path = tmp_path / "player.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(40):
        writer.write(np.full((120, 160, 3), 20 + i * 4, dtype=np.uint8))
    writer.release()

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.input.source = str(video_path)
    cfg.storage.db_path = str(tmp_path / "player.db")
    pipe = AnalyticsPipeline(cfg, tracker=StubTracker(), demographics=StubDemo())
    app = create_app(cfg=cfg, pipeline=pipe, start_pipeline=False)
    client = TestClient(app)

    t0 = pipe.step_once()
    assert t0.is_video_file is True
    assert t0.video_duration_sec >= 3.5

    # Pause video (keeps source open, sets video_paused=True)
    r_pause = client.post("/api/video/control", json={"action": "pause"})
    assert r_pause.status_code == 200
    assert r_pause.json()["video_paused"] is True

    # Seek while paused renders the target frame immediately
    r_seek = client.post("/api/video/control", json={"action": "seek", "position_sec": 2.5})
    assert r_seek.status_code == 200
    assert r_seek.json()["video_position_sec"] >= 2.3
    assert r_seek.json()["video_paused"] is True

    # Speed & loop updates
    r_spd = client.post("/api/video/control", json={"action": "set_speed", "speed": 2.0})
    assert r_spd.status_code == 200
    assert r_spd.json()["playback_speed"] == 2.0

    r_loop = client.post("/api/video/control", json={"action": "set_loop", "loop": False})
    assert r_loop.status_code == 200
    assert r_loop.json()["loop_video"] is False

    # Play resumes
    r_play = client.post("/api/video/control", json={"action": "play"})
    assert r_play.status_code == 200
    assert r_play.json()["video_paused"] is False
    pipe.stop()


def test_api_ads_lists_pipeline_catalog(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "test.db")
    app = create_app(cfg=cfg, start_pipeline=False)
    client = TestClient(app)
    ids = [a["ad_id"] for a in client.get("/api/ads").json()]
    assert ids == [a.ad_id for a in app.state.pipeline.catalog]


def test_region_profile_catalog_and_language_reach_api(tmp_path):
    from pathlib import Path
    from src.config import load_config

    cfg = load_config(Path("configs/default.yaml"), region="vn")
    cfg.storage.db_path = str(tmp_path / "vn.db")
    app = create_app(cfg=cfg, start_pipeline=False)
    client = TestClient(app)
    titles = " ".join(a["title"] for a in client.get("/api/ads").json())
    assert "Chào mừng" in titles
    assert client.get("/api/config").json()["language"] == "vi"
    default_cfg = AppConfig()
    default_cfg.storage.db_path = str(tmp_path / "en.db")
    assert TestClient(create_app(cfg=default_cfg, start_pipeline=False)).get("/api/config").json()["language"] == "en"


def test_i18n_script_is_served_with_vietnamese_labels(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "i18n.db")
    client = TestClient(create_app(cfg=cfg, start_pipeline=False))
    body = client.get("/static/i18n.js")
    assert body.status_code == 200
    assert "Người cao tuổi" in body.text and "Không xác định" in body.text
    assert "/static/i18n.js" in client.get("/").text


def test_pipeline_resets_tracker_on_source_switch_seek_and_loop(tmp_path):
    import cv2
    import numpy as np
    from src.api.schemas import RuntimeConfigPatch, VideoControlRequest
    from src.pipeline.detector_tracker import TrackedPerson
    from src.pipeline.runner import AnalyticsPipeline

    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    for p in (v1, v2):
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for _ in range(8):  # 0.8 s: long enough for the person to count as a visitor
            w.write(np.full((120, 160, 3), 90, dtype=np.uint8))
        w.release()

    class CountingTracker:
        def __init__(self):
            self.resets = 0

        def update(self, frame):
            return [TrackedPerson(1, (20, 10, 80, 110), 0.9, None, None)]

        def reset(self):
            self.resets += 1

    class CountingDemo:
        def __init__(self):
            self.resets = 0

        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

        def reset(self):
            self.resets += 1

    cfg = AppConfig()
    cfg.input.source = str(v1)
    cfg.storage.db_path = str(tmp_path / "reset_loop.db")
    cfg.storage.flush_interval_sec = 60.0
    tracker = CountingTracker()
    demo = CountingDemo()
    pipe = AnalyticsPipeline(cfg, tracker=tracker, demographics=demo)

    # Read all 8 frames of v1, then loop on frame 9
    for _ in range(8):
        t = pipe.step_once()
    assert t.unique_visitors_total == 1
    assert tracker.resets == 0

    t_loop = pipe.step_once()
    assert tracker.resets == 1
    assert demo.resets == 1
    assert t_loop.unique_visitors_total == 0  # counting restarts with the loop
    # Completed loop's visitor count was flushed to DB before resetting
    assert pipe.db.get_totals()["total_visitors_logged"] == 1

    # Seek resets tracker
    pipe.control_video(VideoControlRequest(action="seek", position_sec=0.1))
    assert tracker.resets == 2
    assert demo.resets == 2

    # Source switch resets tracker
    pipe.update_config(RuntimeConfigPatch(source=str(v2)))
    assert tracker.resets == 3
    assert demo.resets == 3

    # End-of-stream followed by play resets tracker
    pipe.control_video(VideoControlRequest(action="set_loop", loop=False))
    while pipe.step_once().status != "end_of_stream":
        pass
    pipe.control_video(VideoControlRequest(action="play"))
    assert tracker.resets == 4
    assert demo.resets == 4
    pipe.stop()


def test_stream_mjpeg_skips_duplicate_frames_and_advances_frame_seq(tmp_path):
    import asyncio
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    class FakeSource:
        def __init__(self, s, d):
            self.demo_darken_factor = d

        def read(self):
            return np.full((120, 160, 3), 100, dtype=np.uint8)

        def release(self):
            pass

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "mjpeg_seq.db")
    pipe = AnalyticsPipeline(
        cfg,
        source_factory=lambda s, d: FakeSource(s, d),
        tracker=StubTracker(),
        demographics=StubDemo(),
    )
    assert pipe.get_snapshot().frame_seq == 0

    pipe.step_once()
    s1 = pipe.get_snapshot()
    assert s1.frame_seq == 1

    pipe.step_once()
    s2 = pipe.get_snapshot()
    assert s2.frame_seq == 2

    # Pause source produces one paused-frame snapshot and stops advancing while paused
    pipe.pause_source()
    s_pause = pipe.get_snapshot()
    assert s_pause.frame_seq == 3
    pipe.step_once()
    assert pipe.get_snapshot().frame_seq == 3

    # Streaming endpoint must not yield duplicates when frame_seq stays unchanged
    app = create_app(cfg=cfg, pipeline=pipe, start_pipeline=False)
    route = next(r for r in app.routes if getattr(r, "path", None) == "/api/stream.mjpeg")

    async def read_two_chunks():
        resp = await route.endpoint()
        gen = resp.body_iterator
        first = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        # Second poll with unchanged frame_seq should wait rather than yielding a duplicate immediately
        timed_out = False
        try:
            await asyncio.wait_for(gen.__anext__(), timeout=0.08)
        except asyncio.TimeoutError:
            timed_out = True
        pipe.step_once()
        await gen.aclose()
        return first, timed_out

    first_chunk, skipped_dup = asyncio.run(read_two_chunks())
    assert b"Content-Type: image/jpeg" in first_chunk
    assert skipped_dup is True
    pipe.stop()


def test_upload_video_rejects_oversized_file_and_keeps_active_source(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from pathlib import Path
    from src.pipeline.runner import AnalyticsPipeline

    v = tmp_path / "ok.mp4"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(3):
        w.write(np.full((120, 160, 3), 40, dtype=np.uint8))
    w.release()
    small_bytes = v.read_bytes()

    monkeypatch.chdir(tmp_path)
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "size_limit.db")

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    pipe = AnalyticsPipeline(cfg, tracker=StubTracker(), demographics=StubDemo())
    client = TestClient(create_app(cfg=cfg, pipeline=pipe, start_pipeline=False, max_upload_bytes=len(small_bytes) + 10))

    ok = client.post("/api/upload-video", files={"file": ("ok.mp4", small_bytes, "video/mp4")})
    assert ok.status_code == 200
    active_path = Path(ok.json()["source"])

    too_big = client.post("/api/upload-video", files={"file": ("big.mp4", b"0" * (len(small_bytes) + 100), "video/mp4")})
    assert too_big.status_code == 413
    assert pipe.cfg.input.source == str(active_path)
    assert len(list(Path("data/uploads").iterdir())) == 1
    pipe.stop()


def test_pipeline_start_warms_up_demographics_in_background(tmp_path):
    import threading
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    warmed = threading.Event()

    class FakeSrc:
        def read(self):
            return np.full((120, 160, 3), 100, dtype=np.uint8)

        def release(self):
            pass

    class StubTracker:
        def update(self, frame):
            return []

    class WarmDemo:
        def warmup(self):
            warmed.set()

        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "warmup.db")
    pipe = AnalyticsPipeline(
        cfg,
        source_factory=lambda s, d: FakeSrc(),
        tracker=StubTracker(),
        demographics=WarmDemo(),
    )
    pipe.start()
    assert warmed.wait(timeout=2.0) is True
    pipe.stop()


def test_telemetry_reports_avg_fps_1pct_low_and_frameline_history(tmp_path, monkeypatch):
    import numpy as np
    import src.pipeline.runner as runner_mod
    from src.pipeline.runner import AnalyticsPipeline

    class FakeSrc:
        def read(self):
            return np.full((120, 160, 3), 100, dtype=np.uint8)

        def release(self):
            pass

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    # Deterministic perf_counter sequence: 9 fast frames (20 ms = 50 FPS) + 1 slow spike (200 ms = 5 FPS)
    # _process_frame calls perf_counter() once at end (t_start comes from step_once)
    durations = [0.02] * 9 + [0.20]
    clock = {"t": 100.0}

    class FakePerf:
        def __init__(self):
            self.step = 0
            self.in_frame = False

        def __call__(self):
            if not self.in_frame:
                self.in_frame = True
                return clock["t"]
            self.in_frame = False
            dt = durations[self.step]
            self.step += 1
            clock["t"] += dt
            return clock["t"]

    monkeypatch.setattr(runner_mod.time, "perf_counter", FakePerf())

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "fps_stats.db")
    pipe = AnalyticsPipeline(
        cfg,
        source_factory=lambda s, d: FakeSrc(),
        tracker=StubTracker(),
        demographics=StubDemo(),
    )

    for _ in range(10):
        t = pipe.step_once()

    assert len(t.frame_times_ms) == 10
    assert t.frame_time_ms == 200.0
    assert t.fps == 5.0
    # Harmonic mean over 10 frames: 10 / (9 * 0.02 + 0.20) = 10 / 0.38 = 26.3 FPS
    assert t.avg_fps == 26.3
    # Slowest 1% of 10 frames = ceil(0.1) = 1 frame (200 ms) -> 5.0 FPS
    assert t.low_1_pct_fps == 5.0

    paused = pipe.pause_source()
    assert paused.avg_fps == 0.0
    assert paused.low_1_pct_fps == 0.0
    assert paused.frame_times_ms == []
    pipe.stop()


def test_dashboard_includes_frameline_chart_and_fps_stats(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "ui_fps.db")
    client = TestClient(create_app(cfg=cfg, start_pipeline=False))

    html = client.get("/").text
    assert 'id="frameline-canvas"' in html
    assert 'id="perf-avg-fps"' in html
    assert 'id="perf-low-fps"' in html

    i18n = client.get("/static/i18n.js").text
    assert "1% Low" in i18n
    assert "perf.title" in i18n
    assert "/static/app.js?v=" in html
    assert "/static/styles.css?v=" in html
    assert "/static/i18n.js?v=" in html
    assert 'id="stream-hud"' in html


def test_ws_telemetry_pushes_immediately_on_new_frame(tmp_path):
    import numpy as np
    from src.pipeline.runner import AnalyticsPipeline

    class FakeSrc:
        def read(self):
            return np.full((120, 160, 3), 100, dtype=np.uint8)

        def release(self):
            pass

    class StubTracker:
        def update(self, frame):
            return []

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "ws_rt.db")
    pipe = AnalyticsPipeline(
        cfg,
        source_factory=lambda s, d: FakeSrc(),
        tracker=StubTracker(),
        demographics=StubDemo(),
    )
    client = TestClient(create_app(cfg=cfg, pipeline=pipe, start_pipeline=False))

    with client.websocket_connect("/ws/telemetry") as ws:
        initial = ws.receive_json()
        assert initial["status"] == "idle"
        pipe.step_once()
        updated = ws.receive_json()
        assert updated["status"] == "running"
        assert len(updated["frame_times_ms"]) == 1
        assert updated["avg_fps"] > 0
    pipe.stop()
