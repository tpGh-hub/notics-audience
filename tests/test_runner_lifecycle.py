"""Stop, pause, seek and source switch must not race with the frame loop or distort dwell time and visitor counts."""

import threading
import time

import numpy as np
import pytest

from src.api.schemas import RuntimeConfigPatch, VideoControlRequest
from src.config import AppConfig
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.runner import AnalyticsPipeline


class Source:
    def __init__(self, is_file=False, fps=10.0, on_release=None):
        self.is_file, self.fps, self.on_release = is_file, fps, on_release
        self.released = False
        self.position_sec, self.duration_sec = 0.0, 100.0

    def read(self):
        return np.full((120, 160, 3), 100, dtype=np.uint8)

    def seek_sec(self, target):
        self.position_sec = target

    def release(self):
        self.released = True
        if self.on_release:
            self.on_release()


class Tracker:
    """One person, track id 1; `hook` runs in the middle of the analysis of a frame."""

    hook = None

    def update(self, frame):
        if self.hook:
            self.hook()
        return [TrackedPerson(1, (20, 10, 80, 110), 0.9, None, None)]


class Demo:
    def process(self, frame, tracks, frame_idx):
        return {}

    def purge_ids(self, ids):
        pass


@pytest.fixture
def make_pipe(tmp_path):
    def make(factory, tracker=None):
        cfg = AppConfig()
        cfg.storage.db_path = str(tmp_path / "life.db")
        cfg.storage.flush_interval_sec = 3600.0
        return AnalyticsPipeline(
            cfg, source_factory=lambda s, d: factory(), tracker=tracker or Tracker(), demographics=Demo()
        )

    return make


def test_stop_does_not_let_a_waiting_frame_reopen_the_camera(make_pipe):
    opened = []
    waiting = []

    def step_during_release():  # the loop asks for its next frame while the camera is still being released
        th = threading.Thread(target=pipe.step_once)
        th.start()
        waiting.append(th)
        time.sleep(0.05)

    def factory():
        opened.append(Source(on_release=step_during_release))
        return opened[-1]

    pipe = make_pipe(factory)
    pipe.step_once()
    pipe.pause_source()
    waiting[0].join(5)
    assert len(opened) == 1 and opened[0].released
    assert pipe._source is None
    assert pipe.get_snapshot().telemetry.status == "paused"


def test_read_waiting_for_the_source_lock_does_not_open_after_stop(make_pipe):
    opened = []
    pipe = make_pipe(lambda: opened.append(1) or Source())
    pipe._paused = True  # Stop arrived after step_once() had already checked the flag
    frame, _, _ = pipe._read_next_frame()
    assert frame is None and opened == []


def test_frame_in_flight_during_stop_does_not_overwrite_the_paused_status(make_pipe):
    tracker = Tracker()
    pipe = make_pipe(Source, tracker)
    pipe.step_once()
    tracker.hook = pipe.pause_source
    pipe.step_once()
    snap = pipe.get_snapshot()
    assert snap.telemetry.status == "paused"
    assert snap.jpeg_bytes == pipe._make_paused_jpeg()


def test_video_dwell_follows_video_time_not_processing_speed_or_pauses(make_pipe):
    pipe = make_pipe(lambda: Source(is_file=True, fps=10.0))
    for _ in range(6):
        t = pipe.step_once()
    assert t.avg_dwell_sec == pytest.approx(0.5)
    pipe.control_video(VideoControlRequest(action="pause"))
    time.sleep(0.3)
    pipe.control_video(VideoControlRequest(action="play"))
    assert pipe.step_once().avg_dwell_sec == pytest.approx(0.6)


def test_webcam_dwell_is_wall_time_without_the_stopped_period(make_pipe):
    pipe = make_pipe(Source)
    pipe.step_once()
    time.sleep(0.1)
    dwell = pipe.step_once().avg_dwell_sec
    assert dwell >= 0.09
    pipe.pause_source()
    time.sleep(0.5)
    pipe.update_config(RuntimeConfigPatch(source=0))
    assert pipe.step_once().avg_dwell_sec < dwell + 0.3


def test_time_a_video_spent_paused_does_not_leak_into_the_next_live_source(make_pipe):
    sources = iter([Source(is_file=True, fps=10.0), Source()])
    pipe = make_pipe(lambda: next(sources))
    pipe.step_once()
    pipe.control_video(VideoControlRequest(action="pause"))
    before = pipe._clock
    time.sleep(0.3)
    pipe.update_config(RuntimeConfigPatch(source=1))
    pipe.step_once()
    assert pipe._clock - before < 0.2


def test_stop_during_a_source_switch_is_not_lost(make_pipe):
    stops = []

    def stop_now():  # Stop is clicked while the switch is still releasing the old camera
        th = threading.Thread(target=pipe.pause_source)
        th.start()
        stops.append(th)
        time.sleep(0.05)

    sources = iter([Source(on_release=stop_now), Source()])
    pipe = make_pipe(lambda: next(sources))
    pipe.step_once()
    pipe.update_config(RuntimeConfigPatch(source=1))
    stops[0].join(5)
    assert pipe.step_once().status == "paused"
    assert pipe._source is None


@pytest.mark.parametrize("action", ["switch", "seek"])
def test_visitors_are_saved_before_tracking_is_reset(make_pipe, action):
    pipe = make_pipe(lambda: Source(is_file=True, fps=10.0))
    for _ in range(8):
        pipe.step_once()
    assert pipe.db.get_totals()["total_visitors_logged"] == 0
    if action == "switch":
        pipe.update_config(RuntimeConfigPatch(source=1))
    else:
        pipe.control_video(VideoControlRequest(action="seek", position_sec=5.0))
    assert pipe.db.get_totals()["total_visitors_logged"] == 1


def test_failed_flush_does_not_block_a_source_switch(make_pipe, monkeypatch):
    pipe = make_pipe(lambda: Source(is_file=True, fps=10.0))
    for _ in range(8):
        pipe.step_once()

    def broken(_rec):
        raise OSError("disk full")

    monkeypatch.setattr(pipe.db, "insert_rollup", broken)
    pipe.update_config(RuntimeConfigPatch(source=1))
    assert pipe.cfg.input.source == 1
    assert pipe.engagement._states == {}


@pytest.mark.parametrize("action", ["switch", "seek"])
def test_reset_waits_for_the_frame_being_analysed(make_pipe, action):
    tracker = Tracker()
    pipe = make_pipe(lambda: Source(is_file=True), tracker)
    pipe.step_once()
    entered, go = threading.Event(), threading.Event()

    def block():
        tracker.hook = None
        entered.set()
        go.wait(5)

    tracker.hook = block
    stepper = threading.Thread(target=pipe.step_once)
    stepper.start()
    assert entered.wait(5)
    call = (
        (lambda: pipe.update_config(RuntimeConfigPatch(source=1)))
        if action == "switch"
        else (lambda: pipe.control_video(VideoControlRequest(action="seek", position_sec=5.0)))
    )
    other = threading.Thread(target=call)
    other.start()
    other.join(0.1)
    assert other.is_alive()  # the old frame is still using the tracking state
    go.set()
    stepper.join(5)
    other.join(5)
    # Switch leaves clean state; seek analyses exactly one new frame, so nobody has any dwell time yet.
    assert all(st.roi_dwell_sec == 0.0 for st in pipe.engagement._states.values())
    assert len(pipe.engagement._states) == (0 if action == "switch" else 1)


def test_source_switch_is_not_starved_by_a_loop_running_flat_out(make_pipe):
    tracker = Tracker()
    tracker.hook = lambda: time.sleep(0.06)  # slower than the 25 FPS target: the loop never sleeps between frames
    pipe = make_pipe(Source, tracker)
    pipe.start()
    try:
        time.sleep(0.2)
        t0 = time.monotonic()
        for i in range(5):
            pipe.update_config(RuntimeConfigPatch(source=i + 1))
        assert time.monotonic() - t0 < 2.0
    finally:
        pipe.stop()


def test_server_shutdown_does_not_wait_for_open_mjpeg_streams(monkeypatch):
    import main

    seen = {}
    monkeypatch.setattr("sys.argv", ["main.py"])
    monkeypatch.setattr(main, "create_app", lambda **kw: object())
    monkeypatch.setattr(main.uvicorn, "run", lambda app, **kw: seen.update(kw))
    main.main()
    assert seen["timeout_graceful_shutdown"]
