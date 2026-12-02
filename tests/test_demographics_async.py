"""Demographics inference on a background worker: the pipeline loop must never wait for MiVOLO."""

import threading
import time

import numpy as np

from src.config import AppConfig
from src.pipeline.demographics import DemographicEstimator
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.runner import AnalyticsPipeline


class _Gated:
    """Backend that blocks inside predict_batch until released (no sleeps in the tests)."""

    def __init__(self, fail_first=False):
        self.release = threading.Event()
        self.started = threading.Event()
        self.sizes = []
        self.fail_first = fail_first

    def predict_batch(self, faces, bodies):
        self.sizes.append(len(bodies))
        self.started.set()
        assert self.release.wait(5.0)
        if self.fail_first and len(self.sizes) == 1:
            raise RuntimeError("model blew up")
        return [(30.0, "male")] * len(bodies)


FRAME = np.full((240, 320, 3), 120, np.uint8)


def _tracks(n=3):
    return [TrackedPerson(i, (10 + 40 * i, 10, 40 + 40 * i, 190), 0.9, None, None) for i in range(1, n + 1)]


def _est(backend, **kw):
    kw.setdefault("max_infer_per_frame", 64)
    return DemographicEstimator(async_inference=True, backend=backend, **kw)


def test_process_returns_while_the_model_is_still_busy_then_estimates_appear():
    backend = _Gated()
    est = _est(backend)
    try:
        t0 = time.perf_counter()
        assert est.process(FRAME, _tracks(), 0) == {}  # nothing known yet, and we did not wait for the model
        assert time.perf_counter() - t0 < 1.0
        assert backend.started.wait(2.0)
        assert est.process(FRAME, _tracks(), 1) == {}  # still busy: no second job is submitted
        assert backend.sizes == [3]
        backend.release.set()
        assert est.wait_idle(5.0)
        assert set(est.process(FRAME, _tracks(), 2)) == {1, 2, 3}
    finally:
        backend.release.set()
        est.close()


def test_reset_during_inference_drops_the_stale_results_even_when_ids_are_reused():
    backend = _Gated()
    est = _est(backend)
    try:
        est.process(FRAME, _tracks(1), 0)
        assert backend.started.wait(2.0)
        est.reset()  # e.g. source switched; the tracker will hand out id 1 again
        backend.release.set()
        assert est.wait_idle(5.0)
        assert 1 not in est._states  # the old video's age must not land on the new track 1
    finally:
        backend.release.set()
        est.close()


def test_purge_during_inference_does_not_resurrect_the_track():
    backend = _Gated()
    est = _est(backend)
    try:
        est.process(FRAME, _tracks(2), 0)
        assert backend.started.wait(2.0)
        est.purge_ids([1])
        backend.release.set()
        assert est.wait_idle(5.0)
        assert 1 not in est._states and 2 in est._states
    finally:
        backend.release.set()
        est.close()


def test_a_failing_model_call_does_not_kill_the_worker():
    backend = _Gated(fail_first=True)
    backend.release.set()
    est = _est(backend, failure_backoff_sec=0.0)  # this test is about the worker surviving, not about the backoff
    try:
        est.process(FRAME, _tracks(1), 0)
        assert est.wait_idle(5.0)  # the first job raised; the worker survived and released its slot
        est.process(FRAME, _tracks(1), 1)
        assert est.wait_idle(5.0)
        assert set(est.process(FRAME, _tracks(1), 2)) == {1}
    finally:
        est.close()


def test_close_stops_the_worker_thread():
    backend = _Gated()
    backend.release.set()
    est = _est(backend)
    est.process(FRAME, _tracks(1), 0)
    est.wait_idle(5.0)
    worker = est._worker
    est.close()
    assert worker is not None and not worker.is_alive()


def test_estimator_is_synchronous_unless_asked_and_config_turns_async_on(tmp_path):
    assert DemographicEstimator(backend=object()).async_inference is False  # direct users/tests keep old behaviour
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "a.db")
    assert cfg.demographics.async_inference is True
    pipe = AnalyticsPipeline(cfg)
    est = pipe._get_demographics()  # the model itself loads lazily, on the worker
    assert est.async_inference is True
    est.close()
    pipe.stop()


def test_pipeline_reset_calls_the_estimators_reset(tmp_path):
    class Demo:
        resets = 0

        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

        def reset(self):
            Demo.resets += 1

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "r.db")
    pipe = AnalyticsPipeline(cfg, tracker=object(), demographics=Demo(), source_factory=lambda s, d: None)
    with pipe._lock:
        pipe._reset_tracking_state_locked()
    assert Demo.resets == 1


class _BadCrop:
    """Raises whenever a batch contains a dark crop (track 1's body area is dark), otherwise answers normally."""

    def __init__(self):
        self.calls = 0

    def predict_batch(self, faces, bodies):
        self.calls += 1
        if any(float(b.mean()) < 80 for b in bodies):
            raise RuntimeError("bad crop")
        return [(30.0, "male")] * len(bodies)


def _drive(est, frame, tracks, n):
    for idx in range(n):
        try:
            est.process(frame, tracks, idx)
        except RuntimeError:
            pass  # synchronous mode lets the model error through to the runner
        est.wait_idle(5.0)


def test_a_crop_that_always_fails_does_not_starve_the_other_tracks():
    frame = np.full((240, 320, 3), 120, np.uint8)
    frame[10:190, 50:90] = 40  # track 1's body region is dark -> its crop always raises
    backend = _BadCrop()
    est = DemographicEstimator(async_inference=True, max_infer_per_frame=1, failure_backoff_sec=0.0, backend=backend)
    tracks = _tracks(3)
    try:
        _drive(est, frame, tracks, 40)
        assert {2, 3} <= set(est.process(frame, tracks, 99))  # the healthy tracks still got their estimates
    finally:
        est.close()


class _Flaky:
    def __init__(self):
        self.attempts = 0
        self.ok = False

    def predict_batch(self, faces, bodies):
        self.attempts += 1
        if not self.ok:
            raise RuntimeError("model unavailable")
        return [(30.0, "male")] * len(bodies)


def test_failures_back_off_instead_of_retrying_every_frame_and_are_reported():
    frame = np.full((240, 320, 3), 120, np.uint8)
    backend = _Flaky()
    est = DemographicEstimator(async_inference=True, failure_backoff_sec=30.0, backend=backend)
    try:
        _drive(est, frame, _tracks(2), 20)
        assert backend.attempts == 1  # one try, then quiet for the backoff window
        assert "model unavailable" in est.last_error
    finally:
        est.close()


def test_recovery_clears_the_error():
    frame = np.full((240, 320, 3), 120, np.uint8)
    backend = _Flaky()
    est = DemographicEstimator(async_inference=True, failure_backoff_sec=0.0, backend=backend)
    try:
        _drive(est, frame, _tracks(1), 3)
        assert est.last_error
        backend.ok = True
        _drive(est, frame, _tracks(1), 3)
        assert est.last_error == "" and set(est.process(frame, _tracks(1), 9)) == {1}
    finally:
        est.close()


def test_runner_reports_the_demographics_error_in_telemetry(tmp_path):
    class Demo:
        last_error = "RuntimeError: model unavailable"

        def process(self, frame, tracks, frame_idx):
            return {}

        def purge_ids(self, ids):
            pass

    class Src:
        is_file = False

        def read(self):
            return np.broadcast_to(np.linspace(80, 180, 320, dtype=np.uint8)[None, :, None], (240, 320, 3)).copy()

        def release(self):
            pass

    class Trk:
        def update(self, frame):
            return []

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "t.db")
    pipe = AnalyticsPipeline(cfg, tracker=Trk(), demographics=Demo(), source_factory=lambda s, d: Src())
    t = pipe.step_once()
    pipe.stop()
    assert t.demographics_error == "RuntimeError: model unavailable"
