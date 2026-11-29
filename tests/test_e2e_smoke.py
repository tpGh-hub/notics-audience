import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import AppConfig
from src.pipeline.demographics import DemographicEstimate
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.runner import AnalyticsPipeline
from src.storage.db import AnalyticsDB


def test_e2e_dark_video_pipeline_writes_zero_images_and_flushes_rollup(tmp_path):
    video_path = tmp_path / "dark_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.full((240, 320, 3), 18, dtype=np.uint8))
    writer.release()

    cfg = AppConfig()
    cfg.input.source = str(video_path)
    cfg.storage.db_path = str(tmp_path / "e2e.db")
    cfg.storage.flush_interval_sec = 0.0

    class StubTracker:
        def update(self, frame):
            return [TrackedPerson(1, (80, 20, 180, 220), 0.9, (110, 30, 150, 70), 0.9)]

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            return {1: DemographicEstimate(26.0, "young_adult", "female", 1, True)}

        def purge_ids(self, ids):
            pass

    db = AnalyticsDB(cfg.storage.db_path)
    pipeline = AnalyticsPipeline(cfg, db=db, tracker=StubTracker(), demographics=StubDemo())
    telemetry = pipeline.step_once()
    pipeline.flush_rollup(force=True)
    pipeline.stop()

    assert telemetry.is_low_light is True
    assert telemetry.active_count == 1
    assert telemetry.current_ad.segment == "young_female"
    assert len(db.get_recent_rollups()) == 1
    saved_imgs = list(tmp_path.glob("*.jpg")) + list(tmp_path.glob("*.png"))
    assert saved_imgs == []


def test_ui_serves_dual_view_html(tmp_path):
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "ui.db")
    app = create_app(cfg=cfg, start_pipeline=False)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Smart Billboard" in resp.text
    assert "Operator Dashboard" in resp.text
    assert "/static/app.js" in resp.text
