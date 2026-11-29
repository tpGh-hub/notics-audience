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
