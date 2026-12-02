import dataclasses
import re
import sqlite3
from pathlib import Path

from src.api.schemas import TelemetryPayload
from src.config import AppConfig
from src.storage.db import AnalyticsDB, RollupRecord

FORBIDDEN = re.compile(r"race|ethnic|skin|embedding|face_crop")


def test_runtime_modules_never_import_eval():
    for pkg in ("pipeline", "api", "ads", "storage"):
        for path in Path("src", pkg).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "src.eval" not in text and "from src import eval" not in text, path


def test_no_sensitive_field_names_in_telemetry_rollups_or_db(tmp_path):
    names = list(TelemetryPayload.model_fields) + [f.name for f in dataclasses.fields(RollupRecord)]
    db_path = tmp_path / "inv.db"
    AnalyticsDB(str(db_path))
    with sqlite3.connect(db_path) as conn:
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            names += [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
    assert [n for n in names if FORBIDDEN.search(n)] == []


def test_tracker_config_does_not_enable_reid():
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    cfg = YAML.load(check_yaml(AppConfig().detector.tracker_cfg))
    assert cfg.get("with_reid", False) is False
