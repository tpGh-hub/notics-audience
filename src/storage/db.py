"""SQLite storage persisting strictly anonymized aggregate rollups (zero PII/images)."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class RollupRecord:
    timestamp_iso: str
    active_count: int
    unique_visitors_delta: int
    avg_dwell_sec: float
    attention_rate: float
    age_bucket_counts: dict[str, int]
    gender_counts: dict[str, int]
    current_ad_id: str
    low_light_ratio: float


class AnalyticsDB:
    """Thread-safe SQLite store for anonymized DOOH audience rollups."""

    def __init__(self, db_path: Path | str = "data/analytics.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rollups (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_iso TEXT NOT NULL,
                        active_count INTEGER NOT NULL,
                        unique_visitors_delta INTEGER NOT NULL,
                        avg_dwell_sec REAL NOT NULL,
                        attention_rate REAL NOT NULL,
                        age_bucket_counts_json TEXT NOT NULL,
                        gender_counts_json TEXT NOT NULL,
                        current_ad_id TEXT NOT NULL,
                        low_light_ratio REAL NOT NULL
                    )
                    """
                )

    def insert_rollup(self, record: RollupRecord) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO rollups (
                        timestamp_iso, active_count, unique_visitors_delta,
                        avg_dwell_sec, attention_rate, age_bucket_counts_json,
                        gender_counts_json, current_ad_id, low_light_ratio
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.timestamp_iso,
                        int(record.active_count),
                        int(record.unique_visitors_delta),
                        float(record.avg_dwell_sec),
                        float(record.attention_rate),
                        json.dumps(record.age_bucket_counts),
                        json.dumps(record.gender_counts),
                        record.current_ad_id,
                        float(record.low_light_ratio),
                    ),
                )

    def get_recent_rollups(self, limit: int = 60) -> list[RollupRecord]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT timestamp_iso, active_count, unique_visitors_delta,
                       avg_dwell_sec, attention_rate, age_bucket_counts_json,
                       gender_counts_json, current_ad_id, low_light_ratio
                FROM rollups
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        return [
            RollupRecord(
                timestamp_iso=r[0],
                active_count=r[1],
                unique_visitors_delta=r[2],
                avg_dwell_sec=r[3],
                attention_rate=r[4],
                age_bucket_counts=json.loads(r[5]),
                gender_counts=json.loads(r[6]),
                current_ad_id=r[7],
                low_light_ratio=r[8],
            )
            for r in rows
        ]

    def get_totals(self) -> dict:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(unique_visitors_delta), 0),
                       COALESCE(AVG(CASE WHEN active_count > 0 THEN avg_dwell_sec END), 0.0),
                       COALESCE(AVG(CASE WHEN active_count > 0 THEN attention_rate END), 0.0),
                       COUNT(*)
                FROM rollups
                """
            ).fetchone()
        return {
            "total_visitors_logged": int(row[0]),
            "avg_dwell_sec": round(float(row[1]), 2),
            "avg_attention_rate": round(float(row[2]), 3),
            "rollup_count": int(row[3]),
        }
