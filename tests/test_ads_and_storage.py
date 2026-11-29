import sqlite3
from src.ads.catalog import default_ad_catalog
from src.ads.engine import AdDecisionEngine
from src.pipeline.demographics import DemographicEstimate
from src.pipeline.engagement import EngagementSummary, TrackEngagement
from src.storage.db import AnalyticsDB, RollupRecord


def test_ad_engine_weights_attention_and_enforces_cooldown_and_hysteresis():
    engine = AdDecisionEngine(
        default_ad_catalog(),
        window_sec=5.0,
        min_display_sec=12.0,
        switch_margin=1.2,
    )
    tracks = {
        1: TrackEngagement(1, 0.0, 9.5, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True),
        2: TrackEngagement(2, 3.0, 9.5, roi_dwell_sec=0.5, attention=False, attention_sec=0.0, in_roi=True),
    }
    demos = {
        1: DemographicEstimate(24.0, "young_adult", "female", 3, True),
        2: DemographicEstimate(25.0, "young_adult", "male", 1, False),
    }
    summary = EngagementSummary(2, 2, 1.75, 0.5, 0, 0, tracks)
    d1 = engine.decide(summary, demos, now_ts=10.0)
    assert d1.ad.segment == "young_female"

    tracks[1].last_seen_ts = 13.5
    tracks[2].last_seen_ts = 13.5
    demos[1] = DemographicEstimate(25.0, "young_adult", "male", 3, True)
    d2 = engine.decide(summary, demos, now_ts=14.0)
    assert d2.ad.segment == "young_female"
    assert d2.switched is False

    tracks[1].last_seen_ts = 22.5
    tracks[2].last_seen_ts = 22.5
    d3 = engine.decide(summary, demos, now_ts=23.0)
    assert d3.ad.segment == "young_male"
    assert d3.switched is True


def test_analytics_db_stores_only_anonymized_aggregates(tmp_path):
    db_file = tmp_path / "analytics.db"
    db = AnalyticsDB(db_file)
    rec = RollupRecord(
        timestamp_iso="2026-11-29T15:30:00",
        active_count=3,
        unique_visitors_delta=2,
        avg_dwell_sec=4.5,
        attention_rate=0.67,
        age_bucket_counts={"young_adult": 2, "adult": 1},
        gender_counts={"female": 2, "male": 1},
        current_ad_id="ad_young_female",
        low_light_ratio=1.0,
    )
    db.insert_rollup(rec)
    rows = db.get_recent_rollups(limit=10)
    assert len(rows) == 1
    assert rows[0].current_ad_id == "ad_young_female"

    conn = sqlite3.connect(db_file)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(rollups)").fetchall()]
    assert not any(k in cols for k in ("frame", "image", "face_crop", "embedding", "track_id"))
    conn.close()


def test_ad_engine_survives_single_frame_dropout_via_sliding_window():
    engine = AdDecisionEngine(
        default_ad_catalog(),
        window_sec=5.0,
        min_display_sec=12.0,
        switch_margin=1.2,
    )
    tracks = {
        1: TrackEngagement(1, 0.0, 10.0, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True),
    }
    demos = {1: DemographicEstimate(24.0, "young_adult", "female", 3, True)}
    d1 = engine.decide(EngagementSummary(1, 1, 3.0, 1.0, 0, 0, tracks), demos, now_ts=10.0)
    assert d1.ad.segment == "young_female"

    # After 12s cooldown elapsed, simulate a 1-frame detector dropout at t=23.0 (only 1s after t=22.0)
    engine.decide(
        EngagementSummary(
            1, 1, 12.0, 1.0, 0, 0,
            {1: TrackEngagement(1, 0.0, 22.0, roi_dwell_sec=12.0, attention=True, attention_sec=11.0, in_roi=True)},
        ),
        demos,
        now_ts=22.0,
    )
    d_drop = engine.decide(EngagementSummary(0, 1, 0.0, 0.0, 0, 0, {}), {}, now_ts=23.0)
    assert d_drop.ad.segment == "young_female"
    assert d_drop.switched is False


def test_analytics_db_closes_handles_cleanly(tmp_path):
    db_file = tmp_path / "handle_test.db"
    db = AnalyticsDB(db_file)
    db.insert_rollup(
        RollupRecord("2026-11-29T15:30:00", 1, 1, 1.0, 1.0, {"adult": 1}, {"male": 1}, "ad_adult_general", 0.0)
    )
    _ = db.get_totals()
    db_file.unlink()
    assert not db_file.exists()
