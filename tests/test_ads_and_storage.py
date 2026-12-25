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


def test_unknown_gender_maps_to_adult_general():
    engine = AdDecisionEngine(default_ad_catalog())
    est = DemographicEstimate(22.0, "young_adult", "unknown", 2, True)
    assert engine._map_segment(est, has_child=False) == "adult_general"


def _one_track_summary(ts=10.0):
    tracks = {1: TrackEngagement(1, 0.0, ts, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True)}
    return EngagementSummary(1, 1, 3.0, 1.0, 0, 0, tracks)


def test_engine_force_default_bypasses_cooldown():
    engine = AdDecisionEngine(default_ad_catalog(), min_display_sec=12.0)
    demos = {1: DemographicEstimate(24.0, "young_adult", "female", 3, True)}
    d1 = engine.decide(_one_track_summary(), demos, now_ts=10.0)
    assert d1.ad.segment == "young_female"
    d2 = engine.decide(_one_track_summary(10.5), demos, now_ts=10.5, force_default=True)
    assert d2.ad.segment == "default_ambient" and d2.switched is True
    assert "quality" in d2.reason.lower()


def test_engine_skips_unknown_bucket():
    engine = AdDecisionEngine(default_ad_catalog())
    demos = {1: DemographicEstimate(40.0, "unknown", "unknown", 3, True)}
    d = engine.decide(_one_track_summary(), demos, now_ts=10.0)
    assert d.ad.segment == "default_ambient" and d.segment_scores == {}


def test_load_catalog_from_yaml_and_requires_default_ambient(tmp_path):
    import pytest
    from src.ads.catalog import load_catalog

    good = tmp_path / "ads.yaml"
    good.write_text(
        "- {ad_id: a1, title: T1, segment: default_ambient, media_url: /x.svg, media_type: image/svg+xml, tagline: t}\n"
        "- {ad_id: a2, title: T2, segment: adult_general, media_url: /y.svg, media_type: image/svg+xml, tagline: t, min_audience_age: 18}\n",
        encoding="utf-8",
    )
    items = load_catalog(str(good))
    assert [i.ad_id for i in items] == ["a1", "a2"]
    assert items[1].min_audience_age == 18 and items[0].min_audience_age is None

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "- {ad_id: a2, title: T2, segment: adult_general, media_url: /y.svg, media_type: image/svg+xml, tagline: t}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_catalog(str(bad))


def test_vn_catalog_file_is_valid():
    from src.ads.catalog import load_catalog

    segs = {i.segment for i in load_catalog("configs/ads_vn.yaml")}
    assert segs == {"young_female", "young_male", "adult_general", "family_kids", "senior", "default_ambient"}


def test_senior_with_child_maps_to_family_with_vn_family_buckets():
    senior = DemographicEstimate(70.0, "senior", "female", 3, True)
    default = AdDecisionEngine(default_ad_catalog())
    vn = AdDecisionEngine(default_ad_catalog(), family_adult_buckets=("young_adult", "adult", "senior"))
    assert default._map_segment(senior, has_child=True) == "senior"
    assert vn._map_segment(senior, has_child=True) == "family_kids"


def _restricted_catalog():
    import dataclasses

    return [
        dataclasses.replace(i, min_audience_age=18) if i.segment == "adult_general" else i
        for i in default_ad_catalog()
    ]


def _adult_and_teen_scene(adult_age=40.0):
    tracks = {
        1: TrackEngagement(1, 0.0, 10.0, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True),
        2: TrackEngagement(2, 0.0, 10.0, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True),
        3: TrackEngagement(3, 0.0, 10.0, roi_dwell_sec=0.5, attention=False, attention_sec=0.0, in_roi=True),
    }
    demos = {
        1: DemographicEstimate(adult_age, "adult", "male", 3, True),
        2: DemographicEstimate(adult_age, "adult", "female", 3, True),
        3: DemographicEstimate(16.0, "teen", "male", 3, True),
    }
    return EngagementSummary(3, 3, 2.0, 0.66, 0, 0, tracks), demos


def test_restricted_ad_suppressed_when_minor_in_window():
    engine = AdDecisionEngine(_restricted_catalog(), minor_safety_margin_years=5.0)
    summary, demos = _adult_and_teen_scene()
    d = engine.decide(summary, demos, now_ts=10.0)
    assert "adult_general" not in d.segment_scores
    assert d.ad.segment != "adult_general"


def test_restricted_ad_allowed_when_all_adults_above_margin():
    engine = AdDecisionEngine(_restricted_catalog(), minor_safety_margin_years=5.0)
    summary, demos = _adult_and_teen_scene()
    del demos[3], summary.tracks[3]  # the teen leaves entirely
    d = engine.decide(summary, demos, now_ts=10.0)
    assert d.ad.segment == "adult_general"


def test_restricted_ad_suppressed_for_adult_near_the_age_limit():
    engine = AdDecisionEngine(_restricted_catalog(), minor_safety_margin_years=5.0)
    summary, demos = _adult_and_teen_scene(adult_age=21.0)  # 21 < 18 + 5: estimate error could hide a minor
    del demos[3]
    d = engine.decide(summary, demos, now_ts=10.0)
    assert d.ad.segment != "adult_general"


def _track(tid, ts):
    return TrackEngagement(tid, 0.0, ts, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True)


def test_restricted_ad_on_screen_is_dropped_immediately_when_minor_arrives():
    engine = AdDecisionEngine(_restricted_catalog(), min_display_sec=12.0, minor_safety_margin_years=5.0)
    adult = DemographicEstimate(40.0, "adult", "male", 3, True)
    d1 = engine.decide(EngagementSummary(1, 1, 3.0, 1.0, 0, 0, {1: _track(1, 1.0)}), {1: adult}, now_ts=1.0)
    assert d1.ad.segment == "adult_general"
    child = DemographicEstimate(8.0, "child", "male", 3, True)
    tracks = {1: _track(1, 4.0), 2: _track(2, 4.0)}
    d2 = engine.decide(EngagementSummary(2, 2, 3.0, 1.0, 0, 0, tracks), {1: adult, 2: child}, now_ts=4.0)
    assert d2.ad.min_audience_age is None and d2.switched is True  # no waiting for the cooldown


def test_restricted_ad_suppressed_when_a_viewer_has_no_usable_age():
    engine = AdDecisionEngine(_restricted_catalog(), minor_safety_margin_years=5.0)
    adult = DemographicEstimate(40.0, "adult", "male", 3, True)
    for other in (None, DemographicEstimate(14.0, "unknown", "unknown", 3, True)):
        engine = AdDecisionEngine(_restricted_catalog(), minor_safety_margin_years=5.0)
        tracks = {1: _track(1, 10.0), 2: _track(2, 10.0)}
        demos = {1: adult} if other is None else {1: adult, 2: other}
        d = engine.decide(EngagementSummary(2, 2, 3.0, 1.0, 0, 0, tracks), demos, now_ts=10.0)
        assert d.ad.min_audience_age is None


def test_totals_average_only_periods_with_an_audience(tmp_path):
    db = AnalyticsDB(tmp_path / "avg.db")
    assert db.get_totals()["avg_dwell_sec"] == 0.0
    for active in (1, 0, 0, 0):
        db.insert_rollup(RollupRecord("t", active, active, 20.0 * active, 1.0 * active, {}, {}, "ad", 0.0))
    totals = db.get_totals()
    assert (totals["avg_dwell_sec"], totals["avg_attention_rate"]) == (20.0, 1.0)
    assert (totals["total_visitors_logged"], totals["rollup_count"]) == (1, 4)
