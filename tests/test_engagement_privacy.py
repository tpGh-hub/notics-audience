import numpy as np
from src.pipeline.detector_tracker import TrackedPerson, _FaceRescueTracker, pair_faces_to_persons
from src.pipeline.engagement import EngagementTracker
from src.pipeline.privacy import PrivacyGuard


def test_engagement_accumulates_dwell_attention_and_expires_after_ttl():
    tracker = EngagementTracker(roi_norm=(0.0, 0.0, 1.0, 1.0), lost_ttl_sec=3.0)
    p1 = TrackedPerson(
        track_id=1,
        body_box=(20, 20, 100, 200),
        body_conf=0.9,
        face_box=(40, 25, 70, 60),
        face_conf=0.9,
    )
    tracker.update([p1], frame_shape=(240, 320), now_ts=10.0)
    s1 = tracker.update([p1], frame_shape=(240, 320), now_ts=12.5)
    assert s1.unique_visitors_total == 1
    assert s1.tracks[1].roi_dwell_sec == 2.5
    assert s1.tracks[1].attention is True
    assert s1.tracks[1].attention_sec == 2.5

    s2 = tracker.update([], frame_shape=(240, 320), now_ts=16.0)
    assert 1 not in s2.tracks
    assert 1 in tracker.pop_expired_ids()


def test_line_crossing_counts_in_and_out():
    tracker = EngagementTracker(roi_norm=(0.0, 0.0, 1.0, 1.0), lost_ttl_sec=3.0, line_y_norm=0.5)
    p_top = TrackedPerson(1, (40, 20, 80, 80), 0.9, None, None)
    p_bot = TrackedPerson(1, (40, 120, 80, 180), 0.9, None, None)
    tracker.update([p_top], frame_shape=(200, 200), now_ts=1.0)
    s = tracker.update([p_bot], frame_shape=(200, 200), now_ts=2.0)
    assert s.in_count == 1
    assert s.out_count == 0


def test_privacy_guard_blurs_face_and_upper_body_fallback():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[20:60, 40:80] = 255
    p_no_face = TrackedPerson(1, (20, 10, 100, 190), 0.9, None, None)
    guard = PrivacyGuard(privacy_blur=True, blur_kernel=31)
    out = guard.apply(frame, [p_no_face])
    assert out.shape == frame.shape
    assert not np.array_equal(out[20:60, 40:80], frame[20:60, 40:80])
    assert np.array_equal(out[120:180, 120:180], frame[120:180, 120:180])


def test_privacy_guard_expands_fallback_blur_for_partial_upper_body():
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    # Bright pattern at y=65..78 (50%-62% inside box y=10..130)
    frame[65:78, 70:130] = 255
    # Partial upper-body box: width=100, height=120 -> aspect_ratio=1.2 (< 1.8)
    partial_person = TrackedPerson(1, (50, 10, 150, 130), 0.9, None, None)
    guard = PrivacyGuard(privacy_blur=True, blur_kernel=31)
    out = guard.apply(frame, [partial_person])
    assert not np.array_equal(out[65:78, 70:130], frame[65:78, 70:130])


def test_revived_track_id_after_ttl_is_not_counted_twice():
    tracker = EngagementTracker(roi_norm=(0.0, 0.0, 1.0, 1.0), lost_ttl_sec=3.0)
    p5 = TrackedPerson(5, (20, 20, 100, 200), 0.9, None, None)
    p6 = TrackedPerson(6, (120, 20, 200, 200), 0.9, None, None)
    tracker.update([p5], frame_shape=(240, 320), now_ts=0.0)
    tracker.update([p5], frame_shape=(240, 320), now_ts=0.5)
    tracker.update([], frame_shape=(240, 320), now_ts=4.0)
    assert 5 in tracker.pop_expired_ids()
    s = tracker.update([p5], frame_shape=(240, 320), now_ts=5.0)
    assert s.unique_visitors_total == 1
    tracker.update([p5, p6], frame_shape=(240, 320), now_ts=5.5)
    s = tracker.update([p5, p6], frame_shape=(240, 320), now_ts=6.0)
    assert s.unique_visitors_total == 2
    tracker.reset()
    tracker.update([p5], frame_shape=(240, 320), now_ts=6.5)
    s = tracker.update([p5], frame_shape=(240, 320), now_ts=7.0)
    assert s.unique_visitors_total == 1


def test_one_person_is_counted_once_when_the_body_box_drops_out_for_single_frames():
    tracker = EngagementTracker()
    rescue = _FaceRescueTracker()
    face = ((40, 20, 60, 40), 0.9)
    body = {"track_id": 7, "body_box": (20, 10, 80, 95), "body_conf": 0.9}
    for i in range(100):
        persons = [] if i in (20, 45, 70) else [body]
        tracks = pair_faces_to_persons(persons, [face], frame_shape=(100, 100), rescue_tracker=rescue)
        s = tracker.update(tracks, frame_shape=(100, 100), now_ts=i / 25)
    assert s.unique_visitors_total == 1


def test_standing_on_the_line_is_not_a_crossing_but_walking_back_is():
    tracker = EngagementTracker(line_y_norm=0.5)

    def at(cy, ts):
        return tracker.update([TrackedPerson(1, (40, cy - 30, 80, cy + 30), 0.9, None, None)], (200, 200), now_ts=ts)

    for i in range(100):
        s = at(104 if i % 2 else 96, i / 25)  # exactly the 2% dead band
    assert (s.in_count, s.out_count) == (0, 0)
    s = at(130, 5.0)
    assert (s.in_count, s.out_count) == (1, 0)
    s = at(70, 6.0)
    assert (s.in_count, s.out_count) == (1, 1)
