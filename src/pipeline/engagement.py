"""Ephemeral engagement tracking: dwell time, attention, virtual line crossing, and TTL expiry."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from src.pipeline.detector_tracker import Box, TrackedPerson

# A track counts as a visitor only after this much on-screen time: a body box missed for one frame spawns a short-lived
# face-rescue id for someone who is already counted.
MIN_VISIT_SEC = 0.5
# Half-width of the dead band around the counting line (share of frame height), so box jitter is not a crossing.
LINE_MARGIN_NORM = 0.02


@dataclass(slots=True)
class TrackEngagement:
    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    roi_dwell_sec: float
    attention: bool
    attention_sec: float
    in_roi: bool


@dataclass(slots=True)
class EngagementSummary:
    active_count: int
    unique_visitors_total: int
    avg_dwell_sec: float
    attention_rate: float
    in_count: int
    out_count: int
    tracks: dict[int, TrackEngagement]


@dataclass(slots=True)
class _InternalState:
    first_seen_ts: float
    last_seen_ts: float
    roi_dwell_sec: float
    attention: bool
    attention_sec: float
    in_roi: bool
    below_line: bool
    visible_sec: float
    counted: bool


class EngagementTracker:
    """Computes ROI dwell time, attention, and line crossings with automatic TTL memory purge."""

    px_scale: float = 1.0  # runner sets this when it downscales frames, so pixel thresholds keep their native meaning

    def __init__(
        self,
        roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        lost_ttl_sec: float = 3.0,
        line_y_norm: float | None = None,
        min_face_attention_px: int = 16,
    ) -> None:
        self.roi_norm = roi_norm
        self.lost_ttl_sec = lost_ttl_sec
        self.line_y_norm = line_y_norm
        self.min_face_attention_px = min_face_attention_px

        self._states: dict[int, _InternalState] = {}
        self._last_update_ts: float | None = None
        self._expired: list[int] = []
        # Counted IDs expired by TTL; ByteTrack may revive them later and they must not be counted as new visitors.
        self._recently_expired: OrderedDict[int, None] = OrderedDict()
        self._unique_visitors_total = 0
        self._in_count = 0
        self._out_count = 0

    def _is_in_roi(self, box: Box, height: int, width: int) -> bool:
        cx = ((box[0] + box[2]) * 0.5) / max(1, width)
        cy = ((box[1] + box[3]) * 0.5) / max(1, height)
        rx1, ry1, rx2, ry2 = self.roi_norm
        return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

    def _has_attention(self, person: TrackedPerson) -> bool:
        if person.face_box is None:
            return False
        fw = person.face_box[2] - person.face_box[0]
        fh = person.face_box[3] - person.face_box[1]
        need = max(1, round(self.min_face_attention_px * self.px_scale))
        return fw >= need and fh >= need

    def update(
        self,
        tracks: list[TrackedPerson],
        frame_shape: tuple[int, int],
        now_ts: float,
    ) -> EngagementSummary:
        height, width = frame_shape[:2]
        line_y = self.line_y_norm * height if self.line_y_norm is not None else None
        seen_now: set[int] = set()

        for p in tracks:
            seen_now.add(p.track_id)
            in_roi = self._is_in_roi(p.body_box, height, width)
            attention = in_roi and self._has_attention(p)
            center_y = (p.body_box[1] + p.body_box[3]) * 0.5

            if p.track_id not in self._states:
                revived = p.track_id in self._recently_expired
                if revived:
                    del self._recently_expired[p.track_id]
                self._states[p.track_id] = _InternalState(
                    first_seen_ts=now_ts,
                    last_seen_ts=now_ts,
                    roi_dwell_sec=0.0,
                    attention=attention,
                    attention_sec=0.0,
                    in_roi=in_roi,
                    below_line=line_y is not None and center_y >= line_y,
                    visible_sec=0.0,
                    counted=revived,
                )
            else:
                st = self._states[p.track_id]
                dt = max(0.0, now_ts - st.last_seen_ts)
                if in_roi:
                    st.roi_dwell_sec += dt
                    if attention:
                        st.attention_sec += dt
                if st.last_seen_ts == self._last_update_ts:  # seen in the previous update too, so dt was on screen
                    st.visible_sec += dt
                if not st.counted and st.visible_sec >= MIN_VISIT_SEC:
                    st.counted = True
                    self._unique_visitors_total += 1
                if line_y is not None:
                    margin = LINE_MARGIN_NORM * height
                    if not st.below_line and center_y > line_y + margin:
                        st.below_line = True
                        self._in_count += 1
                    elif st.below_line and center_y < line_y - margin:
                        st.below_line = False
                        self._out_count += 1
                st.last_seen_ts = now_ts
                st.attention = attention
                st.in_roi = in_roi

        self._last_update_ts = now_ts

        to_delete = [
            tid
            for tid, st in self._states.items()
            if tid not in seen_now and (now_ts - st.last_seen_ts) > self.lost_ttl_sec
        ]
        for tid in to_delete:
            self._expired.append(tid)
            if self._states.pop(tid).counted:
                self._recently_expired[tid] = None
                if len(self._recently_expired) > 2048:
                    self._recently_expired.popitem(last=False)

        active_tracks: dict[int, TrackEngagement] = {}
        for tid in seen_now:
            st = self._states[tid]
            active_tracks[tid] = TrackEngagement(
                track_id=tid,
                first_seen_ts=st.first_seen_ts,
                last_seen_ts=st.last_seen_ts,
                roi_dwell_sec=round(st.roi_dwell_sec, 3),
                attention=st.attention,
                attention_sec=round(st.attention_sec, 3),
                in_roi=st.in_roi,
            )

        active_count = len(active_tracks)
        avg_dwell = (
            sum(t.roi_dwell_sec for t in active_tracks.values()) / active_count
            if active_count > 0
            else 0.0
        )
        attn_rate = (
            sum(1 for t in active_tracks.values() if t.attention) / active_count
            if active_count > 0
            else 0.0
        )

        return EngagementSummary(
            active_count=active_count,
            unique_visitors_total=self._unique_visitors_total,
            avg_dwell_sec=round(avg_dwell, 2),
            attention_rate=round(attn_rate, 3),
            in_count=self._in_count,
            out_count=self._out_count,
            tracks=active_tracks,
        )

    def pop_expired_ids(self) -> list[int]:
        """Return and clear track IDs purged after lost_ttl_sec."""
        ids = list(self._expired)
        self._expired.clear()
        return ids

    def reset(self) -> None:
        """Clear all active and cumulative counters when switching video sources."""
        self._states.clear()
        self._expired.clear()
        self._recently_expired.clear()
        self._last_update_ts = None
        self._unique_visitors_total = 0
        self._in_count = 0
        self._out_count = 0
