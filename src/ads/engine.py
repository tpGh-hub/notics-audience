"""Attention-weighted Ad Decision Engine with sliding window, cooldown, and hysteresis."""

from __future__ import annotations

from dataclasses import dataclass

from src.ads.catalog import AdItem
from src.pipeline.demographics import DemographicEstimate
from src.pipeline.engagement import EngagementSummary


@dataclass(slots=True)
class AdDecision:
    ad: AdItem
    reason: str
    winning_segment: str
    segment_scores: dict[str, float]
    switched: bool


class AdDecisionEngine:
    """Selects targeted ads from active viewer demographics while preventing rapid flickering."""

    def __init__(
        self,
        catalog: list[AdItem],
        window_sec: float = 5.0,
        min_display_sec: float = 12.0,
        switch_margin: float = 1.2,
    ) -> None:
        self.catalog = catalog
        self._by_segment = {item.segment: item for item in catalog}
        self.default_ad = self._by_segment.get("default_ambient", catalog[0])
        self.window_sec = window_sec
        self.min_display_sec = min_display_sec
        self.switch_margin = switch_margin

        self._current_ad: AdItem | None = None
        self._last_switch_ts: float | None = None
        self._recent_obs: dict[int, tuple[float, TrackEngagement, DemographicEstimate | None]] = {}

    @staticmethod
    def _map_segment(est: DemographicEstimate, has_child: bool) -> str:
        if est.age_bucket == "child" or (has_child and est.age_bucket in ("young_adult", "adult")):
            return "family_kids"
        if est.age_bucket == "senior":
            return "senior"
        if est.age_bucket in ("teen", "young_adult"):
            return "young_female" if est.gender == "female" else "young_male"
        return "adult_general"

    def decide(
        self,
        summary: EngagementSummary,
        demographics: dict[int, DemographicEstimate],
        now_ts: float,
    ) -> AdDecision:
        for tid, eng in summary.tracks.items():
            if (now_ts - eng.last_seen_ts) <= self.window_sec:
                self._recent_obs[tid] = (eng.last_seen_ts, eng, demographics.get(tid))

        stale_ids = [
            tid for tid, (obs_ts, _, _) in self._recent_obs.items() if (now_ts - obs_ts) > self.window_sec
        ]
        for tid in stale_ids:
            del self._recent_obs[tid]

        has_child = any(
            est is not None and est.age_bucket == "child"
            for _, _, est in self._recent_obs.values()
        )

        scores: dict[str, float] = {}
        for _, eng, est in self._recent_obs.values():
            if est is None:
                continue
            seg = self._map_segment(est, has_child=has_child)
            weight = 1.0
            if eng.attention:
                weight *= 2.0
            if eng.roi_dwell_sec >= 2.0:
                weight *= 1.5
            scores[seg] = round(scores.get(seg, 0.0) + weight, 3)

        if not scores:
            best_seg = "default_ambient"
            candidate = self.default_ad
        else:
            best_seg = max(scores, key=lambda k: scores[k])
            candidate = self._by_segment.get(best_seg, self.default_ad)

        if self._current_ad is None:
            self._current_ad = candidate
            self._last_switch_ts = now_ts
            return AdDecision(
                ad=candidate,
                reason=f"Initial selection for {best_seg}" if scores else "No active audience; default ambient",
                winning_segment=best_seg,
                segment_scores=scores,
                switched=True,
            )

        if candidate.ad_id == self._current_ad.ad_id:
            return AdDecision(
                ad=self._current_ad,
                reason=f"Sustaining {self._current_ad.segment}",
                winning_segment=best_seg,
                segment_scores=scores,
                switched=False,
            )

        elapsed = now_ts - (self._last_switch_ts or now_ts)
        if elapsed < self.min_display_sec:
            remaining = round(self.min_display_sec - elapsed, 1)
            return AdDecision(
                ad=self._current_ad,
                reason=f"Cooldown active ({remaining}s left) — holding {self._current_ad.segment}",
                winning_segment=best_seg,
                segment_scores=scores,
                switched=False,
            )

        cur_score = scores.get(self._current_ad.segment, 0.0)
        cand_score = scores.get(best_seg, 0.0)
        if cur_score > 0.0 and cand_score < cur_score * self.switch_margin:
            return AdDecision(
                ad=self._current_ad,
                reason=f"Hysteresis margin not met ({cand_score:.1f} < {cur_score * self.switch_margin:.1f})",
                winning_segment=best_seg,
                segment_scores=scores,
                switched=False,
            )

        prev_seg = self._current_ad.segment
        self._current_ad = candidate
        self._last_switch_ts = now_ts
        return AdDecision(
            ad=candidate,
            reason=f"Switched {prev_seg} -> {candidate.segment} (score {cand_score:.1f})",
            winning_segment=best_seg,
            segment_scores=scores,
            switched=True,
        )
