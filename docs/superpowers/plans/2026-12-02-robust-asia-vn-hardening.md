# Robustness + Vietnam/Asia Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make LuminaCount keep working (and say honestly how well it is working) under harsh conditions (dark, noisy, hazy, glare, IR/grayscale, occlusion), and add a thin Vietnam-focused regional profile, as a personal non-commercial project tested on video files.

**Architecture:** Add a per-frame quality assessor + health monitor that gates demographics/ad targeting ("unknown" instead of guessing, `default_ambient` fallback when unreliable). Rework `AdaptiveEnhancer` (ROI luminance, smoothing, hysteresis, LAB gamma, denoise, conditional dehaze). Expose tracker thresholds and age bounds in config. Offline scripts (`src/eval`, `scripts/`) measure effects; they are never imported by runtime code.

**Tech Stack:** Python 3.13, FastAPI, pydantic v2, OpenCV, numpy, torch/ultralytics (already installed), pytest, vanilla JS.

**Spec:** `docs/superpowers/specs/2026-11-29-lowlight-dooh-people-analytics-design.md` (privacy anti-goals still apply). Design rationale came from an in-session review of the code; the decisions it produced are written into the tasks below.

## Global Constraints

- Privacy invariant: never write raw frames, face crops, or embeddings to disk or DB. No race/ethnicity/skin-tone inference at runtime. Region is an operator-chosen config value, never inferred per person.
- Bucket **names** stay `child, teen, young_adult, adult, senior` (UI, ads, DB JSON keys depend on them). Only the numeric bounds become configurable. New value `"unknown"` may appear for age bucket and gender.
- Existing tests must keep passing unchanged unless a task says otherwise. Tests use fakes; no network, no real weights.
- Defaults must preserve today's behaviour except where a task states a new default.
- Run commands from repo root with `.\.venv\Scripts\python.exe -m pytest`. Dev/test runs are delegated to the `audit` subagent per the user's global rules.
- Do not commit: the user has not asked. `web/index.html` already has uncommitted user edits; edit it in place and keep them.
- FPS target 25 (`input.target_fps`), floor 15 FPS (used by the eval report and the Task 5 pass/fail note).
- Non-commercial licences are acceptable (personal project). Dataset files live outside the repo and are passed by path.

## Review Focus

- All-black, all-white, tiny (e.g. 8x8) or non-contiguous frame passed to `assess_frame` → returns a `FrameQuality` with `score` in [0,1], no exception. (Task 2)
- Grayscale/IR video → `is_grayscale` true, gender `"unknown"`, pipeline keeps counting. (Tasks 2, 3)
- Luminance oscillating around `dark_threshold` → enhancer does not toggle every frame. (Task 4)
- Switching source mid-run → health monitor and enhancer smoothing state reset, no stale "unreliable". (Tasks 2, 4)
- Dashboard receives `"unknown"` keys in `age_bucket_counts`/`gender_counts` → charts still render. (Task 6)

---

### Task 1: Foundation — tracker config, configurable age bounds, "unknown" gender, no re-count of revived IDs

**Files:**
- Modify: `src/config.py`, `configs/default.yaml`, `src/pipeline/detector_tracker.py` (`UltralyticsTrackerBackend.__init__`, `PersonFaceTracker.__init__`), `src/pipeline/demographics.py`, `src/pipeline/engagement.py`, `src/ads/engine.py`, `src/pipeline/runner.py` (`_get_tracker`, `_get_demographics`), `src/api/app.py` (`list_ads`)
- Test: `tests/test_config.py`, `tests/test_demographics.py`, `tests/test_detector_tracker.py`, `tests/test_engagement_privacy.py`, `tests/test_ads_and_storage.py`, `tests/test_api.py`

**Interfaces:**
- Produces: `DetectorConfig.track_high_thresh/track_low_thresh/new_track_thresh/match_thresh: float` (defaults 0.25/0.1/0.25/0.8 = current ultralytics values, bounds 0.01–0.99); `DemographicsConfig.age_bounds: tuple[float,float,float,float] = (13.0,18.0,31.0,51.0)` (validator: strictly ascending) and `bucket_hysteresis_years: float = 1.5`; `DEFAULT_AGE_BOUNDS`, `BUCKET_NAMES` in `demographics.py`; `age_to_bucket(age: float, bounds=DEFAULT_AGE_BOUNDS) -> str`; `_resolve_bucket_with_hysteresis(age, prev_bucket, margin=1.5, bounds=DEFAULT_AGE_BOUNDS) -> str`; `DemographicEstimator(..., age_bounds=DEFAULT_AGE_BOUNDS, bucket_hysteresis_years=1.5)`.
- `EngagementTracker` re-count fix (replaces any config validator, which cannot see the *actual* processing FPS): keep a bounded record (`collections.OrderedDict`, max 2048 entries) of recently expired track IDs, cleared in `reset()`. When an ID in that record reappears it gets a fresh `_InternalState` but `_unique_visitors_total` is **not** incremented, and the ID is removed from the record. This is what stops ByteTrack revival (after the engagement TTL) from inflating visitor totals at any FPS.

- [ ] **Step 1: Write failing tests**
  - `test_revived_track_id_after_ttl_is_not_counted_twice` (in `tests/test_engagement_privacy.py`): ID 5 seen at t=0, absent until t=4 with `lost_ttl_sec=3.0` (expired, appears in `pop_expired_ids()`), seen again at t=5 → `unique_visitors_total == 1`; a genuinely new ID 6 → 2; after `reset()` ID 5 counts again.
  - `test_age_bounds_vn_buckets`: with `bounds=(16,18,31,60)`: `age_to_bucket(15.9)=="child"`, `17=="teen"`, `59.9=="adult"`, `60=="senior"`; default bounds reproduce 13/18/31/51 (existing `test_age_to_bucket_mapping` untouched).
  - `test_age_bounds_must_ascend`: `DemographicsConfig(age_bounds=(18,13,31,51))` raises.
  - `test_mivolo_backend_returns_unknown_gender_without_gender_output`: follow the fake-model pattern in `test_mivolo_backend_passes_bgr_crops_and_uses_gender_id2label`; no `gender_class_idx`/`gender_output` on the outputs → gender `"unknown"`; a label containing neither "male" nor "female" → `"unknown"`.
  - `test_unknown_gender_maps_to_adult_general`: `AdDecisionEngine._map_segment` for `DemographicEstimate(age=22, age_bucket="young_adult", gender="unknown", ...)` returns `"adult_general"`.
  - `test_tracker_thresholds_reach_bytetrack_args`: follow the monkeypatch pattern of `test_ultralytics_backend_tracks_only_persons_and_keeps_raw_faces`; assert the four thresholds from config land on the tracker args.
  - `test_api_ads_lists_pipeline_catalog`: `/api/ads` returns the same ad ids as `app.state.pipeline.catalog`.
- [ ] **Step 2: Run them; expect FAIL**
- [ ] **Step 3: Implement.** In `demographics.py` replace `_BUCKET_BOUNDS`/literal thresholds by a function deriving `(low, high)` per bucket from `bounds`; backend gender: `"female"` if "female" in label, `"male"` if "male" in label, else `"unknown"`, and `"unknown"` when no gender output exists. Vote code must tolerate `"unknown"` labels (it wins only by weight like any label). `engine._map_segment`: `gender == "unknown"` with teen/young_adult → `"adult_general"`. Runner passes new config values through; `app.list_ads` uses `pipe.catalog`. `bt_args.<thr> = value` for the four thresholds in `UltralyticsTrackerBackend`.
- [ ] **Step 4: Run full suite; expect PASS**

### Task 2: Frame quality, health monitor, ad fallback, telemetry

**Files:**
- Create: `src/pipeline/quality.py`, `tests/test_quality.py`
- Modify: `src/config.py` (new `QualityConfig` on `AppConfig`), `configs/default.yaml`, `src/api/schemas.py` (`TelemetryPayload`), `src/pipeline/runner.py`, `src/ads/engine.py` (`decide`)
- Test: `tests/test_quality.py`, `tests/test_ads_and_storage.py`, `tests/test_api.py`

**Interfaces:**
- Produces: `FrameQuality` dataclass(slots) `luminance: float` (median HSV-V inside ROI), `clipped_ratio: float` (fraction V>250), `noise_sigma: float` (`1.4826 * median(|gray - medianBlur(gray,3)|)`), `haze_score: float` (mean dark channel / 255, patch 15), `is_grayscale: bool` (mean per-pixel max-min channel spread < 3.0), `score: float`, `conditions: tuple[str, ...]`.
- `assess_frame(frame: np.ndarray, roi_norm: tuple[float,float,float,float] = (0,0,1,1), dark_threshold: float = 75.0) -> FrameQuality`. Works on the frame downscaled to ≤320 px on the long side. `score = min(clip(luminance/60,0,1), 1-min(1,clipped_ratio*2), 1-min(1,noise_sigma/20))` (haze not in score). **Two calls per frame in the runner:** `assess_frame(raw)` supplies `conditions` for telemetry and routing for the enhancer (Task 4); `assess_frame(enhanced).score` is the score that drives `HealthMonitor` and demographics gating, because a dark scene the enhancer recovers is still usable (a raw-frame score would mark the headline `demo_darken_factor≈0.15` demo `unreliable`). Conditions: `low_light` (luminance<dark_threshold), `glare` (clipped>0.08), `noisy` (sigma>8), `haze` (haze_score>0.45 and luminance>100), `grayscale`. Must not raise on empty-ish/tiny/black/white frames.
- `HealthMonitor(degraded_below: float, unreliable_below: float, unreliable_after_sec: float)` with `update(score: float, now_ts: float) -> Literal["ok","degraded","unreliable"]` and `reset() -> None`. `score >= degraded_below` → ok; below → degraded; `score < unreliable_below` continuously for ≥ `unreliable_after_sec` → unreliable; recovers to degraded as soon as `score >= unreliable_below`.
- `QualityConfig`: `degraded_below=0.6`, `unreliable_below=0.3`, `unreliable_after_sec=5.0` (ge 0), `min_for_demographics=0.35`, `fallback_on_unreliable=True`, `haze_above=0.45`, `noisy_above_sigma=8.0`.
- `TelemetryPayload` new fields: `frame_quality: float = 1.0`, `conditions: list[str] = []`, `health: str = "ok"`, `demographics_active: bool = True`, `targeting_mode: str = "targeted"` (`"fallback"` when forced default).
- `AdDecisionEngine.decide(summary, demographics, now_ts, force_default: bool = False)`: when true returns the default ad immediately (bypasses cooldown), reason `"Low signal quality; default ambient"`, `winning_segment="default_ambient"`, `switched` true only if the current ad changed. Also: persons with `age_bucket == "unknown"` are skipped in scoring (same as `est is None`).

- [ ] **Step 1: Write failing tests**
  - `test_quality_good_frame_scores_high`: textured mid-bright frame (seeded noise-free gradient + shapes) → `score > 0.8`, `conditions == ()`.
  - `test_quality_dark_noisy_frame_flags_conditions`: frame `*0.1` plus Gaussian noise sigma 12 → `"low_light"` and `"noisy"` in conditions, `score < 0.35`.
  - `test_quality_detects_grayscale`: `cv2.cvtColor(gray→BGR)` frame → `is_grayscale` and `"grayscale"` in conditions; a colour frame → False.
  - `test_quality_degenerate_frames_do_not_raise`: `np.zeros((8,8,3))`, `np.full((480,640,3),255)`, `np.zeros((1,1,3))` → score within [0,1].
  - `test_health_monitor_transitions`: scores 0.2 at t=0,3 → `degraded`; at t=5.1 → `unreliable`; score 0.5 at t=5.2 → `degraded`; 0.9 → `ok`; `reset()` returns to ok.
  - `test_engine_force_default_bypasses_cooldown`: after a targeted ad was just selected, `force_default=True` returns default ad with `switched is True`.
  - `test_engine_skips_unknown_bucket`: only `"unknown"` observations → default ad, empty `segment_scores`.
  - `test_pipeline_black_frames_go_unreliable_and_fallback`: pipeline with a fake source of all-zero frames, fake tracker (no tracks), `quality.unreliable_after_sec=0.0`; after 2 `step_once()` calls telemetry `health=="unreliable"`, `targeting_mode=="fallback"`, `current_ad.segment=="default_ambient"`. Follow the fakes in `tests/test_api.py`.
  - `test_enhanced_dark_scene_is_not_unreliable`: uniform-ish textured frame at luminance ≈20 (what `demo_darken_factor≈0.15` produces) through the pipeline with `unreliable_after_sec=0.0` → after 2 steps `health != "unreliable"`, `targeting_mode == "targeted"`.
  - `test_e2e_dark_video_pipeline_writes_zero_images_and_flushes_rollup` keeps passing unchanged (its stubs have no new methods or kwargs).
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement** `quality.py`; in `runner._process_frame`: `raw_q = assess_frame(raw, roi_norm, dark_threshold)` → `enhancer.enhance(raw, quality=raw_q)` → `enh_q = assess_frame(enhanced, roi_norm, dark_threshold)`; update the health monitor with `enh_q.score` and `time.monotonic()`; telemetry `frame_quality = enh_q.score`, `conditions = list(raw_q.conditions)`; `demographics_active = enh_q.score >= min_for_demographics` (consumed by Task 3); pass `force_default = fallback_on_unreliable and health == "unreliable"` to `decide`. `_reset_tracking_state_locked` also calls `health.reset()`.
- [ ] **Step 4: Run full suite; expect PASS**

### Task 3: Demographic abstention

**Files:**
- Modify: `src/pipeline/demographics.py` (`DemographicEstimator.__init__`, `process`, estimate assembly), `src/config.py` (`DemographicsConfig`), `configs/default.yaml`, `src/pipeline/runner.py`
- Test: `tests/test_demographics.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `demographics_active`, `FrameQuality.is_grayscale` from Task 2.
- Produces: `DemographicsConfig.max_age_dispersion_years: float = 12.0` (ge 1), `min_gender_vote_share: float = 0.7` (0.5–1.0), `min_samples_for_estimate: int = 1` (ge 1); `DemographicEstimator(..., max_age_dispersion_years, min_gender_vote_share, min_samples_for_estimate)` constructor args only. **`process(frame, tracks, frame_idx)` keeps its current signature** (test stubs such as `StubDemo.process(self, frame, tracks, frame_idx)` in `test_e2e_smoke.py` must keep working). Estimate rules: weighted median absolute deviation of ages (weighted median of `|age - median|` with the sample weights) > `max_age_dispersion_years` → `age_bucket="unknown"` (age field still set, `st.current_bucket` not overwritten with "unknown"); winning gender weight share < `min_gender_vote_share` → `gender="unknown"`; `sample_count < min_samples_for_estimate` → both unknown. The two quality gates live in the **runner**, not the estimator: when `demographics_active` is false the runner skips `process(...)` and reuses `self._latest_demos` filtered to the current track ids (existing estimates stay, no new inference); when `raw_q.is_grayscale` it replaces each estimate with `dataclasses.replace(est, gender="unknown")`. Verified against current tests: with these defaults `test_periodic_inference_majority_vote_and_body_only_fallback` (male share ≈0.86, ages 22/26/26) and `test_quality_weighted_voting_prefers_centered_face_over_edge_truncated_body` (weighted MAD 0, female share ≈0.9) still pass.

- [ ] **Step 1: Write failing tests** (fake backend like `test_periodic_inference_majority_vote_and_body_only_fallback`)
  - `test_high_age_dispersion_yields_unknown_bucket`: samples ages 20,60,25,70 equal weight → `age_bucket=="unknown"`; samples 28,30,31 → a real bucket.
  - `test_split_gender_vote_yields_unknown`: 3 male / 2 female equal weights (share 0.6 < 0.7) → `"unknown"`; 4/1 → `"male"`.
  - `test_low_quality_frames_skip_inference_and_keep_estimates`: pipeline test with a fake demographics object that counts `process` calls; after quality drops below `min_for_demographics` the call count stops growing while telemetry still reports the previous estimates for tracks still present.
  - `test_grayscale_pipeline_reports_unknown_gender_and_keeps_counting`: pipeline with grayscale-frame fake source and fake demographics returning "male" → telemetry `gender_counts` has no `"male"` (has `"unknown"`), `active_count` still counts fake tracks.
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement** (weighted MAD via existing `_weighted_median` on absolute deviations; runner gates as described above).
- [ ] **Step 4: Run full suite; expect PASS**

### Task 4: Enhancer rework

**Files:**
- Modify: `src/pipeline/enhancement.py`, `src/config.py` (`EnhancementConfig`), `configs/default.yaml`, `src/pipeline/runner.py`
- Create: `src/pipeline/dehaze.py` (dark-channel prior)
- Test: `tests/test_enhancement.py`, `tests/test_dehaze.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `FrameQuality` (Task 2).
- Produces `EnhancementConfig` additions: `luminance_stat: Literal["mean","median"] = "median"` (median of HSV-V inside `engagement.roi_norm`), `luminance_ema_alpha: float = 0.3` (0.05–1.0; 1.0 = no smoothing), `dark_hysteresis: float = 8.0` (≥0; once dark, stay dark until smoothed luminance > `dark_threshold + dark_hysteresis`), `gamma_space: Literal["bgr","lab_l"] = "lab_l"`, `denoise: bool = True`, `dehaze: bool = True`, `apply_to: Literal["both","detector_only"] = "both"`. Legacy behaviour = `luminance_stat: mean`, `luminance_ema_alpha: 1.0`, `dark_hysteresis: 0`, `gamma_space: bgr`, `denoise: false`, `dehaze: false` (used by Task 5 as the baseline).
- `AdaptiveEnhancer(..., luminance_stat, ema_alpha, dark_hysteresis, gamma_space, denoise, dehaze, roi_norm)`; `enhance(frame, quality: FrameQuality | None = None) -> EnhancementResult` (same fields; `luminance` stays the raw instantaneous value); `reset() -> None` clears EMA/dark state (called by runner on source switch and `_reset_tracking_state_locked`). `ClaheGammaEnhancer(gamma, clahe_clip_limit, gamma_space="lab_l")`.
- `dehaze_dcp(frame: np.ndarray, omega: float = 0.9, t0: float = 0.25, patch: int = 15) -> np.ndarray`: dark channel and transmission at 1/4 resolution, refined by a self-written guided filter built on `cv2.boxFilter` (no opencv-contrib), returns BGR uint8 same shape.
- Order inside `enhance` when not `off` and (dark or quality flags): low light → CLAHE+gamma; `haze` condition (`quality.haze_score > cfg.quality.haze_above`) and `dehaze` → `dehaze_dcp` first; `quality.noise_sigma > noisy_above_sigma` and `denoise` → `cv2.bilateralFilter(frame, 5, 30, 30)` last. `mode_used` reports the primary step (`"clahe_gamma"`, `"dehaze"`, …, `"passthrough"`). `zero_dce` keeps its current behaviour; docstring states it is a fixed tone curve unless real weights are loaded, and `load_state_dict` uses `strict=True` when `weights_path` exists.
- Runner: when `apply_to == "detector_only"`, demographics gets the raw frame instead of the enhanced one.

- [ ] **Step 1: Write failing tests**
  - `test_dark_state_has_hysteresis`: luminances `[70,78,72,80,74]` fed via synthetic uniform frames (HSV V set accordingly) with `dark_threshold=75, dark_hysteresis=8, ema_alpha=1.0` → `is_low_light` is True for all five (does not flip back until >83); legacy params flip.
  - `test_ema_smooths_single_bright_flash`: dark sequence with one bright frame and `ema_alpha=0.3` → stays low-light.
  - `test_median_roi_ignores_bright_sign`: frame dark everywhere except a bright 15% corner outside the ROI/with median stat → `is_low_light` True while mean-stat reports not dark.
  - `test_lab_gamma_preserves_hue_better_than_bgr`: coloured dark frame (skin-tone-like BGR) → mean chroma (a,b) drift in LAB after `lab_l` ≤ drift after `bgr`.
  - `test_reset_clears_state`.
  - `test_dehaze_increases_contrast_and_lowers_haze_score`: synthesize haze `I = J*t + A*(1-t)` with t=0.5, A=230 on a textured J → output `std` higher than hazy input and `assess_frame(...).haze_score` lower.
  - `test_denoise_only_when_noisy`: with `quality.noise_sigma` below threshold output equals the non-denoised result.
  - `test_detector_only_passes_raw_frame_to_demographics`: fake demographics records the frame it received.
  - Existing enhancement tests pass unchanged.
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement** per interfaces. Time budget: enhancement + quality ≤ 15 ms per 720p frame on this machine (measure in Task 5; if exceeded, run `assess_frame` every 3rd frame and reuse).
- [ ] **Step 4: Run full suite; expect PASS**

### Task 5: Harsh-condition evaluation harness

**Files:**
- Create: `src/eval/__init__.py`, `src/eval/degradations.py`, `scripts/eval_harsh.py`, `tests/test_eval_degradations.py`, `tests/test_privacy_invariants.py`
- Modify: `.gitignore` (`reports/`)

**Interfaces:**
- Produces in `degradations.py`: pure functions `(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray` registered in `DEGRADATIONS: dict[str, Callable]`: `dark` (×0.15), `very_dark` (×0.05), `noisy_dark` (×0.15 + Gaussian σ=10), `motion_blur` (15 px horizontal kernel), `jpeg_low` (quality 15), `grayscale` (gray replicated to 3 channels), `haze` (t=0.5, A=230), `glare` (bright elliptical blob + clipped region), `sodium_cast` (BGR gains 0.5/0.8/1.2 then ×0.4). Same input + same seed → identical output; output dtype/shape equal to input.
- `scripts/eval_harsh.py --video PATH [--max-frames 300] [--configs legacy,improved] [--out reports]`: for every (degradation × enhancer config) run `AdaptiveEnhancer` (legacy vs the new defaults from Task 4) + the real `PersonFaceTracker` on the frames, with a fixed RNG seed. Writes `reports/harsh_<UTC timestamp>.json` and `.md` containing, per cell: mean person count, **count retention vs the clean baseline of the same video** (no ground truth exists; say so in the report header), mean enhancer+quality ms/frame, end-to-end FPS, and share of frames per `health` state. Report marks cells with FPS < 15 as below the floor. Output contains only aggregates (privacy invariant); no frames or crops are written.
- `tests/test_privacy_invariants.py`: (a) no module under `src/pipeline`, `src/api`, `src/ads`, `src/storage` imports `src.eval` (scan source text); (b) the field names of `TelemetryPayload`, `RollupRecord` and the `rollups` table columns contain none of `race, ethnic, skin, embedding, face_crop`; (c) tracker config never enables ReID (`with_reid` absent or false in the loaded tracker args).

- [ ] **Step 1: Write failing tests**
  - `test_each_degradation_preserves_shape_and_dtype`, `test_degradations_are_deterministic_for_seed`.
  - `test_dark_degradation_lowers_luminance`, `test_grayscale_degradation_has_zero_channel_spread`, `test_haze_degradation_raises_dark_channel`.
  - The three privacy-invariant tests above.
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement** degradations (cv2/numpy only; no imgaug) and the script.
- [ ] **Step 4: Run full suite; expect PASS**
- [ ] **Step 5: Run the script once** on a real test video (user's own file under `data/uploads/` or `sample_videos/`), read the markdown report and record in the final summary: which degradations lose the most people, whether `improved` beats `legacy`, and FPS vs the 15 floor. Use the result to retune `track_high_thresh/new_track_thresh` defaults only if the report shows a clear win; otherwise leave defaults.

### Task 6: Vietnam regional profile, catalog from YAML, Vietnamese UI

**Files:**
- Create: `configs/regions/vn.yaml`, `configs/ads_vn.yaml`, `web/i18n.js`
- Modify: `src/config.py` (`load_config`, `AdsConfig`, new `UIConfig`), `main.py` (`--region`), `src/ads/catalog.py`, `src/ads/engine.py`, `src/pipeline/runner.py`, `src/api/schemas.py` (`RuntimeConfigView.language`), `web/index.html`, `web/app.js`
- Test: `tests/test_config.py`, `tests/test_ads_and_storage.py`, `tests/test_e2e_smoke.py`, `tests/test_api.py`

**Interfaces:**
- `load_config(path="configs/default.yaml", region: str | None = None) -> AppConfig`: when `region` is set, deep-merges `configs/regions/<region>.yaml` over the base YAML (region wins); missing region file → `FileNotFoundError` naming the path. `main.py --region vn`.
- `configs/regions/vn.yaml` sets `demographics.age_bounds: [16, 18, 31, 60]` (child <16, senior ≥60; legal basis to be confirmed by the user), `ads.catalog_path: configs/ads_vn.yaml`, `ads.family_adult_buckets: [young_adult, adult, senior]`, `ui.language: vi`. Only `vn` ships; other regions are just more YAML files.
- `AdsConfig` additions: `catalog_path: str | None = None`, `family_adult_buckets: list[str] = ["young_adult","adult"]`, `minor_safety_margin_years: float = 5.0`. `UIConfig.language: Literal["en","vi"] = "en"`.
- `AdItem` gains `min_audience_age: int | None = None`. `load_catalog(path: str) -> list[AdItem]` (YAML list with the existing `AdItem` fields; raises `ValueError` if `default_ambient` is missing). `configs/ads_vn.yaml` reuses the existing `/assets/ads/*.svg` with Vietnamese titles/taglines and no restricted item (mechanism only; user can add one).
- `AdDecisionEngine(..., family_adult_buckets=("young_adult","adult"), minor_safety_margin_years=5.0)`: `_map_segment` becomes an instance method using `family_adult_buckets`; after choosing a candidate, if `candidate.min_audience_age` is set and any observed person in the window has `age_bucket != "unknown"` and `age < min_audience_age + margin`, candidate = default ad with reason suffix `" (age-restricted ad suppressed)"`.
- `web/i18n.js`: `window.I18N = {en: {...}, vi: {...}}`, `t(key)`; Vietnamese labels for buckets (Trẻ em, Thiếu niên, Thanh niên, Trung niên, Người cao tuổi), gender (Nam, Nữ, Không xác định), health states, and the dashboard strings in `index.html`. `app.js` reads `language` from `/api/config`; bucket/gender key lists include `"unknown"`.

- [ ] **Step 1: Write failing tests**
  - `test_load_config_merges_region_profile`: `load_config(region="vn").demographics.age_bounds == (16,18,31,60)` and `ui.language == "vi"`; unknown region raises `FileNotFoundError`.
  - `test_load_catalog_from_yaml` and `test_load_catalog_requires_default_ambient`.
  - `test_senior_with_child_maps_to_family_with_vn_family_buckets`: engine built with `family_adult_buckets=("young_adult","adult","senior")`.
  - `test_restricted_ad_suppressed_when_minor_in_window` / `test_restricted_ad_allowed_when_all_adults_above_margin` (restricted catalog item, ages 20 vs 25 with `min_audience_age=18`, margin 5).
  - `test_ui_serves_i18n_and_vietnamese_labels`: GET `/static/i18n.js` returns 200 and contains "Người cao tuổi"; `/api/config` returns `language`.
  - Existing `test_ui_serves_dual_view_html` still passes.
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement.** Dashboard check by hand: start the app with `--region vn` on a test video and confirm Vietnamese strings and the "Không xác định" bar render (use the built-in browser; read the page text).
- [ ] **Step 4: Run full suite; expect PASS**

### Task 7: Offline demographic fairness report (optional, needs a dataset on disk)

**Files:**
- Create: `src/eval/metrics.py`, `scripts/eval_demographics.py`, `tests/test_eval_metrics.py`

**Interfaces:**
- `src/eval/metrics.py`: `bin_accuracy(pred_ages, true_bins) -> float`, `gender_accuracy(pred, true) -> float`, `group_metrics(records: list[dict], group_key: str) -> dict[str, dict[str, float]]` returning per-group `n`, `gender_acc`, `bin_acc`, and `bootstrap_ci(values, n_boot=1000, seed=0) -> tuple[float,float]`.
- `scripts/eval_demographics.py --data-root PATH --csv fairface_label_val.csv [--limit N]`: reads FairFace-style CSV (columns `file, age, gender, race`; age is a bin string like `20-29`), runs `MiVOLOBackend.predict_batch` face-only (image as face crop; body = same crop), prints and writes aggregate JSON/MD to `reports/` (per `race` group: n, gender accuracy, age-bin accuracy, 95% CI, and the max-min gap). Group labels come only from the dataset CSV, never from a model. Images stay in RAM; nothing but aggregates is written. Header states the limits: face-only path, body-only path (helmets/masks) is not measured; Southeast Asian is the closest FairFace proxy for Vietnam.

- [ ] **Step 1: Write failing tests** using synthetic records: `test_bin_accuracy_maps_age_to_fairface_bins` (age 24.0 vs `"20-29"` correct, vs `"30-39"` wrong; `"70+"` handled), `test_group_metrics_splits_by_group`, `test_bootstrap_ci_is_seeded_and_brackets_mean`.
- [ ] **Step 2: Run; expect FAIL**
- [ ] **Step 3: Implement** metrics + script.
- [ ] **Step 4: Run full suite; expect PASS** (the script itself is not run in CI; run it only if the user has the dataset).

### Task 8: Docs and final verification

**Files:**
- Modify: `CLAUDE.md`, `docs/superpowers/specs/2026-11-29-lowlight-dooh-people-analytics-design.md`

- [ ] **Step 1:** Update `CLAUDE.md`: new modules (`quality.py`, `dehaze.py`, `src/eval`, `scripts/`), new config sections (`quality`, enhancement/demographics/ads additions, `--region`), health/`targeting_mode` telemetry, the rule that runtime code never imports `src/eval`, and the legacy-vs-improved enhancer config recipe.
- [ ] **Step 2:** Spec edits: line 11 add "Law on Personal Data Protection 91/2025/QH15 and Decree 356/2025/ND-CP (cited from in-session research; confirm against the official text)"; add a Goals bullet "Offline fairness/robustness evaluation (inference-only, public datasets, no training)"; note in Non-goals (line 28) and §4 that scope was narrowed on purpose.
- [ ] **Step 3:** Delegate to the `audit` subagent: full `pytest`, plus a diff review for missed callers (`age_to_bucket`, `_BUCKET_BOUNDS`, `decide(`, `process(`, `enhance(`, `TelemetryPayload(`). Expected: all tests pass, no stale callers.
- [ ] **Step 4:** Start the app once (`--region vn` on a test video) and confirm `/api/health`, `/api/stats` and the dashboard load; report anything not verified.
