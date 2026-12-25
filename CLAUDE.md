# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Low-Light Smart DOOH & People Analytics (branded "LuminaCount"): a real-time, privacy-preserving people counter and demographic estimator for dark scenes, which drives a targeted digital-signage ad engine. Python + FastAPI backend, vanilla JS web UI. The README is a one-line stub; the real design lives in `docs/superpowers/specs/2026-11-29-lowlight-dooh-people-analytics-design.md` (and a matching plan in `docs/superpowers/plans/`).

## Commands

Windows, Python venv at `.venv` (the venv's Python is what `run_app.bat` uses).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # install deps
.\.venv\Scripts\python.exe main.py                              # serve on http://127.0.0.1:8000
.\.venv\Scripts\python.exe main.py --source 0 --port 8000       # --source: webcam index or video path; also --config, --host
.\run_app.bat                                                   # same, plus auto-opens the browser
.\.venv\Scripts\python.exe -m pytest                            # all tests
.\.venv\Scripts\python.exe -m pytest tests/test_api.py::test_video_control_play_pause_seek_speed_and_loop   # single test
```

No linter/formatter is configured. `main.py` and the API read `configs/`, `web/`, `assets/` and `data/` relative to the **current working directory**, so run from the repo root.

## Architecture

Single process. `main.py` loads `configs/default.yaml` into the pydantic `AppConfig` (`src/config.py`, which holds all validation bounds), then `create_app()` (`src/api/app.py`) builds a FastAPI app around one `AnalyticsPipeline` (`src/pipeline/runner.py`). The pipeline runs on a **daemon background thread**; HTTP/WebSocket handlers only read its latest snapshot or mutate it under locks.

Per-frame flow in `AnalyticsPipeline._process_frame`:
`FrameSource` (webcam/video, optional synthetic darkening) → `AdaptiveEnhancer` (luminance check, CLAHE+gamma or Zero-DCE only when dark) → `PersonFaceTracker` (YOLOv8 person+face, ByteTrack, face-to-body pairing) → `EngagementTracker` (ROI dwell, attention, line-crossing counts, track expiry) → `DemographicEstimator` (MiVOLO v2, run every N frames, per-ID quality-weighted voting, body-only fallback) → `AdDecisionEngine` (sliding-window segment scoring with cooldown and switch-margin hysteresis) → `PrivacyGuard` (blurs faces) → annotated JPEG.

Outputs:
- `GET /api/stream.mjpeg` — blurred, annotated preview.
- `WS /ws/telemetry` — `TelemetryPayload` (`src/api/schemas.py`) every 250 ms.
- `AnalyticsDB` (SQLite, `src/storage/db.py`) — anonymized aggregate rollups flushed every `storage.flush_interval_sec`.
- REST: `/api/stats`, `/api/ads`, `/api/config` (GET/PATCH), `/api/upload-video`, `/api/source/stop`, `/api/video/control`.

`web/` (`index.html`, `app.js`, `styles.css`) is one page with a billboard view and an operator dashboard. It is served at `/`, with static files under `/static` and ad media under `/assets`.

### Things that span files

- **Locking:** the runner has three locks, taken in this order: `_process_lock` (one whole frame, or a seek / source switch / replay that resets tracking), `_source_lock` (the capture handle), `_lock` (telemetry and state). `pause_source` deliberately skips `_process_lock` so Stop is never blocked by a model load: it sets `_paused` first, then releases the source, and an in-flight frame is discarded when it sees `_paused`. Resets go through `_flush_and_reset()` so counted visitors reach the DB first. Source switching, stop, seek and the pipeline loop all go through them, so keep that discipline when adding controls. `update_config` hot-swaps source, enhancer mode, privacy blur and ad cooldown at runtime without restarting.
- **Audience time:** `_tick()` gives the clock used for dwell, health and ad cooldown: one frame of video per processed frame for files (independent of processing speed and pauses), wall time for live sources. Don't mix it with `time.monotonic()`.
- **Counting:** a track is a visitor only after `MIN_VISIT_SEC` (0.5 s) on screen, and a line crossing needs the box centre to leave a dead band of `LINE_MARGIN_NORM` (2% of frame height) (`src/pipeline/engagement.py`).
- **Playback state:** `_paused` is a source stop (camera released). `_playback_paused` is a video-file pause. End-of-stream on a file sets `_playback_paused`, and pressing play afterwards seeks to 0 and resets tracking state (`_reset_tracking_state_locked`).
- **Dependency injection for tests:** `AnalyticsPipeline` takes `source_factory`, `tracker` and `demographics` so tests can fake the heavy models. Models load lazily (`_get_tracker`, `_get_demographics`). Tests use these fakes instead of real weights.
- **Privacy invariant (a core design requirement):** never write raw frames, face crops or embeddings to disk or the DB. Only RAM processing plus aggregate rollups. `test_e2e_smoke.py` asserts that no images are written. Uploaded videos are saved to `data/uploads/active_demo_<random>.<ext>` (git-ignored) as the demo input only; each upload gets a fresh name (rewriting the file the capture has open corrupts frames) and older `active_demo*` files are deleted once the source has switched.
- **Model weights are fetched at runtime:** `models/yolov8x_person_face.pt` is downloaded from Hugging Face (`iitolstykh/YOLO-Face-Person-Detector`) on first run. If that fails it falls back to `yolov8n.pt`, which has no face class. MiVOLO v2 (`iitolstykh/mivolo_v2`) loads with `trust_remote_code=True`.
- **timm compatibility shim:** `src/pipeline/demographics.py` monkey-patches `timm.models` (remaps `remap_checkpoint`, `split_model_name_tag` and the `VOLO.__init__` `pos_drop_rate` argument) so the remote MiVOLO code works. `requirements.txt` pins `timm<1.0.0`. Don't bump timm without re-checking this shim.
- Target hardware per the spec is an RTX 4060 8 GB; models run in FP16 on CUDA and FP32 on CPU (`device: auto`).

### Robustness / Asia-VN additions

- **Quality + health:** `src/pipeline/quality.py` — `assess_frame()` scores each frame (ROI-median luminance, clipping/glare, noise sigma, haze, grayscale/IR) and `HealthMonitor` turns the score into `ok`/`degraded`/`unreliable`. Runner skips demographics below `quality.min_for_demographics`; when `unreliable` and `quality.fallback_on_unreliable`, the ad engine gets `force_default=True` (bypasses cooldown, reason "Low signal quality; default ambient"). Telemetry gained `frame_quality`, `conditions`, `health`, `demographics_active`, `targeting_mode`.
- **Abstention:** the estimator emits `"unknown"` age bucket (high age dispersion) or gender (weak vote share, grayscale frames); the ad engine ignores unknown buckets and maps unknown-gender teens/young adults to `adult_general`. Dashboard shows an "unknown" bar only when present.
- **Enhancer:** `enhancement.*` adds ROI-median luminance with EMA + hysteresis (no flicker), LAB-L gamma, bilateral denoise, dark-channel-prior dehaze (`src/pipeline/dehaze.py`), `apply_to: detector_only`. Legacy behaviour recipe: `luminance_stat: mean`, `luminance_ema_alpha: 1.0`, `dark_hysteresis: 0`, `gamma_space: bgr`, `denoise: false`, `dehaze: false`.
- **Region profiles:** `python main.py --region vn` deep-merges `configs/regions/vn.yaml` over the base config (age bounds `[16,18,31,60]`, Vietnamese ad catalog `configs/ads_vn.yaml`, `ui.language: vi`). Bucket names are fixed; only `demographics.age_bounds` moves. Ads may set `min_audience_age`; they are dropped while the youngest estimated age is below it + `ads.minor_safety_margin_years`. Fail-closed: a viewer with no estimate or an "unknown" one blocks restricted ads, and a restricted ad already on screen is dropped immediately (no cooldown wait). UI strings live in `web/i18n.js` (`tr(key)`, not `t`).
- **Offline evaluation (`src/eval/`, `scripts/`):** `eval_harsh.py` (legacy vs improved enhancer under synthetic degradations) and `eval_demographics.py` (FairFace-style CSV; group labels come only from the dataset). Write aggregates to git-ignored `reports/`. **Runtime code must never import `src.eval`**, and the app never infers ethnicity or skin tone.
- **Crowd / high-res performance:** `detector.imgsz` (default 960; capped at the frame's own size rounded up to 32, so webcams are not upscaled) fixes distant people being missed at YOLO's default 640. `input.max_side` (default 1280, 0 = native) downscales big frames once at the top of `_process_frame`; the runner then sets `px_scale` on `EngagementTracker`/`DemographicEstimator` so their pixel thresholds (`min_face_attention_px`, `min_crop_px`, edge margin) keep their native-resolution meaning. Trade-off: crops for far faces come from the downscaled frame; use `max_side: 0` for full detail at lower FPS.
- **Per-person stage costs in crowds:** MiVOLO costs ~14 ms per call + ~20 ms per person. With `demographics.async_inference` (default true) it runs on a background worker thread inside `DemographicEstimator`: `process()` never waits for the model (estimates lag by one batch), at most one batch is in flight, results from before a `reset()` or for purged ids are dropped (epoch counter), and the runner calls `reset()` on source changes and `close()` on stop. `max_infer_per_frame` is the max people per batch, most urgent first (no estimate yet, then newly visible croppable face, then stalest refresh); default 8 with async on (cap 1 starved crowds: on supervisely-crowd 6/36 people had a gender after 300 frames vs 11-12/36, at ~15-20% lower FPS, 18 -> 15), set it to 1 if async is off. `PrivacyGuard` blurs each face at reduced resolution with the same sigma (~8x cheaper). The first batch also loads the MiVOLO model on the worker, so the first estimates arrive late. A failed model call or load backs off (`failure_backoff_sec` x 2^streak, max 30 s), pushes the failed tracks behind the others, and shows in telemetry as `demographics_error` until a job succeeds.
- **Gender gating:** gender is the weakest output (near chance on small body-only crops in crowds; confidence on clear faces is ~0.99, mean ~0.23 in a crowd). `MiVOLOBackend.predict_batch_conf` returns `(age, gender, confidence)` with confidence = `2*p(chosen class)-1`; `predict_batch` keeps the old two-value API. A sample votes for gender only if confidence >= `demographics.gender_min_confidence` (0.6) and at least `min_gender_samples` (2, clamped to `max_samples_per_id`) samples must vote, otherwise gender is `unknown` while age still uses every sample. Body-only samples (no face crop) need the stricter `gender_body_min_confidence` (0.9): a body can look confidently like the wrong gender. Stored samples are `(age, gender, weight, conf, has_face)`; when trimming to `max_samples_per_id`, voting samples are kept before heavier non-voting ones, and a track still short of votes may take up to `max_samples_per_id` extra samples (`recovery_tries`) instead of being skipped as "not better". Face crops are weighted by size (a 16 px face no longer outweighs a 48 px+ one). Estimator class defaults (0.0 / 1) keep the old behaviour for direct users. Not changed on purpose (mixed measured effect, needs labelled data): `enhancement.apply_to` and how a missing face is encoded for MiVOLO.
- **Per-frame analysis cost:** `assess_frame` works on a <=320 px copy (`quality.downscale_for_analysis`); `compute_luminance` samples every Nth pixel (about 320 per side) instead of resizing, because averaging pixels first lowers the brightest-channel value on noisy frames and makes `dark_threshold` depend on resolution. A full-resolution 720p median cost ~25 ms. When the enhancer returns the very same frame, the runner reuses the raw-frame assessment instead of assessing twice.
- **Haze detection:** `assess_frame` flags `haze` from the 10th-percentile dark channel (`quality.haze_above`, default 0.35; clean clips <= 0.28, hazy >= 0.45), not the mean, so bright clean or grayscale scenes are not dehazed.
- Tracker low-confidence thresholds (`detector.track_high_thresh` etc.) are configurable; revived expired IDs are not re-counted in `unique_visitors_total`.
