# Low-Light Smart DOOH & People Analytics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a real-time, privacy-preserving low-light people counting, tracking, and demographic analytics system that drives a dual-view Smart DOOH Digital Signage & Operator Dashboard application.

**Architecture:** A 5-layer Python pipeline reads frames purely into RAM, applies adaptive low-light enhancement (`CLAHE+Gamma` or `Zero-DCE`) when frame luminance drops below threshold, runs `YOLOv8` person+face detection with `ByteTrack` tracking and face-to-body pairing, executes periodic batched `MiVOLO v2` (FP16) age/gender estimation with majority voting, and feeds weighted attention/demographic metrics into an ad recommendation engine with cooldown/hysteresis while persisting only anonymized time-bucketed rollups to SQLite. A FastAPI + WebSocket backend serves an MJPEG privacy-blurred preview and a Vanilla HTML/JS/CSS dual-view UI (Smart Billboard + Operator Dashboard).

**Tech Stack:** Python 3.13, PyTorch (CUDA for RTX 4060 Laptop 8 GB VRAM), Ultralytics (`YOLOv8` + `ByteTrack`), Hugging Face `transformers` (`iitolstykh/mivolo_v2`), OpenCV, FastAPI, Uvicorn, WebSockets, SQLite, Vanilla HTML/CSS/JS, Pytest.

**Spec:** [2026-11-29-lowlight-dooh-people-analytics-design.md](file:///d:/KHTN/Year_3/Period%201/Count_People/docs/superpowers/specs/2026-11-29-lowlight-dooh-people-analytics-design.md)

## Global Constraints

- Target environment: Windows, Python `3.13.14`, `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM); combined models must fit within ~3–4 GB VRAM (FP16 on CUDA, with CPU fallback).
- Zero-Storage Privacy-by-Design: video frames and face/body crops exist only in volatile RAM; never write raw frames, cropped faces, or `face_embedding` vectors to disk or database.
- `privacy_blur` defaults to `True` on the dashboard preview stream (blurring detected `face_box`, or top 35% of `person` box when face is missed).
- Demographic inference (`MiVOLO v2`) must run periodically/asynchronously rather than synchronously on every frame per ID.
- Ephemeral `track_id` state must be purged from RAM after `lost_ttl_sec` (default `3.0s`) with no per-person history persisted.
- Ad Decision Engine must enforce `min_display_sec` (default `12.0s`) cooldown and `switch_margin` (`1.2x`) hysteresis.
- Input flexibility: must support live webcam (`source=0`) and local video files (`source="path/to/video.mp4"`), plus optional `demo_darken_factor` for daytime dark-room testing.

## Review Focus

- **Unreadable webcam or missing/corrupt video file:** `FrameSource` must raise a typed `FrameSourceError` (and API config validation must return HTTP `422` for nonexistent paths) rather than crashing the background pipeline with `NoneType` OpenCV frame errors.
- **Zero-area or out-of-bounds bounding boxes:** Bounding boxes near frame edges or tiny false positives must be clamped to `[0, W]` / `[0, H]` and skipped below `min_crop_px` before reaching `MiVOLO` preprocessing so empty tensors never occur.
- **Person detected without a face (back-view, dark silhouette, mask):** `pair_faces_to_persons` sets `face_box=None`, `DemographicEstimator` runs `MiVOLO` with a blank face fallback tensor without raising, and `PrivacyGuard` still blurs the upper 35% head region of the `person` box.
- **Invalid runtime configuration updates via `/api/config`:** Out-of-range thresholds (e.g., negative `min_display_sec`, `dark_threshold > 255`, unknown `enhancer_mode`) or invalid video source paths must return HTTP `422` and leave running config intact.
- **Flickering crowd / transient passersby:** `AdDecisionEngine` weights engaged viewers higher than brief passersby, respects `min_display_sec` cooldown and `1.2x` switch margin, and `EngagementTracker` purges lost IDs cleanly after `lost_ttl_sec`.

---

## File Structure

- `requirements.txt`, `.gitignore`, `configs/default.yaml` — Dependencies, repo ignores, default pipeline/ad/privacy configuration.
- `src/config.py` — Typed Pydantic configuration (`AppConfig`) and `load_config` / `save_runtime_patch`.
- `src/pipeline/ingestion.py` — `FrameSource` (webcam/video capture in RAM) and `apply_demo_darkener`.
- `src/pipeline/enhancement.py` — Luminance calculation, `ClaheGammaEnhancer`, lightweight `ZeroDCE` enhancer, and `AdaptiveEnhancer`.
- `src/pipeline/detector_tracker.py` — `TrackedPerson`, `pair_faces_to_persons`, and `PersonFaceTracker` (Ultralytics `YOLOv8` + `ByteTrack`).
- `src/pipeline/engagement.py` — `EngagementTracker` (ROI dwell time, attention tracking, virtual line-crossing, TTL memory purge).
- `src/pipeline/privacy.py` — `PrivacyGuard` (face blur + upper-35% head fallback blur).
- `src/pipeline/demographics.py` — `DemographicEstimator` (periodic batched `MiVOLO v2` inference, safe crop clamping, body-only fallback, median age + majority vote gender, immediate crop release).
- `src/ads/catalog.py` — Built-in ad catalog and segment-to-ad mapping.
- `src/ads/engine.py` — `AdDecisionEngine` (sliding window, attention/dwell weighting, cooldown, hysteresis).
- `src/storage/db.py` — `AnalyticsDB` (SQLite schema and anonymized rollup persistence).
- `src/pipeline/runner.py` — `AnalyticsPipeline` background orchestrator connecting all pipeline layers + periodic DB flush.
- `src/api/schemas.py`, `src/api/app.py`, `main.py` — FastAPI REST/MJPEG/WebSocket endpoints and CLI launcher.
- `web/index.html`, `web/styles.css`, `web/app.js`, `assets/ads/*.svg` — Dual-view Smart Billboard + Operator Dashboard UI and sample ad assets.
- `tests/` — Unit, integration, privacy, API, and end-to-end smoke tests.

---

### Task 1: Project Scaffolding, Git Setup, CUDA Environment & Config Loader

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `configs/default.yaml`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `AppConfig` (Pydantic v2 `BaseModel` with nested `InputConfig`, `EnhancementConfig`, `DetectorConfig`, `DemographicsConfig`, `EngagementConfig`, `AdsConfig`, `PrivacyConfig`, `StorageConfig`)
  - `load_config(path: Path | str = "configs/default.yaml") -> AppConfig`

- [ ] **Step 1: Initialize git repo, create `.gitignore`, `requirements.txt`, and local `.venv` with CUDA PyTorch**

Create `.gitignore` (ignoring `.venv/`, `__pycache__/`, `data/*.db`, `models/*.pt`, `.pytest_cache/`) and `requirements.txt` pinning `ultralytics`, `transformers`, `accelerate`, `huggingface_hub`, `fastapi`, `uvicorn[standard]`, `websockets`, `opencv-python`, `pyyaml`, `pydantic`, `pytest`, `httpx`, `pillow`, `numpy`. Create `.venv` and install CUDA PyTorch (`cu124`/`cu126` compatible with Python 3.13) + `requirements.txt`.

Run:
```powershell
git init
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -c "import torch; assert torch.cuda.is_available(), 'CUDA missing'"
```
Expected: `cuda` available on RTX 4060 Laptop GPU, `pytest` importable in `.venv`.

- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from pathlib import Path
import pytest
from pydantic import ValidationError
from src.config import AppConfig, load_config

def test_load_default_config():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.privacy.privacy_blur is True
    assert cfg.ads.min_display_sec == 12.0
    assert cfg.ads.switch_margin == 1.2
    assert cfg.engagement.lost_ttl_sec == 3.0

def test_config_rejects_invalid_thresholds():
    with pytest.raises(ValidationError):
        AppConfig(enhancement={"dark_threshold": 300})
    with pytest.raises(ValidationError):
        AppConfig(ads={"min_display_sec": -1.0})
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.\.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 4: Implement `configs/default.yaml` and `src/config.py`**

Implement `AppConfig` and `load_config(path: Path | str = "configs/default.yaml") -> AppConfig` in `src/config.py` with field bounds (`dark_threshold` in `[0, 255]`, `demo_darken_factor` in `[0.1, 1.0]`, `min_display_sec >= 0`, `switch_margin >= 1.0`, `lost_ttl_sec > 0`, `enhancer_mode` literal `"auto" | "clahe_gamma" | "zero_dce" | "off"`). Include defaults matching the spec (`source: 0`, `privacy_blur: true`, `min_display_sec: 12.0`, `switch_margin: 1.2`, `lost_ttl_sec: 3.0`, `db_path: "data/analytics.db"`).

- [ ] **Step 5: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: PASS (2 passed)

```bash
git add .gitignore requirements.txt configs/default.yaml src/__init__.py src/config.py tests/test_config.py
git commit -m "chore: scaffold project, CUDA venv config, and typed AppConfig"
```

---

### Task 2: Ingestion & Adaptive Low-Light Enhancement

**Files:**
- Create: `src/pipeline/__init__.py`
- Create: `src/pipeline/ingestion.py`
- Create: `src/pipeline/enhancement.py`
- Test: `tests/test_enhancement.py`

**Interfaces:**
- Consumes: `InputConfig`, `EnhancementConfig` from `src/config.py`
- Produces:
  - `FrameSourceError(RuntimeError)`
  - `FrameSource(source: int | str, demo_darken_factor: float = 1.0)` with `.read() -> np.ndarray | None`, `.release() -> None`, context manager support
  - `apply_demo_darkener(frame: np.ndarray, factor: float) -> np.ndarray`
  - `EnhancementResult(frame: np.ndarray, luminance: float, is_low_light: bool, mode_used: str)`
  - `compute_luminance(frame: np.ndarray) -> float`
  - `AdaptiveEnhancer(mode: str = "auto", dark_threshold: float = 75.0, device: str = "cpu")` with `.enhance(frame: np.ndarray) -> EnhancementResult`

- [ ] **Step 1: Write the failing tests in `tests/test_enhancement.py`**

```python
import numpy as np
import pytest
from src.pipeline.ingestion import FrameSource, FrameSourceError, apply_demo_darkener
from src.pipeline.enhancement import AdaptiveEnhancer, compute_luminance

def test_bright_frame_skips_enhancement():
    bright = np.full((120, 160, 3), 180, dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="auto", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(bright)
    assert res.is_low_light is False
    assert res.mode_used == "passthrough"
    assert res.luminance > 150.0

def test_dark_frame_triggers_clahe_gamma_and_brightens():
    dark = np.random.default_rng(42).integers(5, 35, size=(120, 160, 3), dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="clahe_gamma", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(dark)
    assert res.is_low_light is True
    assert res.mode_used == "clahe_gamma"
    assert compute_luminance(res.frame) > res.luminance

def test_zero_dce_enhances_dark_frame():
    dark = np.full((128, 128, 3), 20, dtype=np.uint8)
    enhancer = AdaptiveEnhancer(mode="zero_dce", dark_threshold=75.0, device="cpu")
    res = enhancer.enhance(dark)
    assert res.is_low_light is True
    assert res.mode_used == "zero_dce"
    assert res.frame.shape == dark.shape
    assert res.frame.dtype == np.uint8

def test_demo_darkener_reduces_luminance():
    bright = np.full((64, 64, 3), 200, dtype=np.uint8)
    dimmed = apply_demo_darkener(bright, factor=0.25)
    assert compute_luminance(dimmed) < 75.0

def test_missing_video_source_raises_typed_error():
    with pytest.raises(FrameSourceError):
        FrameSource(source="nonexistent_file_12345.mp4")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python -m pytest tests/test_enhancement.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline/ingestion.py` and `src/pipeline/enhancement.py`**

- In `ingestion.py`: `FrameSource` validates string paths exist (or `isinstance(source, int)` for webcam) and verifies `cv2.VideoCapture.isOpened()`, raising `FrameSourceError` otherwise; applies `apply_demo_darkener` (HSV V-channel / linear scaling) when `demo_darken_factor < 1.0`.
- In `enhancement.py`: `compute_luminance` computes mean HSV `V` channel; `ClaheGammaEnhancer` applies gamma lift + LAB L-channel CLAHE; `ZeroDCENet` implements the lightweight 7-layer symmetric conv curve network (8 iterations of `x + r*x*(1-x)`), initialized deterministically or loaded from optional checkpoint so it works even offline without crash; `AdaptiveEnhancer` skips enhancement (`mode_used="passthrough"`) when `mode == "off"` or `luminance >= dark_threshold` (unless forced).

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_enhancement.py -v`
Expected: PASS (5 passed)

```bash
git add src/pipeline/__init__.py src/pipeline/ingestion.py src/pipeline/enhancement.py tests/test_enhancement.py
git commit -m "feat: add RAM-only FrameSource, demo darkener, and adaptive low-light enhancer"
```

---

### Task 3: Detection, ByteTrack Tracking & Face-to-Body Pairing

**Files:**
- Create: `src/pipeline/detector_tracker.py`
- Test: `tests/test_detector_tracker.py`

**Interfaces:**
- Consumes: `DetectorConfig` from `src/config.py`
- Produces:
  - `Box = tuple[int, int, int, int]` (`x1, y1, x2, y2`)
  - `TrackedPerson(track_id: int, body_box: Box, body_conf: float, face_box: Box | None, face_conf: float | None)`
  - `clamp_box(box: tuple[float, float, float, float], width: int, height: int) -> Box | None` (returns `None` if clipped area has `w <= 0` or `h <= 0`)
  - `pair_faces_to_persons(persons: list[dict], faces: list[tuple[Box, float]], ioa_threshold: float = 0.6) -> list[TrackedPerson]`
  - `PersonFaceTracker(weights: str, device: str, conf_thresh: float, tracker_cfg: str = "bytetrack.yaml", backend=None)` with `.update(frame: np.ndarray) -> list[TrackedPerson]`

- [ ] **Step 1: Write the failing tests in `tests/test_detector_tracker.py`**

```python
import numpy as np
from src.pipeline.detector_tracker import clamp_box, pair_faces_to_persons, PersonFaceTracker

def test_clamp_box_clips_and_drops_empty():
    assert clamp_box((-10, -5, 50, 80), width=100, height=100) == (0, 0, 50, 80)
    assert clamp_box((110, 10, 150, 50), width=100, height=100) is None
    assert clamp_box((20, 20, 20, 50), width=100, height=100) is None

def test_pair_faces_to_persons_matches_containment_and_handles_missing_face():
    persons = [
        {"track_id": 1, "body_box": (10, 10, 110, 310), "body_conf": 0.9},
        {"track_id": 2, "body_box": (200, 10, 300, 310), "body_conf": 0.85},
    ]
    faces = [((40, 20, 80, 70), 0.95)]
    paired = pair_faces_to_persons(persons, faces, ioa_threshold=0.6)
    by_id = {p.track_id: p for p in paired}
    assert by_id[1].face_box == (40, 20, 80, 70)
    assert by_id[2].face_box is None

def test_tracker_wrapper_uses_injected_backend():
    class FakeBackend:
        def track(self, frame):
            return (
                [{"track_id": 7, "body_box": (5, 5, 60, 180), "body_conf": 0.8}],
                [((20, 10, 45, 40), 0.9)],
            )
    tracker = PersonFaceTracker(weights="unused", device="cpu", conf_thresh=0.2, backend=FakeBackend())
    res = tracker.update(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(res) == 1
    assert res[0].track_id == 7
    assert res[0].face_box == (20, 10, 45, 40)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python -m pytest tests/test_detector_tracker.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline/detector_tracker.py`**

Implement `clamp_box`, `pair_faces_to_persons` (computing Intersection over Face Area `IoA = inter_area / face_area`, greedy highest-IoA unique assignment so one face cannot attach to two persons), and `PersonFaceTracker` with default Ultralytics backend loading `yolov8x_person_face.pt` (auto-downloading from Hugging Face `iitolstykh/mivolo_v2` / `WildChlamydia` or falling back to `yolov8s.pt` if configured), running `model.track(..., tracker=tracker_cfg, persist=True, classes=None, conf=conf_thresh, verbose=False)` and extracting tracked `person` boxes + all detected `face` boxes cleanly.

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_detector_tracker.py -v`
Expected: PASS (3 passed)

```bash
git add src/pipeline/detector_tracker.py tests/test_detector_tracker.py
git commit -m "feat: add YOLOv8+ByteTrack tracker wrapper and face-to-body IoA pairing"
```

---

### Task 4: Engagement Tracking, Counting & Privacy Guard

**Files:**
- Create: `src/pipeline/engagement.py`
- Create: `src/pipeline/privacy.py`
- Test: `tests/test_engagement_privacy.py`

**Interfaces:**
- Consumes: `TrackedPerson` from `src/pipeline/detector_tracker.py`, `EngagementConfig` and `PrivacyConfig` from `src/config.py`
- Produces:
  - `TrackEngagement(track_id: int, first_seen_ts: float, last_seen_ts: float, roi_dwell_sec: float, attention: bool, attention_sec: float, in_roi: bool)`
  - `EngagementSummary(active_count: int, unique_visitors_total: int, avg_dwell_sec: float, attention_rate: float, in_count: int, out_count: int, tracks: dict[int, TrackEngagement])`
  - `EngagementTracker(roi_norm: tuple[float, float, float, float], lost_ttl_sec: float = 3.0, line_y_norm: float | None = None)` with `.update(tracks: list[TrackedPerson], frame_shape: tuple[int, int], now_ts: float) -> EngagementSummary` and `.expired_ids() -> list[int]`
  - `PrivacyGuard(privacy_blur: bool = True, blur_kernel: int = 51)` with `.apply(frame: np.ndarray, tracks: list[TrackedPerson]) -> np.ndarray`

- [ ] **Step 1: Write the failing tests in `tests/test_engagement_privacy.py`**

```python
import numpy as np
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.engagement import EngagementTracker
from src.pipeline.privacy import PrivacyGuard

def test_engagement_accumulates_dwell_attention_and_expires_after_ttl():
    tracker = EngagementTracker(roi_norm=(0.0, 0.0, 1.0, 1.0), lost_ttl_sec=3.0)
    p1 = TrackedPerson(track_id=1, body_box=(20, 20, 100, 200), body_conf=0.9, face_box=(40, 25, 70, 60), face_conf=0.9)
    s0 = tracker.update([p1], frame_shape=(240, 320), now_ts=10.0)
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
    p_top = TrackedPerson(1, (40, 20, 80, 80), 0.9, None, None)    # center_y = 50 (< 100)
    p_bot = TrackedPerson(1, (40, 120, 80, 180), 0.9, None, None)  # center_y = 150 (> 100)
    tracker.update([p_top], frame_shape=(200, 200), now_ts=1.0)
    s = tracker.update([p_bot], frame_shape=(200, 200), now_ts=2.0)
    assert s.in_count == 1
    assert s.out_count == 0

def test_privacy_guard_blurs_face_and_upper_body_fallback():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[20:60, 40:80] = 255  # bright pattern inside upper body/face
    p_no_face = TrackedPerson(1, (20, 10, 100, 190), 0.9, None, None)
    guard = PrivacyGuard(privacy_blur=True, blur_kernel=31)
    out = guard.apply(frame, [p_no_face])
    assert out.shape == frame.shape
    assert not np.array_equal(out[20:60, 40:80], frame[20:60, 40:80])
    assert np.array_equal(out[120:180, 120:180], frame[120:180, 120:180])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python -m pytest tests/test_engagement_privacy.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline/engagement.py` and `src/pipeline/privacy.py`**

- `EngagementTracker` tracks per-ID timestamps, clamps delta `dt` between updates, increments `roi_dwell_sec` and `attention_sec` when inside normalized ROI and `face_box is not None` (checking minimum face box width e.g. `>= 16px`), detects virtual line crossing using body center Y sign change, and deletes tracks whose `now_ts - last_seen_ts > lost_ttl_sec`, queuing expired IDs for downstream memory cleanup.
- `PrivacyGuard` copies frame in RAM and applies Gaussian blur to `face_box` when present, or the top 35% of `body_box` when `face_box is None`. When `privacy_blur=False`, returns frame unchanged.

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_engagement_privacy.py -v`
Expected: PASS (3 passed)

```bash
git add src/pipeline/engagement.py src/pipeline/privacy.py tests/test_engagement_privacy.py
git commit -m "feat: add dwell/attention/line-crossing engagement tracker and privacy blur guard"
```

---

### Task 5: Periodic Batched Demographic Estimator (`MiVOLO v2`)

**Files:**
- Create: `src/pipeline/demographics.py`
- Test: `tests/test_demographics.py`

**Interfaces:**
- Consumes: `TrackedPerson` from `src/pipeline/detector_tracker.py`, `DemographicsConfig` from `src/config.py`
- Produces:
  - `age_to_bucket(age: float) -> str` (`"child"` `<13`, `"teen"` `13-17`, `"young_adult"` `18-30`, `"adult"` `31-50`, `"senior"` `51+`)
  - `DemographicEstimate(age: float, age_bucket: str, gender: str, sample_count: int, used_face: bool)`
  - `DemographicEstimator(model_id: str = "iitolstykh/mivolo_v2", device: str = "cuda", infer_interval_frames: int = 15, max_samples_per_id: int = 5, min_crop_px: int = 24, backend=None)` with `.process(frame: np.ndarray, tracks: list[TrackedPerson], frame_idx: int) -> dict[int, DemographicEstimate]` and `.purge_ids(track_ids: list[int]) -> None`

- [ ] **Step 1: Write the failing tests in `tests/test_demographics.py`**

```python
import numpy as np
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.demographics import age_to_bucket, DemographicEstimator

def test_age_to_bucket_mapping():
    assert age_to_bucket(8.0) == "child"
    assert age_to_bucket(15.0) == "teen"
    assert age_to_bucket(24.0) == "young_adult"
    assert age_to_bucket(40.0) == "adult"
    assert age_to_bucket(60.0) == "senior"

def test_periodic_inference_majority_vote_and_body_only_fallback():
    calls = []
    class FakeMiVOLO:
        def predict_batch(self, face_crops, body_crops):
            calls.append((len(face_crops), face_crops[0] is None))
            idx = len(calls)
            # 1st noisy female, 2nd & 3rd male -> majority male
            if idx == 1:
                return [(22.0, "female")]
            return [(26.0, "male")]

    est = DemographicEstimator(infer_interval_frames=10, max_samples_per_id=3, min_crop_px=20, backend=FakeMiVOLO())
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    p_body_only = TrackedPerson(1, (10, 10, 90, 180), 0.9, None, None)
    p_with_face = TrackedPerson(1, (10, 10, 90, 180), 0.9, (30, 15, 65, 55), 0.9)

    est.process(frame, [p_body_only], frame_idx=0)     # runs sample 1 (body-only)
    est.process(frame, [p_body_only], frame_idx=5)     # skipped (not on interval)
    est.process(frame, [p_with_face], frame_idx=6)     # re-triggers because face newly appeared
    res = est.process(frame, [p_with_face], frame_idx=20) # sample 3
    assert len(calls) == 3
    assert calls[0][1] is True   # first call had face_crop=None
    assert res[1].gender == "male"
    assert res[1].age_bucket == "young_adult"

def test_tiny_and_out_of_bounds_crops_skipped_safely():
    class FailIfCalled:
        def predict_batch(self, face_crops, body_crops):
            raise AssertionError("Should not invoke model on tiny crop")
    est = DemographicEstimator(min_crop_px=32, backend=FailIfCalled())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tiny = TrackedPerson(2, (0, 0, 10, 10), 0.9, None, None)
    res = est.process(frame, [tiny], frame_idx=0)
    assert 2 not in res
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python -m pytest tests/test_demographics.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline/demographics.py`**

Implement `age_to_bucket`, `DemographicEstimate`, `MiVOLOBackend` (loading `iitolstykh/mivolo_v2` via `transformers` `AutoConfig` / `AutoImageProcessor` / `AutoModelForImageClassification` in `torch.float16` on CUDA or `float32` on CPU; passing a zero-tensor when `face_crop is None`), and `DemographicEstimator` managing per-ID sampling schedule, safe box clamping & `min_crop_px` checks, median age + majority gender voting, `del` of temporary crops immediately after batch execution, and `purge_ids`.

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_demographics.py -v`
Expected: PASS (3 passed)

```bash
git add src/pipeline/demographics.py tests/test_demographics.py
git commit -m "feat: add periodic batched MiVOLO v2 demographic estimator with body-only fallback"
```

---

### Task 6: Ad Decision Engine & Anonymized SQLite Storage

**Files:**
- Create: `src/ads/__init__.py`
- Create: `src/ads/catalog.py`
- Create: `src/ads/engine.py`
- Create: `src/storage/__init__.py`
- Create: `src/storage/db.py`
- Create: `assets/ads/young_female.svg`
- Create: `assets/ads/young_male.svg`
- Create: `assets/ads/adult_general.svg`
- Create: `assets/ads/family_kids.svg`
- Create: `assets/ads/senior.svg`
- Create: `assets/ads/default_ambient.svg`
- Test: `tests/test_ads_and_storage.py`

**Interfaces:**
- Consumes: `EngagementSummary` from `src/pipeline/engagement.py`, `DemographicEstimate` from `src/pipeline/demographics.py`, `AdsConfig` from `src/config.py`
- Produces:
  - `AdItem(ad_id: str, title: str, segment: str, media_url: str, media_type: str, tagline: str)`
  - `AdDecision(ad: AdItem, reason: str, winning_segment: str, segment_scores: dict[str, float], switched: bool)`
  - `AdDecisionEngine(catalog: list[AdItem], window_sec: float = 5.0, min_display_sec: float = 12.0, switch_margin: float = 1.2)` with `.decide(summary: EngagementSummary, demographics: dict[int, DemographicEstimate], now_ts: float) -> AdDecision`
  - `RollupRecord(timestamp_iso: str, active_count: int, unique_visitors_delta: int, avg_dwell_sec: float, attention_rate: float, age_bucket_counts: dict[str, int], gender_counts: dict[str, int], current_ad_id: str, low_light_ratio: float)`
  - `AnalyticsDB(db_path: Path | str)` with `.insert_rollup(record: RollupRecord) -> None`, `.get_recent_rollups(limit: int = 60) -> list[RollupRecord]`, `.get_totals() -> dict`

- [ ] **Step 1: Write the failing tests in `tests/test_ads_and_storage.py`**

```python
import sqlite3
from src.ads.catalog import default_ad_catalog
from src.ads.engine import AdDecisionEngine
from src.pipeline.demographics import DemographicEstimate
from src.pipeline.engagement import EngagementSummary, TrackEngagement
from src.storage.db import AnalyticsDB, RollupRecord

def test_ad_engine_weights_attention_and_enforces_cooldown_and_hysteresis():
    engine = AdDecisionEngine(default_ad_catalog(), window_sec=5.0, min_display_sec=12.0, switch_margin=1.2)
    # 1 attentive young_female (weight 3.0) vs 1 non-attentive young_male (weight 1.0)
    tracks = {
        1: TrackEngagement(1, 0.0, 4.0, roi_dwell_sec=3.0, attention=True, attention_sec=2.0, in_roi=True),
        2: TrackEngagement(2, 3.0, 4.0, roi_dwell_sec=0.5, attention=False, attention_sec=0.0, in_roi=True),
    }
    demos = {
        1: DemographicEstimate(24.0, "young_adult", "female", 3, True),
        2: DemographicEstimate(25.0, "young_adult", "male", 1, False),
    }
    summary = EngagementSummary(2, 2, 1.75, 0.5, 0, 0, tracks)
    d1 = engine.decide(summary, demos, now_ts=10.0)
    assert d1.ad.segment == "young_female"

    # Flip audience at t=14.0 (within 12s cooldown) -> must NOT switch yet
    demos[1] = DemographicEstimate(25.0, "young_adult", "male", 3, True)
    d2 = engine.decide(summary, demos, now_ts=14.0)
    assert d2.ad.segment == "young_female"
    assert d2.switched is False

    # At t=23.0 (after cooldown) with clear margin -> MUST switch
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\python -m pytest tests/test_ads_and_storage.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/ads/catalog.py`, `src/ads/engine.py`, `src/storage/db.py`, and sample SVG posters in `assets/ads/`**

- Create 6 clean SVG posters in `assets/ads/` (`young_female.svg`, `young_male.svg`, `adult_general.svg`, `family_kids.svg`, `senior.svg`, `default_ambient.svg`) and `default_ad_catalog()` returning `AdItem`s pointing to `/assets/ads/<segment>.svg`.
- In `engine.py`: map `(age_bucket, gender)` to segments (`child` present alongside `adult`/`young_adult` $\rightarrow$ `family_kids`, `senior` $\rightarrow$ `senior`, `young_adult`/`teen` + `female` $\rightarrow$ `young_female`, `young_adult`/`teen` + `male` $\rightarrow$ `young_male`, `adult` $\rightarrow$ `adult_general`), apply `weight = 1.0 * (2.0 if attention else 1.0) * (1.5 if roi_dwell_sec >= 2.0 else 1.0)`, enforce `min_display_sec` and `switch_margin`.
- In `db.py`: create `rollups` table with strictly aggregated columns only, thread-safe connection handling.

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_ads_and_storage.py -v`
Expected: PASS (2 passed)

```bash
git add src/ads src/storage assets/ads tests/test_ads_and_storage.py
git commit -m "feat: add attention-weighted AdDecisionEngine, SVG ad catalog, and anonymized SQLite DB"
```

---

### Task 7: Pipeline Runner, FastAPI Backend & WebSocket/MJPEG API

**Files:**
- Create: `src/pipeline/runner.py`
- Create: `src/api/__init__.py`
- Create: `src/api/schemas.py`
- Create: `src/api/app.py`
- Create: `main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `AppConfig`, `FrameSource`, `AdaptiveEnhancer`, `PersonFaceTracker`, `EngagementTracker`, `DemographicEstimator`, `PrivacyGuard`, `AdDecisionEngine`, `AnalyticsDB`
- Produces:
  - `PipelineSnapshot` (latest blurred JPEG bytes in RAM, `TelemetryPayload` Pydantic model, `ad_history` list)
  - `AnalyticsPipeline(cfg: AppConfig, db: AnalyticsDB, source_factory=None, tracker=None, demographics=None)` with `.start()`, `.stop()`, `.step_once() -> TelemetryPayload`, `.update_config(patch: RuntimeConfigPatch) -> AppConfig`, `.get_snapshot() -> PipelineSnapshot`
  - `create_app(cfg: AppConfig | None = None, pipeline: AnalyticsPipeline | None = None) -> FastAPI`
  - Endpoints:
    - `GET /api/health`
    - `GET /api/stats`
    - `GET /api/ads`
    - `GET /api/config` & `PATCH /api/config` (returns `422` on invalid values or nonexistent video path)
    - `GET /api/stream.mjpeg`
    - `WS /ws/telemetry`

- [ ] **Step 1: Write the failing tests in `tests/test_api.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python -m pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/pipeline/runner.py`, `src/api/schemas.py`, `src/api/app.py`, and `main.py`**

- `AnalyticsPipeline` executes one clean frame step per tick: ingest $\rightarrow$ enhance (when dark) $\rightarrow$ track & pair $\rightarrow$ engagement $\rightarrow$ periodic demographics $\rightarrow$ purge expired IDs $\rightarrow$ ad decision $\rightarrow$ privacy blur & JPEG encode into RAM buffer $\rightarrow$ periodic rollup flush to `AnalyticsDB`, dropping raw frame references at end of tick.
- `create_app` mounts `/assets` and `/` (`web/`), serves REST + MJPEG + `/ws/telemetry` broadcasting live `TelemetryPayload` snapshots, and validates `RuntimeConfigPatch` strictly (HTTP 422 for invalid thresholds/modes/nonexistent string video path).
- `main.py` parses `--config`, `--source`, `--host`, `--port` and starts `uvicorn`.

- [ ] **Step 4: Run tests and commit**

Run: `.\.venv\Scripts\python -m pytest tests/test_api.py -v`
Expected: PASS (1 passed)

```bash
git add src/pipeline/runner.py src/api src/api/schemas.py src/api/app.py main.py tests/test_api.py
git commit -m "feat: add AnalyticsPipeline runner, FastAPI REST/MJPEG/WebSocket backend, and CLI entrypoint"
```

---

### Task 8: Dual-View Web UI & End-to-End Smoke Verification

**Files:**
- Create: `web/index.html`
- Create: `web/styles.css`
- Create: `web/app.js`
- Create: `tests/test_e2e_smoke.py`

**Interfaces:**
- Consumes: `/api/stream.mjpeg`, `/ws/telemetry`, `/api/stats`, `/api/ads`, `/api/config`, `/assets/ads/*`
- Produces: Dual-view web interface (**Smart Billboard** + **Operator Analytics Dashboard**) and end-to-end synthetic dark-video pipeline smoke test.

- [ ] **Step 1: Write the failing end-to-end smoke test in `tests/test_e2e_smoke.py`**

```python
import cv2
import numpy as np
from fastapi.testclient import TestClient
from src.api.app import create_app
from src.config import AppConfig
from src.pipeline.detector_tracker import TrackedPerson
from src.pipeline.runner import AnalyticsPipeline
from src.storage.db import AnalyticsDB

def test_e2e_dark_video_pipeline_writes_zero_images_and_flushes_rollup(tmp_path):
    video_path = tmp_path / "dark_test.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.full((240, 320, 3), 18, dtype=np.uint8))
    writer.release()

    cfg = AppConfig()
    cfg.input.source = str(video_path)
    cfg.storage.db_path = str(tmp_path / "e2e.db")
    cfg.storage.flush_interval_sec = 0.0

    class StubTracker:
        def update(self, frame):
            return [TrackedPerson(1, (80, 20, 180, 220), 0.9, (110, 30, 150, 70), 0.9)]

    class StubDemo:
        def process(self, frame, tracks, frame_idx):
            from src.pipeline.demographics import DemographicEstimate
            return {1: DemographicEstimate(26.0, "young_adult", "female", 1, True)}
        def purge_ids(self, ids):
            pass

    db = AnalyticsDB(cfg.storage.db_path)
    pipeline = AnalyticsPipeline(cfg, db=db, tracker=StubTracker(), demographics=StubDemo())
    telemetry = pipeline.step_once()
    pipeline.flush_rollup(force=True)
    pipeline.stop()

    assert telemetry.is_low_light is True
    assert telemetry.active_count == 1
    assert telemetry.current_ad.segment == "young_female"
    assert len(db.get_recent_rollups()) == 1
    # Verify zero image artifacts saved in tmp_path besides input video
    saved_imgs = list(tmp_path.glob("*.jpg")) + list(tmp_path.glob("*.png"))
    assert saved_imgs == []

def test_ui_serves_dual_view_html():
    app = create_app(start_pipeline=False)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Smart Billboard" in resp.text
    assert "Operator Dashboard" in resp.text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python -m pytest tests/test_e2e_smoke.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `web/index.html`, `web/styles.css`, and `web/app.js`**

Build a crisp dark-themed dual-view UI:
- Top bar switching between **Smart Billboard** (fullscreen-capable ad display with smooth transition, subtle audience-match badge, and fullscreen button) and **Operator Dashboard**.
- Operator Dashboard shows: MJPEG stream (`/api/stream.mjpeg`) with **Privacy Blur** toggle (ON by default), **Demo Darkener** slider, **Enhancer Mode** selector (`auto`, `clahe_gamma`, `zero_dce`, `off`), live KPI cards (`Active Viewers`, `Unique Visitors`, `Avg Dwell Time`, `Attention Rate`, `Frame Luminance & Low-Light Status`), demographic breakdown bars (age buckets + gender), and recent Ad Switch history log via `/ws/telemetry`.

- [ ] **Step 4: Run full test suite & commit**

Run: `.\.venv\Scripts\python -m pytest -v`
Expected: ALL tests PASS

```bash
git add web/ tests/test_e2e_smoke.py
git commit -m "feat: add dual-view Smart Billboard & Operator Dashboard UI and e2e smoke tests"
```

---

## Self-Review Checklist

1. **Spec Coverage:**
   - Adaptive low-light enhancement (`CLAHE+Gamma` + `Zero-DCE` + luminance check + `demo_darken_factor`): Task 2.
   - `YOLOv8` person+face + `ByteTrack` + IoA face-to-body pairing: Task 3.
   - Dwell time, attention, virtual line-crossing, TTL purge: Task 4.
   - Periodic batched `MiVOLO v2` (FP16) + majority voting + crop cleanup + body-only fallback: Task 5.
   - Privacy blur default ON + anonymized SQLite rollups: Tasks 4 & 6.
   - Ad Decision Engine (attention weighting, cooldown, hysteresis, sample catalog): Task 6.
   - FastAPI + WebSocket + MJPEG + runtime config validation + CLI launcher: Task 7.
   - Dual-view UI (Smart Billboard + Operator Dashboard) + e2e smoke test: Task 8.
2. **Type Consistency:** All module interfaces (`AppConfig`, `TrackedPerson`, `EngagementSummary`, `DemographicEstimate`, `AdDecision`, `RollupRecord`, `AnalyticsPipeline`) match across tasks.
3. **Review Focus Coverage:** Unreadable video/webcam (`Task 2`), out-of-bounds/tiny crops (`Task 3` & `Task 5`), missing face (`Task 3`, `Task 4`, `Task 5`), invalid `/api/config` (`Task 7`), and flickering crowd/TTL purge (`Task 4` & `Task 6`) each have explicit test coverage.
