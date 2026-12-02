# Design Document: Low-Light Smart DOOH & People Analytics System

**Date:** 2026-11-29  
**Workspace:** `d:\KHTN\Year_3\Period 1\Count_People`  
**Selected Approach:** Phương án A — Real-Time System & Demo Application (Smart Retail / DOOH Audience Analytics under Low-Light Conditions)

---

## 1. Intent and Why

Traditional people-counting and retail demographic systems fail under real-world harsh lighting (dim lobbies, night-time outdoor displays, underground parking, strong backlighting) because standard detectors miss dark silhouettes and face-only age/gender models collapse when faces are noisy, small, or non-frontal. At the same time, deploying raw video analytics in commercial spaces raises strict personal data protection issues (e.g., Vietnam Personal Data Protection Law 2025 / Decree 13, GDPR; also Law on Personal Data Protection 91/2025/QH15 and Decree 356/2025/ND-CP — cited from in-session research; confirm against the official text).

This project builds a **real-time, privacy-preserving people counting and demographic analytics system** optimized for low-light environments, driving a **Smart Digital Signage (DOOH) Ad Engine** that dynamically selects ads suited to the active audience while storing **zero raw frames or biometric identity vectors**.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Low-Light Resilience:** Automatically detect dark/underexposed frames and apply adaptive low-light enhancement (`Zero-DCE` on GPU or fast `CLAHE + Gamma` fallback) before detection/attribute inference.
- **Accurate Counting & Ephemeral Tracking:** Detect persons and faces, track unique visitors across frames via `ByteTrack` (handling low-confidence detections in dim regions), and support both **active ROI occupancy** and **line-crossing counts**.
- **Robust Demographic & Attention Estimation:** Estimate **age group** and **gender** using a dual-input (`face + body`) architecture (`MiVOLO v2` via Hugging Face / `yolov8x_person_face.pt`) so predictions still work when faces are obscured or dark; measure **dwell time** and **attention** (whether a tracked person has a visible forward-facing face toward the display).
- **Dynamic Ad Decision Engine:** Aggregate active viewers over a sliding time window, weight by attention/dwell time, match audience segments (e.g., young male, young female, adult/middle-aged, senior, family/kids) to ad playlists, and enforce a cooldown window to prevent rapid ad flickering.
- **Privacy-by-Design (Zero-Storage Edge Processing):** Process video frames purely in volatile memory (RAM), never persist raw frames/crops or facial identity embeddings (`face_embedding`) to disk, expire `track_id` state promptly upon exit, and default the debug preview stream to **face-blurred** output.
- **Offline fairness/robustness evaluation (inference-only, public datasets, no training):** `scripts/eval_harsh.py` (synthetic degradations) and `scripts/eval_demographics.py` (FairFace-style CSV, dataset-provided group labels only). Never part of the runtime.
- **Dual-View Web Interface:** Provide (1) a **Smart Billboard** screen displaying targeted ads in real time, and (2) an **Operator Analytics Dashboard** showing live masked video preview, active/total counts, dwell time, demographic breakdown charts, and current ad reasoning.

### Non-Goals
- Training custom deep neural networks from scratch or running large-scale academic benchmark sweeps across external datasets (ExDark/RGBT-CC/PA-100K). *(Narrowed on purpose: small inference-only offline evaluation is now in scope, see Goals.)*
- Facial recognition / re-identification across visits or across multiple cameras (no persistent user profiles).
- Multi-camera distributed orchestration or cloud streaming of raw video.
- Hardware thermal/mmWave radar driver integration (system targets standard RGB webcams and pre-recorded video files).

### Anti-Goals
- **Never** save raw customer images, cropped faces, or biometric embeddings to disk or database (even in debug logs).
- **Never** block the main video/tracking loop on synchronous per-frame demographic inference (causing FPS drops below real-time).
- **Never** switch ads chaotically every second when passersby briefly enter the frame.

---

## 3. Environment & Constraints

- **Target Hardware (Verified):** Windows, Python `3.13.14`, `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM).
- **VRAM Budget:** Combined models (`YOLOv8` person+face detector + `MiVOLO v2` in FP16 + optional `Zero-DCE` lightweight CNN) must stay comfortably within ~3–4 GB VRAM so the system runs smoothly at real-time frame rates alongside OS/browser overhead.
- **Input Flexibility:** Must seamlessly accept either a live webcam (`source=0`) or a local video file (`source="path/to/video.mp4"`) via configuration or UI selector, including an optional synthetic low-light darkening filter for daytime demo testing.

---

## 4. Approaches Considered

1. **Approach A — Real-Time System & Demo Application (Selected):**
   - Uses pre-trained SOTA models (`YOLOv8 person+face` + `ByteTrack` + `MiVOLO v2` FP16 + adaptive `CLAHE/Zero-DCE`), orchestrated by a FastAPI backend with WebSockets, SQLite anonymized aggregation, and a dual-view Web UI.
   - *Trade-off:* Focuses on engineering quality, real-time performance, privacy guarantees, and end-to-end DOOH usability rather than novel model training.
2. **Approach B — Research & Benchmark Pipeline:**
   - Focuses on PyTorch training/fine-tuning and ablation benchmarks across ExDark, LLVIP, PA-100K, and FairFace.
   - *Rejected for primary scope:* Better suited for a research-only thesis; slower path to a live interactive demo. *(Scope narrowed on purpose: only inference-only offline evaluation scripts were added; no training or ablation sweeps.)*
3. **Approach C — Thermal / Multi-Modal Sensor System:**
   - Uses RGB-Thermal hardware or datasets.
   - *Rejected:* Requires specialized thermal camera hardware not present for live demo.

---

## 5. System Architecture & Component Design

### 5.1 Directory Structure (Proposed)
```text
Count_People/
├── configs/
│   └── default.yaml            # Thresholds, model IDs, ROI/line coords, ad rules, privacy flags
├── src/
│   ├── pipeline/
│   │   ├── ingestion.py        # Webcam/Video reader (RAM-only frames + optional demo darkener)
│   │   ├── enhancement.py      # Luminance check + CLAHE/Gamma & Zero-DCE enhancement
│   │   ├── detector_tracker.py # YOLOv8 person+face detection + ByteTrack + face-to-body pairing
│   │   ├── demographics.py     # Periodic/async MiVOLO v2 inference + per-ID majority voting
│   │   ├── engagement.py       # Dwell time, line-crossing/ROI count, attention estimation
│   │   └── privacy.py          # Face blurring for debug preview + RAM crop cleanup
│   ├── ads/
│   │   ├── catalog.py          # Ad playlist definitions & audience tag rules
│   │   └── engine.py           # Sliding-window audience scoring + cooldown/hysteresis
│   ├── storage/
│   │   └── db.py               # SQLite anonymized time-bucketed metrics (no PII/images)
│   └── api/
│       ├── app.py              # FastAPI app, REST endpoints, MJPEG/WebSocket streams
│       └── schemas.py          # Pydantic schemas for telemetry & ad events
├── web/
│   ├── index.html              # Dual-view UI (Smart Billboard + Analytics Dashboard)
│   ├── app.js                  # WebSocket client, Chart.js / SVG charts, ad player
│   └── styles.css
├── assets/
│   └── ads/                    # Local sample ad banners/videos mapped by category
├── tests/                      # Unit & integration tests (synthetic frames, ad rules, DB privacy)
└── main.py                     # CLI / server entrypoint
```

### 5.2 Pipeline Data Flow & Module Contracts

1. **Ingestion & Adaptive Low-Light Enhancement (`ingestion.py`, `enhancement.py`):**
   - Reads BGR frame into RAM. Optionally applies a configurable synthetic gamma/brightness reduction (`demo_darken_factor`) so dark-room behavior can be demonstrated even in a lit room.
   - Computes mean luminance $L \in [0, 255]$ (mean of HSV `V` channel or grayscale).
   - If $L < \tau_{\text{dark}}$ (default e.g. `75`), activates enhancement mode (`clahe_gamma` or `zero_dce`) and exposes `is_low_light: bool` + `luminance: float` in telemetry. Enhancement runs only on the detection/inference frame copy in RAM.

2. **Detection, Tracking & Face-to-Body Pairing (`detector_tracker.py`):**
   - Runs `YOLOv8` person+face detector (`yolov8x_person_face.pt` or configurable lighter detector) to obtain `person` boxes and `face` boxes in one pass.
   - Feeds `person` detections into `ByteTrack` (with low `track_thresh` / two-stage association) to produce persistent ephemeral `track_id`s even when low-light confidence fluctuates.
   - Associates each detected `face` box to the best-matching `person` box via Containment / IoA (Intersection over Face Area) > threshold (e.g., `0.6`) so every active `track_id` holds `(body_box, optional face_box)`.

3. **Engagement & Attention (`engagement.py`):**
   - Tracks `first_seen_ts`, `last_seen_ts`, and cumulative `roi_dwell_sec` for each `track_id` inside the configurable display zone (default: full frame or center ROI polygon).
   - Tracks `attention: bool` (whether a face is currently detected within the person box and meets minimum size/frontal confidence) and `attention_sec`.
   - Optionally computes **line-crossing** (`in_count`, `out_count`) when a virtual counting line is configured.
   - Purges `track_id` state from RAM immediately after `lost_ttl_sec` (default `3.0s`) without writing individual tracks to disk.

4. **Demographic Estimation (`demographics.py`):**
   - Runs **MiVOLO v2** (`iitolstykh/mivolo_v2`, FP16 on CUDA) **periodically** rather than every frame:
     - Triggers for a `track_id` upon first appearance (once minimum crop area is met) and then every `N` frames (e.g., `15` frames) up to `max_samples_per_id` (e.g., `5` samples), or when a `face_box` newly becomes available for an ID that previously only had a `body_box`.
     - Batches pending `(face_crop, body_crop)` pairs (passing blank/zero crop or fallback handling when `face_box` is `None`).
     - Aggregates predictions per `track_id` using exponential moving average / median for continuous `age` (mapped to discrete buckets: `child <13`, `teen 13-17`, `young_adult 18-30`, `adult 31-50`, `senior 51+`) and majority voting for `gender` (`male` / `female`).
   - Immediately releases `face_crop` and `body_crop` arrays after inference.

5. **Ad Decision Engine (`ads/engine.py`, `ads/catalog.py`):**
   - Evaluates active tracks within a sliding window (`window_sec`, e.g., `5.0s`).
   - Computes per-track weight: base weight `1.0`, multiplied by `2.0` if the person is actively looking (`attention == True`) and `1.5` if `roi_dwell_sec >= 2.0`.
   - Maps weighted audience distribution to ad categories (e.g., `young_female`, `young_male`, `adult_general`, `family_kids`, `senior`, `default_ambient`).
   - Applies **Hysteresis & Cooldown**:
     - An active ad stays displayed for at least `min_display_sec` (default `12.0s`).
     - Switching to a new ad requires the winning segment's score to exceed the current segment's score by a margin (e.g., `1.2x`), preventing rapid oscillation.

6. **Privacy Guard & Anonymized Storage (`privacy.py`, `storage/db.py`):**
   - **Preview Frame:** When `privacy_blur: true` (default), blurs all detected `face` boxes (or top 35% of `person` boxes if face detector misses) before encoding to JPEG for the dashboard WebSocket/MJPEG stream.
   - **Database (SQLite):** Background flusher writes aggregated rollups every `flush_interval_sec` (e.g., `10s` or `60s`) containing only counts and averages (`timestamp`, `active_count`, `unique_visitors_delta`, `avg_dwell_sec`, `age_bucket_counts_json`, `gender_counts_json`, `current_ad_id`, `low_light_ratio`).

7. **API & Dual-View Web UI (`api/app.py`, `web/`):**
   - **FastAPI** serves static web UI, REST endpoints (`/api/stats`, `/api/ads`, `/api/config` for toggling low-light enhancer, privacy blur, demo darkener, or switching video/webcam source), and WebSocket `/ws/telemetry` pushing real-time counts, active audience summary, and ad switch events.
   - **View 1 — Smart Billboard:** Clean fullscreen-capable ad player (supports local images/MP4 or rich SVG/HTML ad cards out of the box) with an optional subtle status badge showing why that ad was selected.
   - **View 2 — Operator Dashboard:** Live annotated video stream (with privacy blur ON by default), luminance/enhancement indicator, live counters (Active, Total Unique, Avg Dwell, Attention Rate), demographic charts, and ad-switch audit log.

---

## 6. Decisions Made (Sensible Defaults — Open to User Override)

- **UI Stack:** FastAPI + Vanilla HTML/JS/CSS (no heavy Node build step required; single Python command starts everything).
- **Primary Detector:** `yolov8x_person_face.pt` (from MiVOLO ecosystem) with configurable fallback to a lighter YOLO model if needed; `ByteTrack` via Ultralytics/supervision.
- **Database:** Local SQLite (`data/analytics.db`) for zero-setup persistence of anonymized aggregates.
- **Ad Assets:** Built-in rich HTML/CSS/SVG or sample generated poster cards per demographic segment (works immediately without requiring the user to hunt for copyrighted ad videos, while also supporting custom MP4/PNG drop-in).

---

## 7. Left to the Builder

- Exact configuration of model download/cache handling on first run (`huggingface_hub` cache paths and CUDA/CPU auto-fallback).
- Exact tuning of `Zero-DCE` vs `CLAHE+Gamma` latency and default luminance threshold $\tau_{\text{dark}}$.
- Exact visual layout of the dual-view dashboard and ad cards.
- Comprehensive unit tests covering tracker-to-face pairing, majority voting, cooldown/hysteresis ad engine, privacy blurring, and zero-PII database schema.
