"""Offline harsh-condition benchmark: legacy vs improved enhancer over synthetic degradations of one video.

Usage (from repo root):
  python scripts/eval_harsh.py --video path/to/clip.mp4 --max-frames 200   (use the project's .venv python)
Writes only aggregates to reports/harsh_<UTC>.json and .md (no frames or crops are saved).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.eval.degradations import DEGRADATIONS  # noqa: E402
from src.eval.harness import build_report, run_cell  # noqa: E402
from src.pipeline.detector_tracker import PersonFaceTracker, UltralyticsTrackerBackend  # noqa: E402
from src.pipeline.enhancement import AdaptiveEnhancer  # noqa: E402


def _read_frames(path: str, max_frames: int, stride: int, width: int) -> list:
    cap = cv2.VideoCapture(path)
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            if f.shape[1] > width:
                f = cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])))
            frames.append(f)
        i += 1
    cap.release()
    if not frames:
        raise SystemExit(f"No frames read from {path}")
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--stride", type=int, default=2, help="keep every Nth frame")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    cfg = load_config(args.config)
    frames = _read_frames(args.video, args.max_frames, args.stride, args.width)
    d, q = cfg.detector, cfg.quality
    backend = UltralyticsTrackerBackend(
        weights=d.weights, fallback_weights=d.fallback_weights, device=d.device, conf_thresh=d.conf_thresh,
        tracker_cfg=d.tracker_cfg, track_buffer=d.track_buffer, track_high_thresh=d.track_high_thresh,
        track_low_thresh=d.track_low_thresh, new_track_thresh=d.new_track_thresh, match_thresh=d.match_thresh,
        imgsz=d.imgsz,
    )
    e = cfg.enhancement
    enhancers = {
        "legacy": lambda: AdaptiveEnhancer(
            mode="auto", dark_threshold=e.dark_threshold, gamma=e.gamma, clahe_clip_limit=e.clahe_clip_limit,
            device=d.device, luminance_stat="mean", ema_alpha=1.0, dark_hysteresis=0.0, gamma_space="bgr",
            denoise=False, dehaze=False,
        ),
        "improved": lambda: AdaptiveEnhancer(
            mode="auto", dark_threshold=e.dark_threshold, gamma=e.gamma, clahe_clip_limit=e.clahe_clip_limit,
            device=d.device, luminance_stat=e.luminance_stat, ema_alpha=e.luminance_ema_alpha,
            dark_hysteresis=e.dark_hysteresis, gamma_space=e.gamma_space, denoise=e.denoise, dehaze=e.dehaze,
            roi_norm=cfg.engagement.roi_norm, noisy_above_sigma=q.noisy_above_sigma,
        ),
    }
    cells = []
    for name, make in enhancers.items():
        for deg_name, fn in [("clean", None), *DEGRADATIONS.items()]:
            # fresh ByteTrack state per cell, shared (expensive) YOLO weights
            backend.byte_tracker = type(backend.byte_tracker)(backend.byte_tracker.args)
            tracker = PersonFaceTracker(backend=backend, track_buffer=d.track_buffer)
            res = run_cell(
                frames, fn, make(), tracker, seed=0, source_fps=cfg.input.target_fps,
                health_cfg=(q.degraded_below, q.unreliable_below, q.unreliable_after_sec),
                roi_norm=cfg.engagement.roi_norm, dark_threshold=e.dark_threshold,
            )
            cells.append({"degradation": deg_name, "config": name, **res})
            print(f"{name:9s} {deg_name:12s} persons={res['mean_persons']:.2f} fps={res['fps']:.1f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"harsh_{stamp}.json").write_text(json.dumps({"video": args.video, "cells": cells}, indent=2), encoding="utf-8")
    (out / f"harsh_{stamp}.md").write_text(build_report(cells, args.video), encoding="utf-8")
    print(f"Wrote {out / f'harsh_{stamp}.md'}")


if __name__ == "__main__":
    main()
