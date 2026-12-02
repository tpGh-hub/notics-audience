"""Offline harsh-condition benchmark core: runs enhancer + tracker over degraded frames, aggregates only."""

from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Iterable

import numpy as np

from src.pipeline.quality import HealthMonitor, assess_frame

FPS_FLOOR = 15.0


def run_cell(
    frames: Iterable[np.ndarray],
    degrade: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None,
    enhancer,
    tracker,
    seed: int = 0,
    source_fps: float = 25.0,
    health_cfg: tuple[float, float, float] = (0.6, 0.3, 5.0),
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    dark_threshold: float = 75.0,
) -> dict:
    """Return aggregate metrics for one (degradation x enhancer) cell. No frame is stored."""
    rng = np.random.default_rng(seed)
    enhancer.reset()
    health = HealthMonitor(*health_cfg)
    counts: list[int] = []
    enh_ms: list[float] = []
    states: Counter[str] = Counter()
    t_total = 0.0
    for i, raw in enumerate(frames):
        frame = degrade(raw, rng) if degrade is not None else raw
        t0 = time.perf_counter()
        q = assess_frame(frame, roi_norm, dark_threshold)
        enh = enhancer.enhance(frame, quality=q)
        enh_ms.append((time.perf_counter() - t0) * 1000.0)
        counts.append(len(tracker.update(enh.frame)))
        t_total += time.perf_counter() - t0
        states[health.update(assess_frame(enh.frame, roi_norm, dark_threshold).score, i / source_fps)] += 1
    n = max(1, len(counts))
    return {
        "mean_persons": float(np.mean(counts)) if counts else 0.0,
        "enhance_ms": float(np.mean(enh_ms)) if enh_ms else 0.0,
        "fps": n / t_total if t_total > 0 else 0.0,
        "health_share": {k: states[k] / n for k in ("ok", "degraded", "unreliable")},
    }


def build_report(cells: list[dict], video: str, fps_floor: float = FPS_FLOOR) -> str:
    """Markdown table; retention is relative to the clean run of the same enhancer config (no ground truth)."""
    base = {c["config"]: c["mean_persons"] for c in cells if c["degradation"] == "clean"}
    lines = [
        "# Harsh-condition benchmark",
        f"Video: `{video}`. No ground truth exists: *retention* = mean persons / mean persons on the clean video "
        "with the same enhancer config. FPS = frames / (quality + enhance + track time); "
        f"cells below {fps_floor:.0f} FPS are flagged.",
        "",
        "| degradation | config | persons | retention | enhance ms | FPS | ok/degraded/unreliable |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        ref = base.get(c["config"], 0.0)
        retention = f"{c['mean_persons'] / ref:.2f}" if ref > 0 else "n/a"
        hs = c["health_share"]
        flag = " ⚠" if c["fps"] < fps_floor else ""
        lines.append(
            f"| {c['degradation']} | {c['config']} | {c['mean_persons']:.2f} | {retention} | "
            f"{c['enhance_ms']:.1f} | {c['fps']:.1f}{flag} | {hs['ok']:.0%}/{hs['degraded']:.0%}/{hs['unreliable']:.0%} |"
        )
    return "\n".join(lines) + "\n"
