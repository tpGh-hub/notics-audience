"""Offline accuracy/fairness metrics. Evaluation only: runtime code must never import src.eval."""

from __future__ import annotations

import numpy as np


def _bin_range(label: str) -> tuple[float, float]:
    """FairFace bin '20-29' -> [20, 30); '70+' -> [70, inf)."""
    label = label.strip()
    if label.endswith("+"):
        return float(label[:-1]), float("inf")
    if label.lower().startswith("more than"):  # FairFace's spelling of the top bin
        return float(label.split()[-1]), float("inf")
    lo, hi = label.split("-")
    return float(lo), float(hi) + 1.0


def _hit(age: float, label: str) -> bool:
    lo, hi = _bin_range(label)
    return lo <= age < hi


def bin_accuracy(pred_ages: list[float], true_bins: list[str]) -> float:
    if not pred_ages:
        return 0.0
    return sum(_hit(a, b) for a, b in zip(pred_ages, true_bins)) / len(pred_ages)


def gender_accuracy(pred: list[str], true: list[str]) -> float:
    if not pred:
        return 0.0
    return sum(p.lower() == t.lower() for p, t in zip(pred, true)) / len(pred)


def group_metrics(records: list[dict], group_key: str) -> dict[str, dict[str, float]]:
    """Per-group n, gender_acc, bin_acc. Group labels come from the dataset, never from a model."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(str(r[group_key]), []).append(r)
    return {
        g: {
            "n": len(rs),
            "gender_acc": gender_accuracy([r["pred_gender"] for r in rs], [r["true_gender"] for r in rs]),
            "bin_acc": bin_accuracy([r["pred_age"] for r in rs], [r["true_bin"] for r in rs]),
        }
        for g, rs in groups.items()
    }


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
