"""Offline demographic accuracy/fairness report on a FairFace-style dataset (inference only, no training).

Usage (from repo root, project .venv python):
  python scripts/eval_demographics.py --data-root PATH_TO_FAIRFACE --csv fairface_label_val.csv [--limit 2000]

CSV columns: file, age (bin like 20-29), gender, race. Group labels come ONLY from the CSV, never from a model.
Images stay in RAM; only aggregates are written to reports/. Limits: measures the face-only path (the image is used as
both face and body crop); the body-only path (helmets/masks) is not measured. "Southeast Asian" is the closest FairFace
proxy for Vietnam, not a Vietnamese benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.eval.metrics import bootstrap_ci, group_metrics  # noqa: E402
from src.pipeline.demographics import MiVOLOBackend  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    root = Path(args.data_root)
    with open(root / args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    d = load_config(args.config).demographics
    backend = MiVOLOBackend(model_id=d.model_id, device=d.device)
    records, batch = [], 16
    for i in range(0, len(rows), batch):
        chunk = [(r, cv2.imread(str(root / r["file"]))) for r in rows[i : i + batch]]
        chunk = [(r, im) for r, im in chunk if im is not None]
        if not chunk:
            continue
        preds = backend.predict_batch([im for _, im in chunk], [im for _, im in chunk])
        for (r, _), (age, gender) in zip(chunk, preds):
            records.append({
                "race": r["race"], "pred_age": age, "true_bin": r["age"],
                "pred_gender": gender, "true_gender": r["gender"],
            })
    if not records:
        raise SystemExit("No images could be read; check --data-root and --csv.")

    groups = group_metrics(records, "race")
    for g, m in groups.items():
        hits = [float(r["pred_gender"].lower() == r["true_gender"].lower()) for r in records if r["race"] == g]
        m["gender_acc_ci95"] = list(bootstrap_ci(hits))
    gender_accs = [m["gender_acc"] for m in groups.values()]
    bin_accs = [m["bin_acc"] for m in groups.values()]
    report = {
        "csv": args.csv, "n": len(records), "groups": groups,
        "gender_acc_gap": max(gender_accs) - min(gender_accs), "bin_acc_gap": max(bin_accs) - min(bin_accs),
    }

    lines = [
        "# Demographic evaluation (face-only path)", "",
        "Limits: body-only path not measured; Southeast Asian is a proxy for Vietnam.", "",
        "| group | n | gender acc | 95% CI | age-bin acc |", "|---|---|---|---|---|",
    ]
    for g, m in sorted(groups.items()):
        lo, hi = m["gender_acc_ci95"]
        lines.append(f"| {g} | {m['n']} | {m['gender_acc']:.3f} | {lo:.3f}-{hi:.3f} | {m['bin_acc']:.3f} |")
    lines += ["", f"Gap (max-min): gender {report['gender_acc_gap']:.3f}, age-bin {report['bin_acc_gap']:.3f}"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"demographics_{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"demographics_{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
