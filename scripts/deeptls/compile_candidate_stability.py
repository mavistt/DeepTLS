#!/usr/bin/env python3
"""Aggregate tile and provisional WSI/FROC metrics for one candidate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


METRICS = ("box_recall_iou_0_5", "mask_recall_iou_0_5", "precision_iou_0_5", "f1_iou_0_5", "ap50")
TARGET_FP = (0.5, 1.0, 2.0, 5.0, 10.0)


def mean_std(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) >= 2 else 0.0 if values else None,
        "n": len(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deeptls-root", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--sampling", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="20261127,20261128,20261129")
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    report_root = root / "reports/deeptls"
    base = report_root / "stability" / args.candidate
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    seed_rows = []
    froc_by_seed: dict[int, list[dict[str, float]]] = {}
    for seed in seeds:
        prefix = f"stage7_stability_{args.candidate}_seed{seed}"
        summary_path = report_root / f"{prefix}_summary.json"
        tile_path = base / f"seed{seed}" / "val_tile_evaluation.json"
        froc_path = base / f"seed{seed}" / "val_froc.csv"
        wsi_path = base / f"seed{seed}" / "val_wsi_evaluation.csv"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        tile = json.loads(tile_path.read_text(encoding="utf-8")) if tile_path.exists() else {}
        metrics = tile.get("metrics", {})
        row = {
            "seed": seed,
            "training_summary": str(summary_path),
            "tile_evaluation": str(tile_path),
            "wsi_evaluation": str(wsi_path),
            "froc": str(froc_path),
            "status": "PASS" if metrics and froc_path.exists() else "INCOMPLETE",
            "checkpoint": summary.get("checkpoint", str(report_root / "stage1_checkpoints" / f"{prefix}_best.pt")),
            "epochs": summary.get("epochs", 0),
        }
        for metric in METRICS:
            row[metric] = float(metrics.get(metric, "nan"))
        seed_rows.append(row)
        rows = []
        if froc_path.exists():
            with froc_path.open("r", encoding="utf-8", newline="") as handle:
                for raw in csv.DictReader(handle):
                    rows.append({key: float(raw[key]) for key in ("score_threshold", "sensitivity", "false_positives_per_wsi")})
        froc_by_seed[seed] = rows

    valid_rows = [row for row in seed_rows if row["status"] == "PASS"]
    aggregates = {metric: mean_std([row[metric] for row in valid_rows if math.isfinite(row[metric])]) for metric in METRICS}
    threshold_values = sorted({row["score_threshold"] for rows in froc_by_seed.values() for row in rows})
    froc_by_threshold = []
    for threshold in threshold_values:
        matched = []
        for seed in seeds:
            rows = [row for row in froc_by_seed.get(seed, []) if row["score_threshold"] == threshold]
            if rows:
                matched.append(rows[0])
        if not matched:
            continue
        froc_by_threshold.append({
            "score_threshold": threshold,
            "sensitivity": mean_std([row["sensitivity"] for row in matched]),
            "false_positives_per_wsi": mean_std([row["false_positives_per_wsi"] for row in matched]),
            "seed_count": len(matched),
        })

    workpoints = {}
    for budget in TARGET_FP:
        per_seed = []
        for seed in seeds:
            eligible = [row for row in froc_by_seed.get(seed, []) if row["false_positives_per_wsi"] <= budget]
            if eligible:
                chosen = max(eligible, key=lambda row: (row["sensitivity"], -row["score_threshold"]))
                per_seed.append(chosen)
        workpoints[str(budget)] = {
            "target_fp_per_wsi": budget,
            "sensitivity": mean_std([row["sensitivity"] for row in per_seed]),
            "observed_fp_per_wsi": mean_std([row["false_positives_per_wsi"] for row in per_seed]),
            "thresholds": [row["score_threshold"] for row in per_seed],
            "seed_count": len(per_seed),
        }

    eligible_aggregate = [row for row in froc_by_threshold if row["false_positives_per_wsi"]["mean"] <= 2.0]
    recommended = max(eligible_aggregate, key=lambda row: (row["sensitivity"]["mean"], -row["score_threshold"])) if eligible_aggregate else (max(froc_by_threshold, key=lambda row: row["sensitivity"]["mean"]) if froc_by_threshold else None)
    payload = {
        "status": "PASS_3_SEEDS_PROVISIONAL" if len(valid_rows) == len(seeds) else "INCOMPLETE",
        "candidate": args.candidate,
        "sampling": args.sampling,
        "seed_count": len(valid_rows),
        "seeds": seeds,
        "same_budget": {"epochs": 10, "manifest_prefix": "deeptls_rgb_tile_complete_s1024_v2", "input_size": 512, "augmentation": "none", "score_threshold_for_tile_metrics": 0.05},
        "adaptive_budget": json.loads((report_root / f"adaptive_budget_{args.candidate}.json").read_text(encoding="utf-8")) if (report_root / f"adaptive_budget_{args.candidate}.json").exists() else {"uniform_epoch_budget": max((int(row.get("epochs", 0)) for row in valid_rows), default=10)},
        "per_seed": seed_rows,
        "tile_metrics": aggregates,
        "froc_by_threshold": froc_by_threshold,
        "froc_workpoints": workpoints,
        "recommended_operating_point": recommended,
        "annotation_completeness": "UNVERIFIED",
        "fp_per_wsi_interpretation": "provisional_xml_based_accounting; predictions in unverified unlabeled regions are not definitive false positives",
        "test_used_for_selection": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "candidate": args.candidate, "seed_count": len(valid_rows), "recommended": recommended}, ensure_ascii=False))
    return 0 if payload["status"] == "PASS_3_SEEDS_PROVISIONAL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
