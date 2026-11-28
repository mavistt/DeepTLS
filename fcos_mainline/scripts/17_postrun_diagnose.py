#!/usr/bin/env python3
"""Post-training evaluation, stratified diagnosis, and lightweight visualization."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlsdet.checkpoint import load_checkpoint
from tlsdet.config import load_config, resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.eval_utils import collect_predictions, save_prediction_json, score_collected


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["slide_id"]: r for r in csv.DictReader(f)}


def summarize_groups(rows: list[dict], key: str = "group") -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key, "unknown")].append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        n = len(rs)
        out[key] = {
            "n_slides": n,
            "joint_exact": sum(x["joint_exact"] for x in rs) / max(1, n),
            "primary_mae": sum(x["primary_abs_error"] for x in rs) / max(1, n),
            "secondary_mae": sum(x["secondary_abs_error"] for x in rs) / max(1, n),
            "center_precision": sum(x["center_tp"] for x in rs) / max(1, sum(x["center_tp"] + x["center_fp"] for x in rs)),
            "center_recall": sum(x["center_tp"] for x in rs) / max(1, sum(x["center_tp"] + x["center_fn"] for x in rs)),
        }
        p, q = out[key]["center_precision"], out[key]["center_recall"]
        out[key]["center_f1"] = 2 * p * q / max(p + q, 1e-12)
    return out


def plot_groups(rows: list[dict], out: Path, key: str = "group", filename: str = "group_diagnostics.png", title: str = "group") -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    groups = sorted({r.get(key, "unknown") for r in rows})
    recall = [sum(r["center_tp"] for r in rows if r.get(key, "unknown") == g) / max(1, sum(r["center_tp"] + r["center_fn"] for r in rows if r.get(key, "unknown") == g)) for g in groups]
    mae = [sum(r["primary_abs_error"] + r["secondary_abs_error"] for r in rows if r.get(key, "unknown") == g) / max(1, 2 * sum(r.get(key, "unknown") == g for r in rows)) for g in groups]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(groups, recall, color="#4472c4"); ax[0].set_ylim(0, 1); ax[0].set_title(f"Center recall by {title}"); ax[0].tick_params(axis="x", rotation=35)
    ax[1].bar(groups, mae, color="#ed7d31"); ax[1].set_title(f"Mean count error by {title}"); ax[1].tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(out / filename, dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--split-dir", default=str(ROOT / "data/splits_v3"))
    ap.add_argument("--target-mode", choices=["boxes", "center"], default="center")
    ap.add_argument("--center-box-cells", type=float, default=1.0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--threshold", type=float, default=None,
                    help="Fixed score threshold. If omitted, tune on val only and reuse for test.")
    ap.add_argument("--threshold-start", type=float, default=0.01)
    ap.add_argument("--threshold-end", type=float, default=0.90)
    ap.add_argument("--threshold-step", type=float, default=0.02)
    ap.add_argument("--manifest", default=None,
                    help="WSI-level manifest; defaults to all_labeled.csv beside split_dir.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()

    run_dir = Path(args.run_dir); diag = run_dir / "diagnostics"; diag.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoints" / "best.pt"
    model, _ = load_checkpoint(checkpoint, device)
    pre = resolve_project_path(cfg, cfg["paths"]["prepath_output_dir"])
    common = (cfg["_project_root"], pre, cfg["prepath"]["features_subdir"], cfg["prepath"]["coords_subdir"])
    fixed_threshold = args.threshold is not None
    threshold = float(args.threshold if fixed_threshold else cfg["evaluation"]["default_score_threshold"])
    manifest_path = Path(args.manifest) if args.manifest else Path(args.split_dir) / "all_labeled.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"WSI-level manifest not found: {manifest_path}")
    manifest = read_manifest(manifest_path)
    result = {"run_dir": str(run_dir), "checkpoint": str(checkpoint), "target_mode": args.target_mode,
              "center_box_cells": args.center_box_cells, "threshold": threshold,
              "manifest": str(manifest_path), "splits": {}, "failure_modes": []}
    split_names = [x.strip() for x in args.splits.split(",") if x.strip()]
    collected = {}
    datasets = {}
    for split in split_names:
        ds = FeatureSlideDataset(Path(args.split_dir) / f"{split}.csv", cfg["_project_root"], pre,
                                 cfg["prepath"]["features_subdir"], cfg["prepath"]["coords_subdir"],
                                 target_mode=args.target_mode, center_box_cells=args.center_box_cells)
        outputs = collect_predictions(model, ds, device, internal_threshold=float(cfg["model"]["score_threshold"]))
        datasets[split] = ds
        collected[split] = outputs

    # Score calibration is not reliable for focal-loss detectors. Tune only on
    # validation, then freeze the selected threshold before touching test.
    threshold_search = []
    if not fixed_threshold and "val" in collected:
        t = float(args.threshold_start)
        while t <= float(args.threshold_end) + 1e-9:
            m, _ = score_collected(collected["val"], t, float(cfg["evaluation"]["center_match_tolerance_cells"]))
            # Tune the operating threshold for the actual downstream goal:
            # per-slide Primary/Secondary counting. F1 only breaks ties.
            selection = -float(m.get("mean_count_mae", 1e6)) + 0.1 * float(m.get("center_f1", 0.0))
            threshold_search.append({"threshold": round(t, 6), "selection": selection, **m})
            t += float(args.threshold_step)
        if threshold_search:
            best = max(threshold_search, key=lambda r: (r["selection"], -r["threshold"]))
            threshold = float(best["threshold"])
            result["threshold_selection"] = {"method": "val_sweep", "best": best, "candidates": threshold_search}
    result["threshold"] = threshold

    for split in split_names:
        outputs = collected[split]
        metrics, per_slide = score_collected(outputs, threshold, float(cfg["evaluation"]["center_match_tolerance_cells"]))
        save_prediction_json(outputs, diag / f"{split}_predictions.json", threshold)
        rows = []
        for m in per_slide:
            meta = manifest.get(m.slide_id, {})
            group = meta.get("annotation_regime") or "unknown"
            density_bin = meta.get("density_bin") or "unknown"
            if density_bin == "unknown":
                total = int(meta.get("n_total", meta.get("Total_TLS_Count", 0)) or 0)
                density_bin = "0-5" if total <= 5 else "6-15" if total <= 15 else "16-30" if total <= 30 else "31+"
            rows.append({"slide_id": m.slide_id, "group": group, "density_bin": density_bin,
                         "gt_primary": m.gt_primary, "pred_primary": m.pred_primary,
                         "gt_secondary": m.gt_secondary, "pred_secondary": m.pred_secondary,
                         "joint_exact": m.joint_exact, "primary_abs_error": m.primary_abs_error,
                         "secondary_abs_error": m.secondary_abs_error, "center_tp": m.center_tp,
                         "center_fp": m.center_fp, "center_fn": m.center_fn})
        with (diag / f"{split}_per_slide.csv").open("w", encoding="utf-8-sig", newline="") as f:
            fields = list(rows[0]) if rows else ["slide_id"]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        grouped = summarize_groups(rows, "group")
        density_grouped = summarize_groups(rows, "density_bin")
        (diag / f"{split}_metrics.json").write_text(json.dumps({"aggregate": metrics, "groups": grouped, "density_groups": density_grouped}, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_groups(rows, diag, key="group", filename=f"{split}_annotation_regime_diagnostics.png", title="annotation regime")
        plot_groups(rows, diag, key="density_bin", filename=f"{split}_density_diagnostics.png", title="density bin")
        result["splits"][split] = {"aggregate": metrics, "groups": grouped, "density_groups": density_grouped}
        if metrics.get("center_recall", 0.0) < 0.30:
            result["failure_modes"].append(f"{split}:low_center_recall")
        if metrics.get("center_precision", 0.0) < 0.30 and metrics.get("center_recall", 0.0) > 0.30:
            result["failure_modes"].append(f"{split}:false_positive_heavy")
        if metrics.get("mean_count_mae", 0.0) > 5.0:
            result["failure_modes"].append(f"{split}:large_count_error")
    (diag / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

