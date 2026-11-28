#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlsdet.checkpoint import load_checkpoint
from tlsdet.config import load_config, resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.eval_utils import collect_predictions, save_prediction_json
from tlsdet.refinement import refine_predictions_with_mil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all_labeled"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--mil-checkpoint", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--prediction-dir", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    ckpt = Path(args.checkpoint) if args.checkpoint else resolve_project_path(cfg, cfg["paths"]["checkpoint_dir"]) / "best.pt"
    model, _ = load_checkpoint(ckpt, device)
    pred_dir = Path(args.prediction_dir) if args.prediction_dir else resolve_project_path(cfg, cfg["paths"]["prediction_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.threshold is None:
        selected = pred_dir / "selected_threshold.json"
        threshold = float(json.loads(selected.read_text())["threshold"]) if selected.exists() else float(cfg["evaluation"]["default_score_threshold"])
    else:
        threshold = args.threshold
    split_dir = resolve_project_path(cfg, cfg["paths"]["split_dir"])
    pre = resolve_project_path(cfg, cfg["paths"]["prepath_output_dir"])
    ds = FeatureSlideDataset(split_dir / f"{args.split}.csv", cfg["_project_root"], pre, cfg["prepath"]["features_subdir"], cfg["prepath"]["coords_subdir"])
    outputs = collect_predictions(model, ds, device, internal_threshold=float(cfg["model"]["score_threshold"]))
    if args.mil_checkpoint:
        outputs = refine_predictions_with_mil(outputs, ds, args.mil_checkpoint, device)
    out = pred_dir / f"{args.split}_predictions.json"
    save_prediction_json(outputs, out, threshold)
    print(f"Wrote {len(outputs)} slides to {out}; threshold={threshold}; mil={args.mil_checkpoint or 'none'}")


if __name__ == "__main__":
    main()
