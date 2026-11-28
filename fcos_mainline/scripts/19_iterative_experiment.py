#!/usr/bin/env python3
"""Bounded iterative training controller for the TLS detector."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plan():
    return [
        {"tag": "center_fcos_radius5", "architecture": "feature_grid_fcos_standard", "center_box_cells": 5.0, "nms": 0.85},
        {"tag": "center_fcos_radius5_center_sampling05", "architecture": "feature_grid_fcos_standard", "center_box_cells": 5.0, "nms": 0.85},
        {"tag": "center_vfnet_radius5", "architecture": "feature_grid_vfnet_fcos", "center_box_cells": 5.0, "nms": 0.85},
    ]


def read_summary(run_dir: Path) -> dict:
    path = run_dir / "diagnostics" / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {"failure_modes": ["missing_diagnostics"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--split-dir", default=str(ROOT / "data/splits_v3"))
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--target-joint-exact", type=float, default=0.80)
    ap.add_argument("--target-val-mean-count-mae", type=float, default=1.0)
    ap.add_argument("--target-val-center-f1", type=float, default=0.70)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    controller = ROOT / "outputs" / "iterative_controller"
    controller.mkdir(parents=True, exist_ok=True)
    started = datetime.now().strftime("%Y%m%d_%H%M%S")
    state_path = controller / f"controller_{started}.json"
    state = {"started": started, "config": vars(args), "rounds": [], "status": "running"}
    for i, exp in enumerate(plan()[: args.max_rounds], 1):
        name = f"{exp['tag']}_{started}_r{i}"
        run_dir = ROOT / "outputs" / "runs" / name
        train_cmd = [
            sys.executable, "scripts/train_detector.py", "--config", args.config,
            "--run-name", name, "--split-dir", args.split_dir,
            "--target-mode", "center", "--center-box-cells", str(exp["center_box_cells"]),
            "--architecture", exp["architecture"], "--nms-threshold", str(exp["nms"]),
            "--eval-score-threshold", "0.35",
            "--oversample-dense-factor", "2.0",
            "--epochs", str(args.epochs),
        ]
        post_cmd = [
            sys.executable, "scripts/17_postrun_diagnose.py", "--run-dir", str(run_dir),
            "--split-dir", args.split_dir, "--target-mode", "center",
            "--center-box-cells", str(exp["center_box_cells"]), "--splits", "val,test",
        ]
        overlay_cmd = [
            sys.executable, "scripts/18_generate_diagnostic_overlays.py",
            "--run-dir", str(run_dir), "--split", "test", "--top-k", "12",
        ]
        record = {"round": i, "name": name, "experiment": exp, "train_cmd": train_cmd,
                  "post_cmd": post_cmd, "overlay_cmd": overlay_cmd}
        if args.dry_run:
            state["rounds"].append(record)
            continue
        env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = args.gpu; env["PYTHONPATH"] = str(ROOT)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "controller_train.log").open("w", encoding="utf-8") as log:
            rc = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        record["train_exit"] = rc
        if rc == 0 and (run_dir / "checkpoints" / "best.pt").exists():
            with (run_dir / "controller_postrun.log").open("w", encoding="utf-8") as log:
                record["postrun_exit"] = subprocess.run(post_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if record["postrun_exit"] == 0:
                with (run_dir / "controller_overlay.log").open("w", encoding="utf-8") as log:
                    record["overlay_exit"] = subprocess.run(overlay_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            record["diagnostics"] = read_summary(run_dir)
            val = record["diagnostics"].get("splits", {}).get("val", {}).get("aggregate", {})
            record["success_gate"] = {
                "joint_exact": float(val.get("joint_count_exact_accuracy", 0.0)),
                "mean_count_mae": float(val.get("mean_count_mae", 1e9)),
                "center_f1": float(val.get("center_f1", 0.0)),
                "passed": (
                    float(val.get("joint_count_exact_accuracy", 0.0)) >= args.target_joint_exact
                    or (float(val.get("mean_count_mae", 1e9)) <= args.target_val_mean_count_mae
                        and float(val.get("center_f1", 0.0)) >= args.target_val_center_f1)
                ),
            }
            state["rounds"].append(record)
            if record["success_gate"]["passed"]:
                state["status"] = "target_reached"
                state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
                print(json.dumps(state, indent=2, ensure_ascii=False))
                return
        else:
            state["rounds"].append(record)
            record["status"] = "training_failed_or_missing_checkpoint"
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    state["status"] = "max_rounds_reached_without_target"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

