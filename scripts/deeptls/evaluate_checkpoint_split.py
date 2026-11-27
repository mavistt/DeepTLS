#!/usr/bin/env python3
"""Evaluate a frozen checkpoint on one explicitly selected Split V2 split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import DeepTLSTileDataset
from train_epochs import make_model
from train_single_tls import evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--manifest-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    root = args.deeptls_root.resolve()
    args.old_root = args.old_root.resolve()
    args.cache_dir = (args.cache_dir or (root / "data/cache/rgb_s1024_v2")).resolve()
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu")
    input_size = int(checkpoint.get("input_size", 512))
    data_root = root / "data/manifests/deeptls"
    dataset = DeepTLSTileDataset(
        manifest_path=data_root / f"{args.manifest_prefix}_manifest.csv",
        target_map_path=data_root / f"{args.manifest_prefix}_target_map.csv",
        old_root=args.old_root,
        split=args.split,
        task_mode="single_tls",
        rgb_cache_dir=args.cache_dir,
    )
    model = make_model(None, input_size)
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device)
    result = evaluate(model, (dataset[index] for index in range(len(dataset))), args.device, args.score_threshold)
    per_instance = result.pop("per_instance", [])
    payload = {
        "status": "FROZEN_TEST_EVALUATION" if args.split == "test" else "SPLIT_EVALUATION",
        "split": args.split,
        "manifest_prefix": args.manifest_prefix,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_seed": checkpoint.get("seed"),
        "score_threshold": args.score_threshold,
        "metrics": result,
        "test_policy": "Test was evaluated only after checkpoint/threshold selection was supplied explicitly." if args.split == "test" else "",
        "limitations": [
            "Metrics are tile-level and inherit the audited annotation-completeness limitation.",
            "No model or threshold selection is performed by this script.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    instance_path = args.output.with_name(args.output.stem + "_per_instance.csv")
    if per_instance:
        with instance_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_instance[0]))
            writer.writeheader()
            writer.writerows(per_instance)
    print(json.dumps({"status": payload["status"], "split": args.split, "tile_count": result.get("tile_count"), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
