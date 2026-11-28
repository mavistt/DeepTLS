#!/usr/bin/env python3
"""Run independent WSI-grid inference for one manifest split in parallel."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--deeptls-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="Comma-separated physical GPU IDs")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--score-threshold", type=float, default=0.01)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.05)
    parser.add_argument("--global-dedupe-iou", type=float, default=0.5)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("at least one GPU is required")

    manifest_path = root / "data/manifests/deeptls/deeptls_wsi_manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    wsi_ids = sorted({row["wsi_id"] for row in rows if row.get("split_v2") == args.split})
    if not wsi_ids:
        raise RuntimeError(f"No WSI IDs found for split={args.split}")

    infer_script = root / "scripts/deeptls/infer_wsi_grid.py"

    def run_one(index: int, wsi_id: str) -> dict:
        output = output_dir / f"{wsi_id}.json"
        log = log_dir / f"{wsi_id}.log"
        if output.exists() and output.stat().st_size > 0:
            return {"wsi_id": wsi_id, "status": "SKIPPED_EXISTING", "output": str(output)}
        command = [
            sys.executable,
            str(infer_script),
            "--old-root", str(args.old_root.resolve()),
            "--deeptls-root", str(root),
            "--wsi-id", wsi_id,
            "--checkpoint", str(args.checkpoint.resolve()),
            "--device", "cuda:0",
            "--tile-size", str(args.tile_size),
            "--stride", str(args.stride),
            "--score-threshold", str(args.score_threshold),
            "--min-tissue-fraction", str(args.min_tissue_fraction),
            "--global-dedupe-iou", str(args.global_dedupe_iou),
            "--output", str(output),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus[index % len(gpus)]
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
        return {
            "wsi_id": wsi_id,
            "status": "PASS" if completed.returncode == 0 and output.exists() else "FAIL",
            "returncode": completed.returncode,
            "output": str(output),
            "log": str(log),
            "gpu": env["CUDA_VISIBLE_DEVICES"],
        }

    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(run_one, index, wsi_id) for index, wsi_id in enumerate(wsi_ids)]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    results.sort(key=lambda row: row["wsi_id"])
    payload = {
        "status": "PASS" if all(row["status"] in {"PASS", "SKIPPED_EXISTING"} for row in results) else "INCOMPLETE",
        "split": args.split,
        "wsi_count": len(wsi_ids),
        "completed_count": sum(row["status"] in {"PASS", "SKIPPED_EXISTING"} for row in results),
        "checkpoint": str(args.checkpoint.resolve()),
        "tile_size": args.tile_size,
        "stride": args.stride,
        "score_threshold": args.score_threshold,
        "annotation_coordinates_used": False,
        "results": results,
        "limitations": [
            "WSI-level precision/recall/FROC remain provisional because XML annotation completeness is unverified.",
            "Predictions outside verified annotation-bearing regions are not definitive false positives.",
        ],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
