#!/usr/bin/env python
from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tlsdet.config import load_config, resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.model import coords_to_grid_indices, make_grid_spec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--max-slides", type=int, default=0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    split_dir = resolve_project_path(cfg, cfg["paths"]["split_dir"])
    pre = resolve_project_path(cfg, cfg["paths"]["prepath_output_dir"])
    common = (cfg["_project_root"], pre, cfg["prepath"]["features_subdir"], cfg["prepath"]["coords_subdir"])
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    report = {"config": str(Path(args.config).resolve()), "splits": {}}
    for split in splits:
        ds = FeatureSlideDataset(split_dir / f"{split}.csv", *common)
        records = ds.records if args.max_slides <= 0 else ds.records[:args.max_slides]
        old = ds.records
        ds.records = records
        stats = {
            "n_slides": len(records), "n_gt_boxes": 0, "gt_centers_in_level_dim": 0,
            "gt_boxes_with_patch_center": 0, "n_patches": 0, "n_grid_cells": 0,
            "n_duplicate_cells": 0, "max_cell_occupancy": 0,
            "box_width_cells": [], "box_height_cells": [],
        }
        for i in range(len(ds)):
            sample = ds[i]
            pd = sample["patch_data"]
            spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
            idx = coords_to_grid_indices(pd.coords, spec)
            _, occ = torch.unique(idx[:, 0] * spec.width + idx[:, 1], return_counts=True)
            boxes = sample["boxes"]
            stats["n_gt_boxes"] += len(boxes)
            stats["n_patches"] += len(pd.coords)
            stats["n_grid_cells"] += len(occ)
            stats["n_duplicate_cells"] += int((occ > 1).sum())
            stats["max_cell_occupancy"] = max(stats["max_cell_occupancy"], int(occ.max()) if len(occ) else 0)
            if len(boxes):
                centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                inside = (
                    (centers[:, 0] >= 0) & (centers[:, 1] >= 0)
                    & (centers[:, 0] <= pd.level_dim[0])
                    & (centers[:, 1] <= pd.level_dim[1])
                )
                stats["gt_centers_in_level_dim"] += int(inside.sum())
                patch_centers = pd.centers
                has_patch = (
                    (patch_centers[:, None, 0] >= boxes[None, :, 0])
                    & (patch_centers[:, None, 0] <= boxes[None, :, 2])
                    & (patch_centers[:, None, 1] >= boxes[None, :, 1])
                    & (patch_centers[:, None, 1] <= boxes[None, :, 3])
                ).any(dim=0)
                stats["gt_boxes_with_patch_center"] += int(has_patch.sum())
                stats["box_width_cells"].extend(((boxes[:, 2] - boxes[:, 0]) / pd.patch_size_level0).tolist())
                stats["box_height_cells"].extend(((boxes[:, 3] - boxes[:, 1]) / pd.patch_size_level0).tolist())
        ds.records = old
        for key in ["box_width_cells", "box_height_cells"]:
            values = stats.pop(key)
            stats[key + "_median"] = statistics.median(values) if values else None
        n = max(stats["n_gt_boxes"], 1)
        stats["gt_center_coverage"] = stats["gt_centers_in_level_dim"] / n
        stats["gt_patch_center_coverage"] = stats["gt_boxes_with_patch_center"] / n
        stats["grid_collision_rate"] = stats["n_duplicate_cells"] / max(stats["n_grid_cells"], 1)
        report["splits"][split] = stats
    output = Path(args.output) if args.output else ROOT / "outputs" / "audits" / "geometry_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
