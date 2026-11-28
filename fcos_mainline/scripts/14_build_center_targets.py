#!/usr/bin/env python3
"""Create a non-destructive center-target candidate dataset from raw XML."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from src.tlsdet.annotations import load_slide_annotations

ROOT = Path(__file__).resolve().parents[1]


def density_bin(n: int) -> str:
    return "0-5" if n <= 5 else "6-15" if n <= 15 else "16-30" if n <= 30 else "31+"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/splits/all_labeled.csv"))
    ap.add_argument("--output-dir", default=str(ROOT / "outputs/datasets/center_targets_v1"))
    args = ap.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    target_dir = output / "slides"; target_dir.mkdir(exist_ok=True)
    rows = list(csv.DictReader(Path(args.input).open(encoding="utf-8-sig", newline="")))
    manifest = []
    for row in rows:
        sid = row["slide_id"]
        ann = load_slide_annotations(ROOT / "data/annotations_labeled" / sid)
        boxes = ann.boxes.numpy(); labels = ann.labels.numpy()
        coord_path = ROOT / "outputs/prepath/full/coords/patches" / f"{sid}.h5"
        with h5py.File(coord_path, "r") as handle:
            ds = handle["coords"]
            patch = float(ds.attrs.get("patch_size", 256)) * float(np.asarray(ds.attrs.get("downsample", 1.0)).reshape(-1)[0])
            level_dim_raw = ds.attrs.get("level_dim")
            level_dim = None if level_dim_raw is None else [int(x) for x in np.asarray(level_dim_raw).reshape(-1)[:2]]
        widths = boxes[:, 2] - boxes[:, 0] if len(boxes) else np.empty(0)
        heights = boxes[:, 3] - boxes[:, 1] if len(boxes) else np.empty(0)
        exact64 = (np.isclose(widths, 64) & np.isclose(heights, 64)) if len(boxes) else np.empty(0, bool)
        keys = [tuple(map(float, b.tolist())) + (int(l),) for b, l in zip(boxes, labels)]
        counts = Counter(keys)
        seen = Counter()
        targets = []
        for box, label, w, h, is64, key in zip(boxes, labels, widths, heights, exact64, keys):
            seen[key] += 1
            targets.append({"center": [float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2)],
                            "label": int(label), "box_xyxy": [float(x) for x in box],
                            "width_px": float(w), "height_px": float(h),
                            "width_cells": float(w / patch), "height_cells": float(h / patch),
                            "exact_64x64": bool(is64), "duplicate_occurrence": int(seen[key]),
                            "is_exact_duplicate": bool(counts[key] > 1)})
        if len(boxes) and float(exact64.mean()) >= 0.5:
            regime = "grid64_dominant"
        elif len(boxes) and bool(exact64.any()):
            regime = "mixed"
        else:
            regime = "region"
        payload = {"slide_id": sid, "case_id": row["case_id"], "source_annotation_dir": row["annotation_dir"],
                   "level_dim": level_dim, "patch_size_level0": patch, "targets": targets,
                   "target_definition": "center=(xmin+xmax)/2,(ymin+ymax)/2; original XML box retained",
                   "source_is_unchanged": True}
        (target_dir / f"{sid}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({"slide_id": sid, "case_id": row["case_id"], "category": row["category"],
                         "annotation_dir": row["annotation_dir"],
                         "n_primary": int((labels == 0).sum()), "n_secondary": int((labels == 1).sum()),
                         "n_total": int(len(boxes)), "density_bin": density_bin(len(boxes)),
                         "annotation_regime": regime, "exact64_count": int(exact64.sum()),
                         "exact64_fraction": float(exact64.mean()) if len(exact64) else 0.0,
                         "median_width_cells": float(np.median(widths / patch)) if len(widths) else 0.0,
                         "median_height_cells": float(np.median(heights / patch)) if len(heights) else 0.0,
                         "duplicate_box_extra": int(sum(v - 1 for v in counts.values() if v > 1)),
                         "center_targets_path": str(target_dir / f"{sid}.json")})
    fields = list(manifest[0])
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(manifest)
    summary = {"n_slides": len(manifest), "n_primary": sum(r["n_primary"] for r in manifest),
               "n_secondary": sum(r["n_secondary"] for r in manifest),
               "annotation_regime_counts": dict(Counter(r["annotation_regime"] for r in manifest)),
               "exact64_boxes": sum(r["exact64_count"] for r in manifest),
               "duplicate_box_extra": sum(r["duplicate_box_extra"] for r in manifest),
               "source_is_unchanged": True}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
