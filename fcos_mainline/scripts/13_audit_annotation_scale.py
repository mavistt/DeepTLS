#!/usr/bin/env python3
"""Audit XML annotation scale and alignment against extracted feature grids.

Diagnostic only: does not rewrite XML, labels, features, splits, or models.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from src.tlsdet.annotations import load_slide_annotations

ROOT = Path(__file__).resolve().parents[1]


def q(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"min": None, "p10": None, "p25": None, "median": None,
                "p75": None, "p90": None, "max": None}
    v = np.asarray(values, dtype=float)
    return {"min": float(np.min(v)), "p10": float(np.quantile(v, .1)),
            "p25": float(np.quantile(v, .25)), "median": float(np.median(v)),
            "p75": float(np.quantile(v, .75)), "p90": float(np.quantile(v, .9)),
            "max": float(np.max(v))}


def xml_metadata(annotation_dir: Path, slide_id: str) -> dict:
    image_names, md5s, point_counts = [], [], []
    xml_objects = xml_bndboxes = 0
    for name in ("Primary TLS.xml", "Secondary TLS.xml"):
        path = annotation_dir / name
        if not path.exists():
            continue
        root = ET.parse(path).getroot()
        for obj in root.findall(".//object"):
            xml_objects += 1
            if obj.findtext("image_name"):
                image_names.append(obj.findtext("image_name"))
            if obj.findtext("file_md5"):
                md5s.append(obj.findtext("file_md5"))
        for bnd in root.findall(".//bndbox"):
            xml_bndboxes += 1
            point_counts.append(len(bnd.findall("./point")))
    image_unique = sorted(set(image_names)); md5_unique = sorted(set(md5s))
    return {"xml_objects": xml_objects, "xml_bndboxes": xml_bndboxes,
            "xml_point_count": q(np.asarray(point_counts, dtype=float)),
            "image_names_unique": image_unique,
            "image_name_matches_slide_id": bool(image_unique) and all(x == slide_id for x in image_unique),
            "file_md5_unique": md5_unique, "file_md5_unique_count": len(md5_unique)}


def inspect_slide(root: Path, row: dict[str, str]) -> dict:
    slide_id = row["slide_id"]
    ann = load_slide_annotations(root / "data/annotations_labeled" / slide_id)
    feature_path = root / "outputs/prepath/full/features/pt_files/h-optimus-1" / f"{slide_id}.pt"
    coords_path = root / "outputs/prepath/full/coords/patches" / f"{slide_id}.h5"
    with h5py.File(coords_path, "r") as handle:
        ds = handle["coords"]
        coords = np.asarray(ds, dtype=np.int64)
        patch = float(ds.attrs.get("patch_size", 256)) * float(np.asarray(ds.attrs.get("downsample", 1.0)).reshape(-1)[0])
        level_dim_raw = ds.attrs.get("level_dim")
        level_dim = None if level_dim_raw is None else tuple(int(x) for x in np.asarray(level_dim_raw).reshape(-1)[:2])
    boxes = ann.boxes.numpy(); labels = ann.labels.numpy()
    widths = boxes[:, 2] - boxes[:, 0] if len(boxes) else np.empty(0)
    heights = boxes[:, 3] - boxes[:, 1] if len(boxes) else np.empty(0)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0 if len(boxes) else np.empty((0, 2))
    exact64 = np.isclose(widths, 64) & np.isclose(heights, 64) if len(boxes) else np.empty(0, bool)
    # Patch-center coverage is already computed by scripts/11_audit_geometry.py.
    # Keep this audit focused on source XML scale and avoid an expensive
    # all-patches-by-all-boxes query here.
    if len(centers):
        cells = np.floor(centers / patch).astype(np.int64)
        counts = Counter(map(tuple, cells.tolist()))
        collision_boxes = int(sum(v for v in counts.values() if v > 1))
        collision_fraction = collision_boxes / len(boxes)
        mod = centers % patch
    else:
        collision_boxes = 0; collision_fraction = 0.0; mod = np.empty((0, 2))
    return {
        "slide_id": slide_id, "case_id": row.get("case_id", ""), "split": row.get("split", ""),
        "category": row.get("category", ""), "n_boxes": int(len(boxes)),
        "n_primary": int((labels == 0).sum()), "n_secondary": int((labels == 1).sum()),
        "patch_size_level0": patch, "level_dim": list(level_dim) if level_dim else None,
        "n_features": int(len(coords)), "box_width_px": q(widths), "box_height_px": q(heights),
        "box_width_cells": q(widths / patch), "box_height_cells": q(heights / patch),
        "exact_64x64_count": int(exact64.sum()),
        "exact_64x64_fraction": float(exact64.mean()) if len(exact64) else 0.0,
        "center_inside_any_patch_fraction": None,
        "gt_center_cell_collision_boxes": collision_boxes,
        "gt_center_collision_fraction": float(collision_fraction),
        "center_mod_patch_x": q(mod[:, 0]) if len(mod) else q(np.empty(0)),
        "center_mod_patch_y": q(mod[:, 1]) if len(mod) else q(np.empty(0)),
        "xml_metadata": xml_metadata(root / "data/annotations_labeled" / slide_id, slide_id),
    }


def aggregate(records: list[dict]) -> dict:
    out = {"n_slides": len(records), "n_boxes": sum(r["n_boxes"] for r in records),
           "n_primary": sum(r["n_primary"] for r in records),
           "n_secondary": sum(r["n_secondary"] for r in records)}
    for split in sorted({r["split"] for r in records}):
        rs = [r for r in records if r["split"] == split]
        total_boxes = sum(r["n_boxes"] for r in rs)
        meds_w = [r["box_width_cells"]["median"] for r in rs if r["box_width_cells"]["median"] is not None]
        meds_h = [r["box_height_cells"]["median"] for r in rs if r["box_height_cells"]["median"] is not None]
        out[split] = {"n_slides": len(rs), "n_boxes": total_boxes,
                      "n_primary": sum(r["n_primary"] for r in rs),
                      "n_secondary": sum(r["n_secondary"] for r in rs),
                      "patch_sizes": dict(Counter(str(r["patch_size_level0"]) for r in rs)),
                      "slides_with_exact_64x64_majority": sum(r["exact_64x64_fraction"] >= .5 for r in rs),
                      "boxes_exact_64x64": sum(r["exact_64x64_count"] for r in rs),
                      "box_exact_64x64_fraction": sum(r["exact_64x64_count"] for r in rs) / max(1, total_boxes),
                      "median_of_slide_median_width_cells": float(np.median(meds_w)) if meds_w else None,
                      "median_of_slide_median_height_cells": float(np.median(meds_h)) if meds_h else None,
                      "mean_center_inside_any_patch_fraction": None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/splits/all_labeled.csv"))
    ap.add_argument("--output-dir", default=str(ROOT / "outputs/audits/annotation_scale"))
    args = ap.parse_args()
    rows = list(csv.DictReader(Path(args.input).open(encoding="utf-8-sig", newline="")))
    split_by_slide = {}
    for split in ("train", "val", "test"):
        p = ROOT / "data/splits" / f"{split}.csv"
        if p.exists():
            split_by_slide.update({r["slide_id"]: split for r in csv.DictReader(p.open(encoding="utf-8-sig", newline=""))})
    for r in rows:
        r["split"] = split_by_slide.get(r["slide_id"], "unknown")
    records = [inspect_slide(ROOT, r) for r in rows]
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    payload = {"input": str(Path(args.input).resolve()), "diagnostic_only": True,
               "notes": ["No XML, feature, split, or model files are modified.",
                         "exact_64x64 boxes are reported, not automatically declared erroneous."],
               "aggregate": aggregate(records), "slides": records}
    (out / "report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = ["slide_id", "case_id", "split", "category", "n_boxes", "n_primary", "n_secondary",
              "patch_size_level0", "n_features", "exact_64x64_count", "exact_64x64_fraction",
              "center_inside_any_patch_fraction", "gt_center_collision_fraction",
              "box_width_px_median", "box_height_px_median", "box_width_cells_median", "box_height_cells_median"]
    with (out / "slides.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in records:
            w.writerow({"slide_id": r["slide_id"], "case_id": r["case_id"], "split": r["split"],
                        "category": r["category"], "n_boxes": r["n_boxes"], "n_primary": r["n_primary"],
                        "n_secondary": r["n_secondary"], "patch_size_level0": r["patch_size_level0"],
                        "n_features": r["n_features"], "exact_64x64_count": r["exact_64x64_count"],
                        "exact_64x64_fraction": r["exact_64x64_fraction"],
                        "center_inside_any_patch_fraction": "",
                        "gt_center_collision_fraction": r["gt_center_collision_fraction"],
                        "box_width_px_median": r["box_width_px"]["median"],
                        "box_height_px_median": r["box_height_px"]["median"],
                        "box_width_cells_median": r["box_width_cells"]["median"],
                        "box_height_cells_median": r["box_height_cells"]["median"]})
    print(json.dumps(payload["aggregate"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
