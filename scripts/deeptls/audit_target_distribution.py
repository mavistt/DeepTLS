#!/usr/bin/env python3
"""Summarize TLS target size/class distribution for debugging overfit behavior."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.masks import polygon_area, polygon_bbox


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def describe(rows: list[dict[str, str]], polygon_key: str = "polygon_points_tile_clipped_json") -> dict:
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        points = json.loads(row[polygon_key])
        bbox = polygon_bbox(points)
        if bbox is None:
            continue
        xmin, ymin, xmax, ymax = bbox
        by_class[row["tls_class"]].append(
            {
                "width": xmax - xmin,
                "height": ymax - ymin,
                "bbox_area": (xmax - xmin) * (ymax - ymin),
                "polygon_area": polygon_area(points),
                "boundary_crossing": row.get("target_status") == "CLIPPED",
            }
        )
    result = {"row_count": len(rows), "class_counts": Counter(row["tls_class"] for row in rows)}
    result["class_counts"] = dict(result["class_counts"])
    result["by_class"] = {}
    for class_name, values in sorted(by_class.items()):
        result["by_class"][class_name] = {
            "count": len(values),
            "width_min": min(item["width"] for item in values),
            "width_median": statistics.median(item["width"] for item in values),
            "width_max": max(item["width"] for item in values),
            "height_min": min(item["height"] for item in values),
            "height_median": statistics.median(item["height"] for item in values),
            "height_max": max(item["height"] for item in values),
            "bbox_area_median": statistics.median(item["bbox_area"] for item in values),
            "polygon_area_median": statistics.median(item["polygon_area"] for item in values),
            "boundary_crossing_count": sum(item["boundary_crossing"] for item in values),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--wsi-id", default="PA2235921-13-14")
    args = parser.parse_args()
    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    rows = read_csv(data_root / "deeptls_rgb_tile_target_map.csv")
    tile_rows = read_csv(data_root / "deeptls_rgb_tile_manifest.csv")
    split_by_tile = {row["tile_id"]: row["split_v2"] for row in tile_rows}
    wsi_by_tile = {row["tile_id"]: row["wsi_id"] for row in tile_rows}
    selected = [row for row in rows if wsi_by_tile.get(row["tile_id"]) == args.wsi_id]
    train = [row for row in rows if split_by_tile.get(row["tile_id"]) == "train"]
    result = {
        "status": "PASS",
        "all": describe(rows),
        "all_original": describe(rows, "polygon_points_tile_original_json"),
        "train": describe(train),
        "train_original": describe(train, "polygon_points_tile_original_json"),
        "selected_wsi": args.wsi_id,
        "selected_wsi_rows": describe(selected),
        "selected_wsi_original": describe(selected, "polygon_points_tile_original_json"),
        "notes": [
            "This is a distribution diagnostic; it does not change manifests or labels.",
            "Target status CLIPPED means the preserved XML polygon crossed the experimental tile boundary.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "phase5_target_distribution.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report_root / "phase5_target_distribution.md").write_text(
        "# Phase 5 target distribution diagnostic\n\n"
        f"- Selected WSI: `{args.wsi_id}`\n"
        f"- All target counts: `{result['all']['class_counts']}`\n"
        f"- Train target counts: `{result['train']['class_counts']}`\n"
        f"- Selected WSI counts: `{result['selected_wsi_rows']['class_counts']}`\n\n"
        "See the JSON report for class-conditional bbox, polygon-area, and "
        "boundary-crossing summaries.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
