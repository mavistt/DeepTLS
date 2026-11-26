#!/usr/bin/env python3
"""Estimate whole-Polygon coverage for candidate centered RGB tile sizes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.tiling import centered_tile_origin


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--sizes", default="1024,2048,4096,8192,16384")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    tile_rows = {row["tile_id"]: row for row in read_csv(data_root / "deeptls_rgb_tile_manifest.csv")}
    annotation_rows = read_csv(data_root / "deeptls_rgb_tile_target_map.csv")
    records = []
    for row in annotation_rows:
        tile = tile_rows[row["tile_id"]]
        wsi = wsi_rows[row["wsi_id"]]
        points = json.loads(row["polygon_points_tile_original_json"])
        origin_x = int(tile["origin_x"])
        origin_y = int(tile["origin_y"])
        absolute = [(float(x) + origin_x, float(y) + origin_y) for x, y in points]
        records.append(
            {
                **row,
                "wsi_width": int(float(wsi["wsi_width_level0"])),
                "wsi_height": int(float(wsi["wsi_height_level0"])),
                "bbox": (
                    min(point[0] for point in absolute),
                    min(point[1] for point in absolute),
                    max(point[0] for point in absolute),
                    max(point[1] for point in absolute),
                ),
            }
        )

    coverage = []
    for size in sizes:
        full = 0
        by_split = Counter()
        by_class = Counter()
        for record in records:
            xmin, ymin, xmax, ymax = record["bbox"]
            center_x = (xmin + xmax) / 2.0
            center_y = (ymin + ymax) / 2.0
            origin_x, origin_y = centered_tile_origin(
                center_x, center_y, size, record["wsi_width"], record["wsi_height"]
            )
            is_full = xmin >= origin_x and ymin >= origin_y and xmax <= origin_x + size and ymax <= origin_y + size
            if is_full:
                full += 1
                by_split[record["split_v2"]] += 1
                by_class[record["tls_class"]] += 1
        coverage.append(
            {
                "tile_size_level0": size,
                "annotation_count": len(records),
                "whole_bbox_count": full,
                "whole_bbox_fraction": full / len(records) if records else 0.0,
                "whole_bbox_by_split": dict(by_split),
                "whole_bbox_by_class": dict(by_class),
            }
        )
    result = {
        "status": "PASS",
        "coordinate_frame": "level0_upper_left",
        "annotation_count": len(records),
        "candidate_sizes": coverage,
        "notes": [
            "Whole-bbox coverage is a planning diagnostic, not a new label or final tile policy.",
            "The current 1024 plan intentionally preserves and clips crossing polygons; this report quantifies the consequence.",
            "Patient-level metadata remains unavailable in the audited source and is not inferred here.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "phase4_tile_size_coverage.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Phase 4 candidate tile-size coverage",
        "",
        "This is a planning diagnostic over the preserved raw XML polygons.",
        "",
        "| tile size (level 0) | whole bbox | fraction |",
        "|---:|---:|---:|",
    ]
    lines.extend(
        f"| {item['tile_size_level0']} | {item['whole_bbox_count']}/{item['annotation_count']} | {item['whole_bbox_fraction']:.4f} |"
        for item in coverage
    )
    lines.append("")
    lines.append("A tile size is not selected by this diagnostic alone; physical scale, model memory, overlap, and negative sampling remain open configuration decisions.")
    (report_root / "phase4_tile_size_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
