#!/usr/bin/env python3
"""Independently verify that complete tiles contain every intersecting XML polygon."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.annotation_io import points, read_records
from deeptls.masks import clip_polygon, polygon_area


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def instance_id(row: dict[str, str]) -> str:
    return f"{row['wsi_id']}::{row['source_xml']}::{row['object_index_0']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tile-manifest",
        type=Path,
        default=ROOT / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_manifest.csv",
    )
    parser.add_argument(
        "--target-map",
        type=Path,
        default=ROOT / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_target_map.csv",
    )
    parser.add_argument(
        "--annotation-records",
        type=Path,
        default=ROOT / "data/manifests/deeptls/deeptls_annotation_records.csv",
    )
    parser.add_argument("--output-prefix", default="tile_annotation_completeness")
    args = parser.parse_args()

    tiles = read_csv(args.tile_manifest)
    targets = read_csv(args.target_map)
    records = [row for row in read_records(args.annotation_records) if row.get("record_status") == "PASS"]
    records_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        records_by_wsi[row["wsi_id"]].append(row)
    targets_by_tile: dict[str, set[str]] = defaultdict(set)
    target_split_errors: list[dict[str, str]] = []
    target_geometry_errors: list[dict[str, str]] = []
    tile_by_id = {row["tile_id"]: row for row in tiles}
    for row in targets:
        targets_by_tile[row["tile_id"]].add(row["instance_id"])
        tile = tile_by_id.get(row["tile_id"])
        if tile is None or row.get("split_v2") != tile.get("split_v2"):
            target_split_errors.append({"tile_id": row["tile_id"], "instance_id": row["instance_id"]})
        clipped = json.loads(row["polygon_points_tile_clipped_json"])
        if polygon_area((point[0], point[1]) for point in clipped) <= 0:
            target_geometry_errors.append({"tile_id": row["tile_id"], "instance_id": row["instance_id"]})

    missing: list[dict[str, str]] = []
    extra: list[dict[str, str]] = []
    checked_tiles = 0
    expected_target_rows = 0
    for tile in tiles:
        checked_tiles += 1
        origin_x = float(tile["origin_x"])
        origin_y = float(tile["origin_y"])
        size = int(tile["tile_size_level0"])
        expected: set[str] = set()
        for record in records_by_wsi.get(tile["wsi_id"], []):
            raw = points(record)
            xs = [point[0] for point in raw]
            ys = [point[1] for point in raw]
            if max(xs) <= origin_x or min(xs) >= origin_x + size or max(ys) <= origin_y or min(ys) >= origin_y + size:
                continue
            translated = [[x - origin_x, y - origin_y] for x, y in raw]
            clipped = clip_polygon(translated, size, size)
            if polygon_area((point[0], point[1]) for point in clipped) > 0:
                expected.add(instance_id(record))
        actual = targets_by_tile.get(tile["tile_id"], set())
        expected_target_rows += len(expected)
        for value in sorted(expected - actual):
            missing.append({"tile_id": tile["tile_id"], "instance_id": value})
        for value in sorted(actual - expected):
            extra.append({"tile_id": tile["tile_id"], "instance_id": value})

    status = "PASS" if not missing and not extra and not target_split_errors and not target_geometry_errors else "FAIL"
    result = {
        "status": status,
        "tile_count": checked_tiles,
        "pass_annotation_count": len(records),
        "target_row_count": len(targets),
        "expected_target_row_count": expected_target_rows,
        "tiles_with_targets": len(targets_by_tile),
        "missing_tile_instance_count": len(missing),
        "extra_tile_instance_count": len(extra),
        "split_error_count": len(target_split_errors),
        "invalid_target_geometry_count": len(target_geometry_errors),
        "missing_examples": missing[:20],
        "extra_examples": extra[:20],
        "limitations": [
            "Completeness is relative to current XML records with record_status=PASS.",
            "This audit does not establish that XML is pathologist-complete for unlabeled tissue.",
            "It uses polygon clipping area, not bbox-only intersection.",
        ],
    }
    report_dir = ROOT / "reports/deeptls"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{args.output_prefix}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Tile annotation completeness audit",
        "",
        f"Status: **{status}**",
        "",
        f"Tiles checked: `{checked_tiles}`; expected target rows: `{expected_target_rows}`; actual target rows: `{len(targets)}`.",
        "",
        "| check | count |",
        "|---|---:|",
        f"| missing tile-instance exposures | {len(missing)} |",
        f"| extra tile-instance exposures | {len(extra)} |",
        f"| split inheritance errors | {len(target_split_errors)} |",
        f"| invalid clipped geometries | {len(target_geometry_errors)} |",
        "",
        "The check compares each tile against every PASS XML polygon on the same WSI using actual polygon clipping.",
        "It does not treat unlabeled tissue as verified negative.",
    ]
    (report_dir / f"{args.output_prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

