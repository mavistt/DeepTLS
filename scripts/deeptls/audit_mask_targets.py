#!/usr/bin/env python3
"""Phase 4 mask-target gate: clip preserved polygons and rasterize a sample."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.annotation_io import read_records
from deeptls.masks import clip_polygon, polygon_area, polygon_bbox, rasterize_polygon


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter/DeepTLS"))
    parser.add_argument("--sample-tiles", type=int, default=24)
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile")
    parser.add_argument("--report-prefix", default="phase4")
    args = parser.parse_args()

    root = args.deeptls_root
    data_root = root / "data/manifests/deeptls"
    report_root = root / "reports/deeptls"
    tile_rows = read_csv(data_root / f"{args.input_prefix}_manifest.csv")
    map_rows = read_csv(data_root / f"{args.input_prefix}_annotation_map.csv")
    map_by_tile: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in map_rows:
        map_by_tile[row["tile_id"]].append(row)

    targets: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for row in map_rows:
        tile = next((item for item in tile_rows if item["tile_id"] == row["tile_id"]), None)
        if tile is None:
            exceptions.append({"tile_id": row["tile_id"], "instance_id": row["instance_id"], "reason": "tile_not_found"})
            continue
        size = int(tile["tile_size_level0"])
        original = json.loads(row["polygon_points_tile_json"])
        original_bbox = polygon_bbox(original)
        original_area = polygon_area((point[0], point[1]) for point in original)
        outside = any(float(point[0]) < 0 or float(point[1]) < 0 or float(point[0]) > size or float(point[1]) > size for point in original)
        clipped = clip_polygon(original, size, size)
        area = polygon_area((point[0], point[1]) for point in clipped)
        bbox = polygon_bbox(clipped)
        if not clipped or area <= 0 or bbox is None:
            target_status = "INVALID_NO_VISIBLE_POLYGON"
            exceptions.append({"tile_id": row["tile_id"], "instance_id": row["instance_id"], "reason": target_status})
        elif outside:
            target_status = "CLIPPED"
        else:
            target_status = "FULLY_INSIDE"
        status_counts[target_status] += 1
        targets.append({
            "tile_id": row["tile_id"],
            "wsi_id": row["wsi_id"],
            "split_v2": row["split_v2"],
            "instance_id": row["instance_id"],
            "tls_class": row["tls_class"],
            "class_id": row["class_id"],
            "tile_size_level0": size,
            "polygon_points_tile_original_json": row["polygon_points_tile_json"],
            "polygon_points_tile_clipped_json": json.dumps(clipped, separators=(",", ":")),
            "target_status": target_status,
            "source_xml": row.get("source_xml", ""),
            "object_index_0": row.get("object_index_0", ""),
            "original_bbox_xmin": "" if original_bbox is None else original_bbox[0],
            "original_bbox_ymin": "" if original_bbox is None else original_bbox[1],
            "original_bbox_xmax": "" if original_bbox is None else original_bbox[2],
            "original_bbox_ymax": "" if original_bbox is None else original_bbox[3],
            "visible_bbox_xmin": "" if bbox is None else bbox[0],
            "visible_bbox_ymin": "" if bbox is None else bbox[1],
            "visible_bbox_xmax": "" if bbox is None else bbox[2],
            "visible_bbox_ymax": "" if bbox is None else bbox[3],
            "visible_polygon_area_px2": area,
            "original_polygon_area_px2": original_area,
            "visible_fraction": area / original_area if original_area > 0 else 0.0,
            "is_truncated": outside,
            "mask_area_px2": area,
            "mask_pixels_sample": "",
        })

    sample_ids = [row["tile_id"] for row in sorted(tile_rows, key=lambda item: (item["split_v2"], item["tile_id"]))[: max(0, args.sample_tiles)]]
    mask_dir = report_root / f"{args.report_prefix}_mask_samples"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for old in mask_dir.glob("*.png"):
        old.unlink()
    sample_mask_count = 0
    sample_mask_nonempty = 0
    for tile_id in sample_ids:
        tile_targets = [row for row in targets if row["tile_id"] == tile_id]
        if not tile_targets:
            continue
        size = int(tile_targets[0]["tile_size_level0"])
        from PIL import Image

        combined = Image.new("L", (size, size), 0)
        for target in tile_targets:
            mask = rasterize_polygon(json.loads(target["polygon_points_tile_clipped_json"]), size, size)
            pixels = int(mask.sum())
            target["mask_pixels_sample"] = pixels
            sample_mask_count += 1
            sample_mask_nonempty += pixels > 0
            layer = Image.fromarray((mask * 255).astype("uint8"), mode="L")
            combined = Image.fromarray(np.maximum(np.asarray(combined), np.asarray(layer)).astype("uint8"), mode="L")
        combined.save(mask_dir / f"{tile_id}.png", format="PNG", optimize=True)

    fields = [
        "tile_id", "wsi_id", "split_v2", "instance_id", "tls_class", "class_id", "tile_size_level0",
        "polygon_points_tile_original_json", "polygon_points_tile_clipped_json", "target_status",
        "source_xml", "object_index_0", "original_bbox_xmin", "original_bbox_ymin", "original_bbox_xmax", "original_bbox_ymax",
        "visible_bbox_xmin", "visible_bbox_ymin", "visible_bbox_xmax", "visible_bbox_ymax",
        "visible_polygon_area_px2", "original_polygon_area_px2", "visible_fraction", "is_truncated", "mask_area_px2", "mask_pixels_sample",
    ]
    target_path = data_root / f"{args.input_prefix}_target_map.csv"
    write_csv(target_path, targets, fields)
    exception_path = report_root / f"{args.report_prefix}_mask_target_exceptions.csv"
    write_csv(exception_path, exceptions, ["tile_id", "instance_id", "reason"])
    hard_fail = []
    if len(targets) != len(map_rows):
        hard_fail.append(f"target_row_count:{len(targets)}:{len(map_rows)}")
    if status_counts["INVALID_NO_VISIBLE_POLYGON"]:
        hard_fail.append(f"invalid_visible_polygons:{status_counts['INVALID_NO_VISIBLE_POLYGON']}")
    if sample_mask_count != sample_mask_nonempty:
        hard_fail.append(f"empty_sample_masks:{sample_mask_count - sample_mask_nonempty}")
    status = "PASS_WITH_LIMITATION" if not hard_fail else "FAIL"
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "tile_count": len(tile_rows),
        "input_annotation_map_rows": len(map_rows),
        "target_rows": len(targets),
        "target_status_counts": dict(status_counts),
        "sample_tile_count": len(sample_ids),
        "sample_instance_mask_count": sample_mask_count,
        "sample_nonempty_mask_count": sample_mask_nonempty,
        "hard_fail": hard_fail,
        "limitations": [
            "Clipped polygon targets are derived from the preserved XML contours; no rectangular pseudo-mask is used.",
            "Masks are rasterized on demand for the future detector dataset; this phase does not start training.",
            "Cell-level ground truth remains NOT FOUND.",
        ],
        "outputs": [str(target_path), str(exception_path), str(mask_dir)],
    }
    summary_path = report_root / f"{args.report_prefix}_mask_target_summary.json"
    (summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "# DeepTLS Phase 4 - Polygon Clip / Mask Target Audit",
        "",
        f"Audit time (UTC): {summary['generated_at_utc']}",
        f"Status: **{status}**",
        "",
        "## Results",
        "",
        f"- Input tile-to-instance rows: **{len(map_rows)}**; output target rows: **{len(targets)}**.",
        f"- Target status counts: **{dict(status_counts)}**.",
        f"- Sample instance masks: **{sample_mask_nonempty}/{sample_mask_count}** non-empty.",
        "- Original polygon points are preserved alongside clipped tile-local points.",
        "- Visible boxes are derived from clipped polygons only as Mask R-CNN target metadata; they do not replace the mask.",
        "",
        "## Limitations",
        "",
        "- This validates target geometry and on-demand rasterization, not detector training or model accuracy.",
        "- Cell-level ground truth remains NOT FOUND.",
        "",
        "## Outputs",
        "",
        f"- {target_path}",
        f"- {summary_path}",
        f"- {exception_path}",
        f"- {mask_dir}",
        "",
        "## Conclusion",
        "",
        f"**{status}** - polygon clipping and mask rasterization are validated for the raw-WSI positive tile plan.",
    ]
    (report_root / f"{args.report_prefix}_mask_target_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "targets": len(targets), "statuses": dict(status_counts), "sample_masks": sample_mask_nonempty, "hard_fail": hard_fail}, ensure_ascii=False))
    return 0 if status != "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())

