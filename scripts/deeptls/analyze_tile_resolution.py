#!/usr/bin/env python3
"""Quantify tile-size/model-input trade-offs from audited raw polygons."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.annotation_io import points, read_records
from deeptls.dataset import read_csv, resolve_raw_wsi
from deeptls.masks import polygon_area
from deeptls.tiling import centered_tile_origin
from deeptls.wsi import AslideWSI


def percentile(values: list[float], q: float) -> float | None:
    return None if not values else float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize(values: list[float]) -> dict[str, float | None]:
    return {f"p{q}": percentile(values, q) for q in (10, 25, 50, 75, 90)}


def bbox(row: dict[str, str]) -> tuple[float, float, float, float]:
    return (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"]))


def physical_properties(path: Path, old_root: Path) -> dict[str, str]:
    keys = (
        "openslide.mpp-x", "openslide.mpp-y", "openslide.objective-power",
        "aperio.MPP", "aperio.AppMag", "hamamatsu.SourceLens",
    )
    result = {key: "UNKNOWN" for key in keys}
    try:
        with AslideWSI(path, old_root) as reader:
            props = getattr(reader.slide, "properties", {}) or {}
            for key in keys:
                value = props.get(key)
                if value is not None and str(value).strip():
                    result[key] = str(value)
    except Exception as exc:
        result["read_error"] = f"{type(exc).__name__}:{exc}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--tile-sizes", default="1024,2048,4096,8192")
    parser.add_argument("--input-sizes", default="512,768,1024,1280")
    parser.add_argument("--property-sample-count", type=int, default=281)
    args = parser.parse_args()
    tile_sizes = [int(value) for value in args.tile_sizes.split(",") if value.strip()]
    input_sizes = [int(value) for value in args.input_sizes.split(",") if value.strip()]
    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    annotations = [row for row in read_records(data_root / "deeptls_annotation_records.csv") if row.get("record_status") == "PASS"]

    geometry = []
    for row in annotations:
        xmin, ymin, xmax, ymax = bbox(row)
        polygon = points(row)
        geometry.append({
            "instance_id": f"{row['wsi_id']}::{row['source_xml']}::{row['object_index_0']}",
            "wsi_id": row["wsi_id"],
            "split_v2": row["wsi_split_v2"],
            "tls_class": row["tls_class"],
            "width": xmax - xmin,
            "height": ymax - ymin,
            "shortest_side": min(xmax - xmin, ymax - ymin),
            "bbox_area": (xmax - xmin) * (ymax - ymin),
            "polygon_area": polygon_area(polygon),
            "bbox": (xmin, ymin, xmax, ymax),
        })

    geometry_summary = {
        "count": len(geometry),
        "width": summarize([item["width"] for item in geometry]),
        "height": summarize([item["height"] for item in geometry]),
        "shortest_side": summarize([item["shortest_side"] for item in geometry]),
        "polygon_area": summarize([item["polygon_area"] for item in geometry]),
        "bbox_area": summarize([item["bbox_area"] for item in geometry]),
        "by_class": {},
    }
    for class_name in sorted({item["tls_class"] for item in geometry}):
        subset = [item for item in geometry if item["tls_class"] == class_name]
        geometry_summary["by_class"][class_name] = {
            "count": len(subset),
            "shortest_side": summarize([item["shortest_side"] for item in subset]),
            "polygon_area": summarize([item["polygon_area"] for item in subset]),
        }

    candidates = []
    for tile_size in tile_sizes:
        full_count = 0
        full_by_class = Counter()
        for item in geometry:
            wsi = wsi_rows[item["wsi_id"]]
            width = int(float(wsi["wsi_width_level0"]))
            height = int(float(wsi["wsi_height_level0"]))
            xmin, ymin, xmax, ymax = item["bbox"]
            origin_x, origin_y = centered_tile_origin((xmin + xmax) / 2, (ymin + ymax) / 2, tile_size, width, height)
            is_full = xmin >= origin_x and ymin >= origin_y and xmax <= origin_x + tile_size and ymax <= origin_y + tile_size
            if is_full:
                full_count += 1
                full_by_class[item["tls_class"]] += 1
        for input_size in input_sizes:
            scale = input_size / tile_size
            effective = [item["shortest_side"] * scale for item in geometry]
            candidates.append({
                "tile_size_level0": tile_size,
                "model_input_size": input_size,
                "scale": scale,
                "whole_bbox_count": full_count,
                "whole_bbox_fraction": full_count / len(geometry) if geometry else 0.0,
                "whole_bbox_by_class": dict(full_by_class),
                "effective_shortest_side": summarize(effective),
                "effective_shortest_side_p10_ge_16": (percentile(effective, 10) or 0) >= 16,
                "effective_shortest_side_p10_ge_24": (percentile(effective, 10) or 0) >= 24,
            })

    properties = {}
    property_rows = list(wsi_rows.values())[: max(0, args.property_sample_count)]
    for row in property_rows:
        try:
            properties[row["wsi_id"]] = physical_properties(resolve_raw_wsi(args.old_root, row), args.old_root)
        except Exception as exc:
            properties[row["wsi_id"]] = {"read_error": f"{type(exc).__name__}:{exc}"}
    property_key_counts = Counter()
    for row in properties.values():
        for key, value in row.items():
            if key != "read_error":
                property_key_counts[(key, value)] += 1
    physical_summary = {
        "wsi_checked": len(properties),
        "property_value_counts": {f"{key}={value}": count for (key, value), count in property_key_counts.items()},
        "unknown_counts": {
            key: sum(row.get(key, "UNKNOWN") == "UNKNOWN" for row in properties.values())
            for key in ("openslide.mpp-x", "openslide.mpp-y", "openslide.objective-power", "aperio.MPP", "aperio.AppMag")
        },
    }
    result = {
        "status": "PASS_WITH_LIMITATION",
        "geometry": geometry_summary,
        "candidate_combinations": candidates,
        "physical_scale": physical_summary,
        "limitations": [
            "Whole-bbox coverage is simulated with centered candidate origins; it does not establish a final inference grid.",
            "Model input sizes are geometric candidates only until GPU benchmark results are added.",
            "Unknown MPP/objective properties remain UNKNOWN; no physical-scale equivalence is assumed.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "tile_resolution_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# DeepTLS tile / model-input resolution analysis",
        "",
        f"Status: **{result['status']}**",
        "",
        "## Original TLS geometry (level-0 pixels)",
        "",
        "| quantity | P10 | P25 | Median | P75 | P90 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("width", "height", "shortest_side", "polygon_area", "bbox_area"):
        stats = geometry_summary[key]
        lines.append(f"| {key} | {stats['p10']:.2f} | {stats['p25']:.2f} | {stats['p50']:.2f} | {stats['p75']:.2f} | {stats['p90']:.2f} |")
    lines.extend([
        "",
        "## Candidate combinations",
        "",
        "| tile | input | whole bbox | effective shortest P10 | P25 | median | P10≥16 | P10≥24 |",
        "|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ])
    for item in candidates:
        eff = item["effective_shortest_side"]
        lines.append(f"| {item['tile_size_level0']} | {item['model_input_size']} | {item['whole_bbox_fraction']:.4f} | {eff['p10']:.2f} | {eff['p25']:.2f} | {eff['p50']:.2f} | {item['effective_shortest_side_p10_ge_16']} | {item['effective_shortest_side_p10_ge_24']} |")
    lines.extend([
        "",
        "## Physical-scale metadata",
        "",
        f"Checked WSI: {physical_summary['wsi_checked']}; unknown counts: `{physical_summary['unknown_counts']}`.",
        "Unknown values are not imputed.",
    ])
    (report_root / "tile_resolution_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "geometry_count": len(geometry), "candidate_count": len(candidates), "physical": physical_summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

