#!/usr/bin/env python3
"""Build an annotation-centered raw-WSI RGB tile manifest for DeepTLS.

This is an experimental Phase 4 tile plan. It is intentionally independent
of the old H-Optimus H5 tissue grid. It records every original polygon and
flags polygons that cross a tile boundary; it does not clip or replace them
with pseudo-ground-truth boxes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.annotation_io import bbox_intersects_tile, center, points, polygon_touches_tile_edge, read_records, translated_points
from deeptls.masks import clip_polygon, polygon_area
from deeptls.tiling import centered_tile_origin, instance_id, sha256_rows, tile_id
from deeptls.wsi import AslideWSI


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


def resolve_path(old_root: Path, row: dict[str, str]) -> Path | None:
    for key in ("raw_wsi_link", "raw_wsi_target"):
        value = (row.get(key) or "").strip()
        if not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = old_root / candidate
        if candidate.exists():
            return candidate
    return None


def sample_tile_ids(tile_rows: list[dict[str, Any]], count: int) -> list[str]:
    if count <= 0:
        return []
    selected: list[str] = []
    ordered = sorted(tile_rows, key=lambda row: (row["split_v2"], row["wsi_id"], row["tile_id"]))
    for row in ordered:
        if row["tile_id"] not in selected:
            selected.append(row["tile_id"])
        if len(selected) >= count:
            break
    return selected


def choose_origin(ann: dict[str, str], width: int, height: int, tile_size: int) -> tuple[int, int, str]:
    center_x, center_y = center(ann)
    polygon = points(ann)
    origin_x, origin_y = centered_tile_origin(center_x, center_y, tile_size, width, height)
    has_vertex = any(
        origin_x <= point_x <= origin_x + tile_size
        and origin_y <= point_y <= origin_y + tile_size
        for point_x, point_y in polygon
    )
    if bbox_intersects_tile(ann, origin_x, origin_y, tile_size) and has_vertex:
        return origin_x, origin_y, "bbox_center"
    # A highly elongated or concave contour can have a bbox center in empty
    # space. Fall back to a real polygon vertex instead of dropping it.
    for anchor_x, anchor_y in polygon:
        origin_x, origin_y = centered_tile_origin(anchor_x, anchor_y, tile_size, width, height)
        if bbox_intersects_tile(ann, origin_x, origin_y, tile_size) and any(
            origin_x <= point_x <= origin_x + tile_size
            and origin_y <= point_y <= origin_y + tile_size
            for point_x, point_y in polygon
        ):
            return origin_x, origin_y, "polygon_vertex_fallback"
    raise ValueError("could not place a tile intersecting the preserved polygon")


def polygon_intersects_tile(ann: dict[str, str], origin_x: int, origin_y: int, tile_size: int) -> bool:
    """Return true only when the actual Polygon has a visible positive-area part."""

    if not bbox_intersects_tile(ann, origin_x, origin_y, tile_size):
        return False
    translated = translated_points(ann, origin_x, origin_y)
    clipped = clip_polygon(translated, tile_size, tile_size)
    return bool(clipped) and polygon_area(clipped) > 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter/DeepTLS"))
    parser.add_argument("--tile-size-level0", type=int, default=1024)
    parser.add_argument("--pad-value", type=int, default=255)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--output-prefix", default="deeptls_rgb_tile")
    parser.add_argument("--report-prefix", default="phase4")
    args = parser.parse_args()
    if args.tile_size_level0 <= 0 or not 0 <= args.pad_value <= 255:
        raise SystemExit("tile-size-level0 must be positive and pad-value must be 0..255")

    old_root = args.old_root
    deeptls_root = args.deeptls_root
    data_root = deeptls_root / "data/manifests/deeptls"
    report_root = deeptls_root / "reports/deeptls"
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    annotations = [row for row in read_records(data_root / "deeptls_annotation_records.csv") if row.get("record_status") == "PASS"]
    annotations_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        annotations_by_wsi[row["wsi_id"]].append(row)

    # First generate candidate origins from every annotated instance.  A
    # candidate is only a sampling origin; its target set must be reconstructed
    # from *all* annotations intersecting that tile, not just the anchor object.
    candidate_policies: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    tile_metadata: dict[tuple[str, int, int], dict[str, Any]] = {}
    exceptions: list[dict[str, Any]] = []
    annotation_map: list[dict[str, Any]] = []

    for wsi_id, wsi in sorted(wsi_rows.items()):
        try:
            width = int(float(wsi["wsi_width_level0"]))
            height = int(float(wsi["wsi_height_level0"]))
        except (KeyError, TypeError, ValueError) as exc:
            exceptions.append({"wsi_id": wsi_id, "reason": f"invalid_manifest_dimensions:{exc}"})
            continue
        source = resolve_path(old_root, wsi)
        if source is None:
            exceptions.append({"wsi_id": wsi_id, "reason": "raw_wsi_link_not_found"})
            continue
        for ann in annotations_by_wsi.get(wsi_id, []):
            origin_x, origin_y, anchor_policy = choose_origin(ann, width, height, args.tile_size_level0)
            key = (wsi_id, origin_x, origin_y)
            candidate_policies[key].add(anchor_policy)
            tile_metadata[key] = {
                "wsi_id": wsi_id,
                "split_v2": wsi.get("split_v2", ""),
                "raw_wsi_link": wsi.get("raw_wsi_link", ""),
                "raw_wsi_target": wsi.get("raw_wsi_target", ""),
                "source_extension": source.suffix.lower(),
                "wsi_width_level0": width,
                "wsi_height_level0": height,
                "tile_size_level0": args.tile_size_level0,
                "origin_x": origin_x,
                "origin_y": origin_y,
                "tile_anchor_policy": anchor_policy,
                "pad_value": args.pad_value,
                "tile_plan": "annotation_centered_raw_wsi",
                "legacy_h5_grid_used": False,
            }

    tile_groups: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for key, meta in tile_metadata.items():
        wsi_id, origin_x, origin_y = key
        visible = [
            ann
            for ann in annotations_by_wsi.get(wsi_id, [])
            if polygon_intersects_tile(ann, origin_x, origin_y, int(meta["tile_size_level0"]))
        ]
        if visible:
            tile_groups[key] = visible
            meta["tile_anchor_policy"] = ",".join(sorted(candidate_policies[key]))

    tile_rows: list[dict[str, Any]] = []
    for key in sorted(tile_groups):
        wsi_id, origin_x, origin_y = key
        anns = tile_groups[key]
        meta = tile_metadata[key]
        tile_name = tile_id(wsi_id, origin_x, origin_y, args.tile_size_level0)
        width = int(meta["wsi_width_level0"])
        height = int(meta["wsi_height_level0"])
        right_pad = max(0, origin_x + args.tile_size_level0 - width)
        bottom_pad = max(0, origin_y + args.tile_size_level0 - height)
        primary = sum(row["tls_class"] == "Primary TLS" for row in anns)
        secondary = sum(row["tls_class"] == "Secondary TLS" for row in anns)
        tile_rows.append({
            **meta,
            "tile_id": tile_name,
            "annotation_count": len(anns),
            "primary_count": primary,
            "secondary_count": secondary,
            "gt_instance_ids_json": json.dumps([instance_id(row) for row in anns], ensure_ascii=False, separators=(",", ":")),
            "gt_class_ids_json": json.dumps([int(row["class_id"]) for row in anns], separators=(",", ":")),
            "pad_left": 0,
            "pad_top": 0,
            "pad_right": right_pad,
            "pad_bottom": bottom_pad,
            "polygon_boundary_crossing_count": sum(polygon_touches_tile_edge(row, origin_x, origin_y, args.tile_size_level0) for row in anns),
        })
        for ann in anns:
            mapped_points = translated_points(ann, origin_x, origin_y)
            annotation_map.append({
                "tile_id": tile_name,
                "wsi_id": wsi_id,
                "split_v2": meta["split_v2"],
                "instance_id": instance_id(ann),
                "source_xml": ann["source_xml"],
                "object_index_0": ann["object_index_0"],
                "tls_class": ann["tls_class"],
                "class_id": ann["class_id"],
                "center_x_level0": center(ann)[0],
                "center_y_level0": center(ann)[1],
                "center_x_tile": center(ann)[0] - origin_x,
                "center_y_tile": center(ann)[1] - origin_y,
                "tile_anchor_policy": meta["tile_anchor_policy"],
                "polygon_points_level0_json": ann["polygon_points_json"],
                "polygon_points_tile_json": json.dumps(mapped_points, separators=(",", ":")),
                "polygon_touches_tile_edge": polygon_touches_tile_edge(ann, origin_x, origin_y, args.tile_size_level0),
                "bbox_intersects_tile": bbox_intersects_tile(ann, origin_x, origin_y, args.tile_size_level0),
            })

    tile_fields = [
        "tile_id", "wsi_id", "split_v2", "raw_wsi_link", "raw_wsi_target", "source_extension",
        "wsi_width_level0", "wsi_height_level0", "tile_size_level0", "origin_x", "origin_y",
        "pad_value", "pad_left", "pad_top", "pad_right", "pad_bottom", "tile_plan", "tile_anchor_policy",
        "legacy_h5_grid_used", "annotation_count", "primary_count", "secondary_count",
        "gt_instance_ids_json", "gt_class_ids_json", "polygon_boundary_crossing_count",
    ]
    map_fields = [
        "tile_id", "wsi_id", "split_v2", "instance_id", "source_xml", "object_index_0",
        "tls_class", "class_id", "center_x_level0", "center_y_level0", "center_x_tile",
        "center_y_tile", "tile_anchor_policy", "polygon_points_level0_json", "polygon_points_tile_json",
        "polygon_touches_tile_edge", "bbox_intersects_tile",
    ]
    tile_manifest = data_root / f"{args.output_prefix}_manifest.csv"
    annotation_manifest = data_root / f"{args.output_prefix}_annotation_map.csv"
    write_csv(tile_manifest, tile_rows, tile_fields)
    write_csv(annotation_manifest, annotation_map, map_fields)

    sample_dir = report_root / f"{args.report_prefix}_rgb_tile_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for old_sample in sample_dir.glob("*.png"):
        old_sample.unlink()
    by_tile = {row["tile_id"]: row for row in tile_rows}
    map_by_tile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in annotation_map:
        map_by_tile[row["tile_id"]].append(row)
    sample_results: list[dict[str, Any]] = []
    for selected in sample_tile_ids(tile_rows, max(0, args.sample_count)):
        row = by_tile[selected]
        source = resolve_path(old_root, wsi_rows[row["wsi_id"]])
        if source is None:
            sample_results.append({"tile_id": selected, "status": "FAIL", "error": "raw_wsi_link_not_found"})
            continue
        try:
            from PIL import ImageDraw

            with AslideWSI(source, old_root) as reader:
                image, padding = reader.read_rgb_tile(
                    int(row["origin_x"]), int(row["origin_y"]), args.tile_size_level0, pad_value=args.pad_value
                )
                draw = ImageDraw.Draw(image)
                for ann in map_by_tile[selected]:
                    points = json.loads(ann["polygon_points_tile_json"])
                    color = (40, 210, 80) if ann["tls_class"] == "Primary TLS" else (255, 160, 30)
                    if len(points) >= 2:
                        draw.line([(float(x), float(y)) for x, y in points] + [(float(points[0][0]), float(points[0][1]))], fill=color, width=3, joint="curve")
                draw.rectangle((0, 0, min(image.width, 800), 28), fill=(0, 0, 0))
                draw.text((6, 7), f"DeepTLS Phase 4 | {selected} | GT={len(map_by_tile[selected])}", fill=(255, 255, 255))
                output = sample_dir / f"{selected}.png"
                image.save(output, format="PNG", optimize=True)
                sample_results.append({"tile_id": selected, "status": "PASS", "output": str(output), "width": image.width, "height": image.height, **padding})
        except Exception as exc:
            sample_results.append({"tile_id": selected, "status": "FAIL", "error": f"{type(exc).__name__}:{exc}"})
    sample_csv = report_root / f"{args.report_prefix}_rgb_tile_samples.csv"
    write_csv(sample_csv, sample_results, ["tile_id", "status", "output", "width", "height", "pad_left", "pad_top", "pad_right", "pad_bottom", "visible_width", "visible_height", "error"])

    map_ids = {row["instance_id"] for row in annotation_map}
    expected_ids = {instance_id(row) for row in annotations}
    split_tile_counts = Counter(row["split_v2"] for row in tile_rows)
    split_instance_counts = Counter(row["split_v2"] for row in annotation_map)
    split_unique_instance_counts = Counter()
    for split in sorted({row["split_v2"] for row in annotation_map}):
        split_unique_instance_counts[split] = len({row["instance_id"] for row in annotation_map if row["split_v2"] == split})
    anchor_policy_counts = Counter(row["tile_anchor_policy"] for row in tile_rows)
    boundary_count = sum(int(row["polygon_boundary_crossing_count"]) for row in tile_rows)
    hard_fail: list[str] = []
    if len(annotations) != 2878:
        hard_fail.append(f"annotation_count_expected_2878_got_{len(annotations)}")
    if map_ids != expected_ids:
        hard_fail.append(f"annotation_map_instance_set_mismatch:{len(map_ids)}:{len(expected_ids)}")
    if any(row["status"] != "PASS" for row in sample_results):
        hard_fail.append("rgb_sample_read_failure")
    status = "PASS_WITH_LIMITATION" if not hard_fail else "FAIL"
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "old_root_read_only": str(old_root),
        "deeptls_root": str(deeptls_root),
        "tile_plan": "annotation_centered_raw_wsi",
        "tile_size_level0": args.tile_size_level0,
        "pad_value": args.pad_value,
        "parameters_are_paper_disclosed": False,
        "parameter_note": "Tile size and pad value are explicit experimental choices, not recovered paper parameters.",
        "wsi_count": len(wsi_rows),
        "annotation_count": len(annotations),
        "tile_count": len(tile_rows),
        "annotation_map_count": len(annotation_map),
        "annotation_instance_set_match": map_ids == expected_ids,
        "split_tile_counts": dict(split_tile_counts),
        "split_annotation_instance_counts": dict(split_instance_counts),
        "split_unique_annotation_instance_counts": dict(split_unique_instance_counts),
        "tile_anchor_policy_counts": dict(anchor_policy_counts),
        "polygon_boundary_crossing_annotation_count": boundary_count,
        "center_coverage_fraction": len(map_ids) / max(1, len(expected_ids)),
        "legacy_h5_grid_used": False,
        "sample_requested_count": max(0, args.sample_count),
        "sample_success_count": sum(result["status"] == "PASS" for result in sample_results),
        "sample_failure_count": sum(result["status"] != "PASS" for result in sample_results),
        "hard_fail": hard_fail,
        "limitations": [
            "This manifest is positive/annotation-centered only; it is not a full negative/tissue grid and is not yet a complete detector training sampler.",
            "Each candidate tile target set is reconstructed from every audited XML Polygon whose bbox intersects the tile.",
            "Tile size, pad value, and annotation-centered sampling are experimental choices because the paper does not disclose the complete tiling protocol.",
            "Polygon points are preserved and translated; polygons crossing tile boundaries are flagged but not clipped until the mask-target builder is validated.",
            "Cell-level ground truth is NOT FOUND, so Cell Mask R-CNN training remains incomplete.",
        ],
        "tile_manifest_sha256": hashlib.sha256(tile_manifest.read_bytes()).hexdigest(),
        "annotation_manifest_sha256": hashlib.sha256(annotation_manifest.read_bytes()).hexdigest(),
        "outputs": [str(tile_manifest), str(annotation_manifest), str(sample_csv), str(sample_dir)],
    }
    summary_path = report_root / f"{args.report_prefix}_summary.json"
    (summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "# DeepTLS Phase 4 - Raw WSI RGB Tile Plan Audit",
        "",
        f"Audit time (UTC): {summary['generated_at_utc']}",
        f"Status: **{status}**",
        "",
        "## Scope",
        "",
        f"Old project was read only: {old_root}. The tile manifest and samples are written only below {deeptls_root}.",
        "This phase creates a raw-WSI annotation-centered RGB tile plan. It does not reuse the legacy H5 tissue grid, H-Optimus embeddings, or silent all-white read fallback.",
        "",
        "## Results",
        "",
        f"- WSI: **{len(wsi_rows)}**; TLS annotations: **{len(annotations)}**.",
        f"- Unique positive-centered RGB tiles: **{len(tile_rows)}**; tile-to-instance map rows: **{len(annotation_map)}**.",
        f"- Instance set coverage: **{len(map_ids)}/{len(expected_ids)}** ({summary['center_coverage_fraction']:.6f}).",
        f"- Split tile counts: **{dict(split_tile_counts)}**; split instance counts: **{dict(split_instance_counts)}**.",
        f"- Tile anchor policies: **{dict(anchor_policy_counts)}**.",
        f"- Polygons crossing a tile boundary: **{boundary_count}** annotations; original points remain preserved and translated.",
        f"- RGB sample reads: **{summary['sample_success_count']}/{summary['sample_requested_count']}**.",
        "",
        "## Explicit reader policy",
        "",
        "The reader clips every request to the WSI intersection, reads that intersection with Aslide, then pastes it into a fixed RGB canvas with the configured pad value. A read failure raises an error; it is never silently replaced by an all-white tile.",
        "",
        "## Limitations",
        "",
        "- This is a positive/annotation-centered plan, not yet a full detector sampler with validated negatives.",
        "- Tile size and padding are explicit experiment settings, not paper-recovered parameters.",
        "- Polygon clipping and instance-mask rasterization are the next target-building gate.",
        "- Cell-level ground truth remains NOT FOUND.",
        "",
        "## Outputs",
        "",
        f"- {tile_manifest}",
        f"- {annotation_manifest}",
        f"- {summary_path}",
        f"- {sample_csv}",
        f"- {sample_dir}",
        "",
        "## Conclusion",
        "",
        f"**{status}** - raw-WSI RGB positive tile planning and instance coverage are validated; negative sampling and mask-target clipping remain later gates.",
    ]
    report_path = report_root / f"{args.report_prefix}_tiling_audit.md"
    (report_path).write_text("\n".join(report) + "\n", encoding="utf-8")
    write_csv(report_root / f"{args.report_prefix}_tile_exceptions.csv", exceptions, ["wsi_id", "reason"])
    print(json.dumps({"status": status, "wsi": len(wsi_rows), "annotations": len(annotations), "tiles": len(tile_rows), "map_rows": len(annotation_map), "samples": summary["sample_success_count"], "exceptions": len(exceptions), "hard_fail": hard_fail}, ensure_ascii=False))
    return 0 if status != "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())

