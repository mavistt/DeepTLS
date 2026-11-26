#!/usr/bin/env python3
"""DeepTLS Phase 2: read-only XML schema and geometry audit.

The old project is an input only.  All generated artifacts are written below
the independent DeepTLS directory.  The parser intentionally keeps the point
list from every XML object; a bbox is derived only as an audit summary and is
never treated as the ground-truth mask.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


EXPECTED_LABELS = {"Primary TLS": 0, "Secondary TLS": 1}
POINT_TAG = "point"


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].strip().lower()


def norm_label(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").replace("\ufeff", "").strip())


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def parse_float(value: Any) -> float | None:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def safe_number(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def polygon_area(points: list[list[float]]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
        / 2.0
    )


def fingerprint(label: str, points: list[list[float]]) -> str:
    payload = json_compact({"label": label, "points": points}).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def extract_points(bndbox: ET.Element) -> tuple[list[list[float]], list[str]]:
    points: list[list[float]] = []
    errors: list[str] = []
    point_nodes = [node for node in list(bndbox) if local_name(node.tag) == POINT_TAG]
    if not point_nodes:
        errors.append("no_point_children")
        return points, errors
    for point_index, node in enumerate(point_nodes, start=1):
        children = {local_name(child.tag): (child.text or "").strip() for child in list(node)}
        x = parse_float(children.get("x"))
        y = parse_float(children.get("y"))
        if x is None or y is None:
            errors.append(f"point_{point_index}_missing_or_nonfinite_xy")
            continue
        points.append([x, y])
    if len(points) != len(point_nodes):
        errors.append("point_count_reduced_by_invalid_xy")
    return points, errors


def source_identifiers(root: ET.Element) -> tuple[set[str], set[str], set[str]]:
    object_attributes: set[str] = set()
    child_tags: set[str] = set()
    identifier_fields: set[str] = set()
    for node in root.iter():
        tag = local_name(node.tag)
        if tag == "object":
            object_attributes.update(str(key).lower() for key in node.attrib)
        child_tags.add(tag)
        for key in node.attrib:
            key_norm = str(key).lower()
            if key_norm in {"id", "instance_id", "tls_id", "object_id", "uuid"} or key_norm.endswith("_id"):
                identifier_fields.add(key_norm)
        if tag in {"id", "instance_id", "tls_id", "object_id", "uuid"} or tag.endswith("_id"):
            identifier_fields.add(tag)
    return object_attributes, child_tags, identifier_fields


def bbox_iou(left: dict[str, Any], right: dict[str, Any]) -> tuple[float, float, float]:
    ix0 = max(float(left["xmin"]), float(right["xmin"]))
    iy0 = max(float(left["ymin"]), float(right["ymin"]))
    ix1 = min(float(left["xmax"]), float(right["xmax"]))
    iy1 = min(float(left["ymax"]), float(right["ymax"]))
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_left = max(0.0, float(left["xmax"]) - float(left["xmin"])) * max(
        0.0, float(left["ymax"]) - float(left["ymin"])
    )
    area_right = max(0.0, float(right["xmax"]) - float(right["xmin"])) * max(
        0.0, float(right["ymax"]) - float(right["ymin"])
    )
    union = area_left + area_right - intersection
    return (intersection / union if union > 0 else 0.0, intersection, union)


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:150]


def resolve_source_path(old_root: Path, row: dict[str, str]) -> Path | None:
    for key in ("raw_wsi_link", "raw_wsi_target"):
        value = (row.get(key) or "").strip()
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = old_root / path
        if path.exists():
            return path
    return None


def choose_overlay_ids(
    old_root: Path,
    records_by_wsi: dict[str, list[dict[str, Any]]],
    wsi_rows: dict[str, dict[str, str]],
    target: int = 20,
) -> list[str]:
    selected: list[str] = []
    preferred_suffixes = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn"}

    def add(wsi_id: str) -> None:
        if wsi_id in records_by_wsi and wsi_id not in selected and resolve_source_path(old_root, wsi_rows.get(wsi_id, {})):
            selected.append(wsi_id)

    def prioritize(paths: list[str]) -> list[str]:
        def sort_key(wsi_id: str) -> tuple[int, str]:
            source = resolve_source_path(old_root, wsi_rows.get(wsi_id, {}))
            preferred = source is not None and source.suffix.lower() in preferred_suffixes
            return (0 if preferred else 1, wsi_id)

        return sorted(paths, key=sort_key)

    ordered = prioritize(sorted(records_by_wsi, key=lambda item: (-len(records_by_wsi[item]), item)))
    coexist = [item for item in ordered if {row["tls_class"] for row in records_by_wsi[item]} >= set(EXPECTED_LABELS)]
    small = [
        item
        for item in ordered
        if any(row.get("small_bbox_any_le_64") == "True" for row in records_by_wsi[item])
    ]
    edge = [
        item
        for item in ordered
        if any("outside_wsi" in (row.get("edge_flags") or "") for row in records_by_wsi[item])
    ]
    for group in (coexist, small, edge, ordered):
        for item in prioritize(group):
            add(item)
            if len(selected) >= target:
                return selected
    return selected[:target]


def render_overlays(
    old_root: Path,
    out_dir: Path,
    selected_ids: list[str],
    records_by_wsi: dict[str, list[dict[str, Any]]],
    wsi_rows: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        import openslide  # type: ignore
        from PIL import ImageDraw  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-specific
        return successes, [{"wsi_id": "", "error": f"overlay_dependencies_unavailable:{type(exc).__name__}:{exc}"}]

    out_dir.mkdir(parents=True, exist_ok=True)
    for wsi_id in selected_ids:
        source = resolve_source_path(old_root, wsi_rows.get(wsi_id, {}))
        if source is None:
            failures.append({"wsi_id": wsi_id, "error": "raw_wsi_link_not_found"})
            continue
        slide = None
        try:
            slide = openslide.OpenSlide(str(source))
            thumbnail = slide.get_thumbnail((1800, 1400)).convert("RGB")
            draw = ImageDraw.Draw(thumbnail)
            width, height = slide.dimensions
            sx = thumbnail.width / float(width)
            sy = thumbnail.height / float(height)
            for row in records_by_wsi[wsi_id]:
                points = json.loads(row["polygon_points_json"])
                scaled = [(float(x) * sx, float(y) * sy) for x, y in points]
                color = (40, 200, 80) if row["tls_class"] == "Primary TLS" else (255, 155, 30)
                if len(scaled) >= 3:
                    draw.line(scaled + [scaled[0]], fill=color, width=3, joint="curve")
                elif scaled:
                    x, y = scaled[0]
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
                label_x = min(max(float(row["xmin"]) * sx, 0), thumbnail.width - 1)
                label_y = min(max(float(row["ymin"]) * sy, 0), thumbnail.height - 1)
                draw.text((label_x, label_y), f"{row['source_bndbox_index']}:{row['class_id']}", fill=color)
            draw.rectangle((0, 0, min(thumbnail.width, 680), 24), fill=(0, 0, 0))
            draw.text((6, 5), f"DeepTLS Phase 2 | {wsi_id} | objects={len(records_by_wsi[wsi_id])}", fill=(255, 255, 255))
            output = out_dir / f"{safe_filename(wsi_id)}.png"
            thumbnail.save(output, format="PNG", optimize=True)
            successes.append({"wsi_id": wsi_id, "source": str(source), "output": str(output), "objects": len(records_by_wsi[wsi_id])})
        except Exception as exc:  # pragma: no cover - depends on WSI backend
            failures.append({"wsi_id": wsi_id, "source": str(source), "error": f"{type(exc).__name__}:{exc}"})
        finally:
            if slide is not None:
                try:
                    slide.close()
                except Exception:
                    pass
    return successes, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--deeptls-root", type=Path, required=True)
    parser.add_argument("--overlay-count", type=int, default=20)
    args = parser.parse_args()

    old_root = args.old_root
    deeptls_root = args.deeptls_root
    annotation_root = old_root / "data/TLS_Instance_Clean_v1/annotations"
    phase1_manifest = deeptls_root / "data/manifests/deeptls/deeptls_wsi_manifest.csv"
    old_annotation_manifest = old_root / "data/TLS_Instance_Clean_v1/annotation_manifest.csv"
    output_records = deeptls_root / "data/manifests/deeptls/deeptls_annotation_records.csv"
    report_root = deeptls_root / "reports/deeptls"
    report_root.mkdir(parents=True, exist_ok=True)

    wsi_rows = {row.get("wsi_id", ""): row for row in read_csv(phase1_manifest) if row.get("wsi_id")}
    xml_paths = sorted(annotation_root.rglob("*.xml")) if annotation_root.exists() else []
    records: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    schema_roots: Counter[str] = Counter()
    object_tag_counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    xml_object_counts: Counter[str] = Counter()
    empty_xml: list[str] = []
    parse_errors: list[dict[str, Any]] = []
    object_attributes: set[str] = set()
    child_tags: set[str] = set()
    identifier_fields: set[str] = set()

    for xml_path in xml_paths:
        wsi_id = xml_path.parent.name
        relative_xml = str(xml_path.relative_to(annotation_root).as_posix())
        try:
            root = ET.parse(xml_path).getroot()
        except Exception as exc:
            error = {"wsi_id": wsi_id, "source_xml": xml_path.name, "xml_path": str(xml_path), "reason": f"xml_parse_error:{type(exc).__name__}:{exc}"}
            exceptions.append(error)
            parse_errors.append(error)
            continue
        schema_roots[local_name(root.tag)] += 1
        attrs, tags, ids = source_identifiers(root)
        object_attributes.update(attrs)
        child_tags.update(tags)
        identifier_fields.update(ids)
        for node in root.iter():
            object_tag_counts[local_name(node.tag)] += 1
        object_nodes = [node for node in list(root) if local_name(node.tag) == "object"]
        xml_object_counts[wsi_id] += len(object_nodes)
        if not object_nodes:
            empty_xml.append(relative_xml)
        for object_index, object_node in enumerate(object_nodes):
            raw_name = norm_label(next((child.text for child in list(object_node) if local_name(child.tag) == "name"), ""))
            labels[raw_name] += 1
            bndboxes = [child for child in list(object_node) if local_name(child.tag) == "bndbox"]
            if not bndboxes:
                row = {
                    "record_status": "INVALID",
                    "wsi_id": wsi_id,
                    "annotation_dir": str(xml_path.parent.relative_to(old_root).as_posix()),
                    "source_xml": xml_path.name,
                    "xml_relative_path": relative_xml,
                    "object_index_0": object_index,
                    "source_bndbox_index": object_index + 1,
                    "raw_name": raw_name,
                    "tls_class": raw_name,
                    "class_id": EXPECTED_LABELS.get(raw_name, -1),
                    "object_attributes_json": json_compact(dict(object_node.attrib)),
                    "bndbox_attributes_json": "{}",
                    "geometry_type": "NOT_FOUND",
                    "point_count": 0,
                    "polygon_points_json": "[]",
                    "xmin": "",
                    "ymin": "",
                    "xmax": "",
                    "ymax": "",
                    "bbox_width_px": "",
                    "bbox_height_px": "",
                    "polygon_area_px2": "",
                    "fingerprint": "",
                    "invalid_reasons": "no_bndbox",
                    "wsi_split_v2": wsi_rows.get(wsi_id, {}).get("split_v2", ""),
                    "wsi_width_level0": wsi_rows.get(wsi_id, {}).get("wsi_width_level0", ""),
                    "wsi_height_level0": wsi_rows.get(wsi_id, {}).get("wsi_height_level0", ""),
                    "edge_flags": "",
                    "small_bbox_any_le_64": "",
                    "small_bbox_both_le_64": "",
                }
                records.append(row)
                exceptions.append({"wsi_id": wsi_id, "source_xml": xml_path.name, "object_index_0": object_index, "reason": "no_bndbox"})
                continue
            if len(bndboxes) > 1:
                exceptions.append({"wsi_id": wsi_id, "source_xml": xml_path.name, "object_index_0": object_index, "reason": f"multiple_bndbox_children:{len(bndboxes)}"})
            bndbox = bndboxes[0]
            points, point_errors = extract_points(bndbox)
            reasons = list(point_errors)
            if raw_name not in EXPECTED_LABELS:
                reasons.append("unknown_label")
            if len(points) < 3:
                reasons.append("insufficient_polygon_points")
            area = polygon_area(points)
            if len(points) >= 3 and area <= 0:
                reasons.append("nonpositive_polygon_area")
            if points:
                xmin = min(point[0] for point in points)
                ymin = min(point[1] for point in points)
                xmax = max(point[0] for point in points)
                ymax = max(point[1] for point in points)
                bbox_width = xmax - xmin
                bbox_height = ymax - ymin
            else:
                xmin = ymin = xmax = ymax = bbox_width = bbox_height = None
                reasons.append("no_valid_points")
            if bbox_width is not None and bbox_width <= 0:
                reasons.append("zero_bbox_width")
            if bbox_height is not None and bbox_height <= 0:
                reasons.append("zero_bbox_height")
            wsi = wsi_rows.get(wsi_id, {})
            width = parse_float(wsi.get("wsi_width_level0"))
            height = parse_float(wsi.get("wsi_height_level0"))
            edge_flags: list[str] = []
            if points and width is not None and height is not None:
                if xmin < 0 or ymin < 0 or xmax > width or ymax > height:
                    edge_flags.append("outside_wsi")
                if xmin <= 0:
                    edge_flags.append("touch_left")
                if ymin <= 0:
                    edge_flags.append("touch_top")
                if xmax >= width:
                    edge_flags.append("touch_right")
                if ymax >= height:
                    edge_flags.append("touch_bottom")
            record_status = "PASS" if not reasons else "INVALID"
            row = {
                "record_status": record_status,
                "wsi_id": wsi_id,
                "annotation_dir": str(xml_path.parent.relative_to(old_root).as_posix()),
                "source_xml": xml_path.name,
                "xml_relative_path": relative_xml,
                "object_index_0": object_index,
                "source_bndbox_index": object_index + 1,
                "raw_name": raw_name,
                "tls_class": raw_name,
                "class_id": EXPECTED_LABELS.get(raw_name, -1),
                "object_attributes_json": json_compact(dict(object_node.attrib)),
                "bndbox_attributes_json": json_compact(dict(bndbox.attrib)),
                "geometry_type": "polygon" if len(points) >= 3 else "insufficient_points",
                "point_count": len(points),
                "polygon_points_json": json_compact(points),
                "xmin": safe_number(xmin),
                "ymin": safe_number(ymin),
                "xmax": safe_number(xmax),
                "ymax": safe_number(ymax),
                "bbox_width_px": safe_number(bbox_width),
                "bbox_height_px": safe_number(bbox_height),
                "polygon_area_px2": safe_number(area),
                "fingerprint": fingerprint(raw_name, points) if points else "",
                "invalid_reasons": ";".join(sorted(set(reasons))),
                "wsi_split_v2": wsi.get("split_v2", ""),
                "wsi_width_level0": wsi.get("wsi_width_level0", ""),
                "wsi_height_level0": wsi.get("wsi_height_level0", ""),
                "edge_flags": ";".join(edge_flags),
                "small_bbox_any_le_64": str(bool(bbox_width is not None and bbox_height is not None and (bbox_width <= 64 or bbox_height <= 64))),
                "small_bbox_both_le_64": str(bool(bbox_width is not None and bbox_height is not None and bbox_width <= 64 and bbox_height <= 64)),
            }
            records.append(row)
            if reasons:
                exceptions.append({"wsi_id": wsi_id, "source_xml": xml_path.name, "object_index_0": object_index, "reason": ";".join(sorted(set(reasons)))})

    records_by_wsi: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("record_status") == "PASS":
            records_by_wsi[row["wsi_id"]].append(row)

    fieldnames = [
        "record_status", "wsi_id", "annotation_dir", "source_xml", "xml_relative_path", "object_index_0", "source_bndbox_index",
        "raw_name", "tls_class", "class_id", "object_attributes_json", "bndbox_attributes_json", "geometry_type", "point_count",
        "polygon_points_json", "xmin", "ymin", "xmax", "ymax", "bbox_width_px", "bbox_height_px", "polygon_area_px2",
        "fingerprint", "invalid_reasons", "wsi_split_v2", "wsi_width_level0", "wsi_height_level0", "edge_flags",
        "small_bbox_any_le_64", "small_bbox_both_le_64",
    ]
    write_csv(output_records, records, fieldnames)

    # Exact duplicate and cross-check diagnostics.
    fingerprint_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("fingerprint"):
            fingerprint_groups[row["fingerprint"]].append(row)
    duplicate_groups = {key: value for key, value in fingerprint_groups.items() if len(value) > 1}
    old_records = read_csv(old_annotation_manifest)
    raw_fps = Counter(row["fingerprint"] for row in records if row.get("fingerprint"))
    old_fps = Counter(row.get("Fingerprint", "") for row in old_records if row.get("Fingerprint"))
    raw_geometry_keys = Counter(row["polygon_points_json"] for row in records if row.get("polygon_points_json") not in {None, "", "[]"})
    old_geometry_keys = Counter(
        json_compact(json.loads(row["Polygon_Points_JSON"]))
        for row in old_records
        if row.get("Polygon_Points_JSON")
    )
    phase1_mismatch: list[dict[str, Any]] = []
    phase1_counts: Counter[tuple[str, str]] = Counter()
    for row in records:
        if row.get("record_status") == "PASS":
            phase1_counts[(row["wsi_id"], row["tls_class"])] += 1
    for wsi_id, wsi in wsi_rows.items():
        for label, key in (("Primary TLS", "primary_tls_count"), ("Secondary TLS", "secondary_tls_count")):
            expected = wsi.get(key, "")
            actual = phase1_counts[(wsi_id, label)]
            if expected and int(float(expected)) != actual:
                phase1_mismatch.append({"wsi_id": wsi_id, "class": label, "expected": expected, "actual": actual})

    overlap_rows: list[dict[str, Any]] = []
    overlap_count = 0
    for wsi_id, wsi_records in sorted(records_by_wsi.items()):
        for left, right in itertools.combinations(wsi_records, 2):
            iou, intersection, union = bbox_iou(left, right)
            if intersection > 0:
                overlap_count += 1
            if iou >= 0.5:
                overlap_rows.append({
                    "wsi_id": wsi_id,
                    "left_source_xml": left["source_xml"],
                    "left_object_index_0": left["object_index_0"],
                    "left_class": left["tls_class"],
                    "left_fingerprint": left["fingerprint"],
                    "right_source_xml": right["source_xml"],
                    "right_object_index_0": right["object_index_0"],
                    "right_class": right["tls_class"],
                    "right_fingerprint": right["fingerprint"],
                    "bbox_iou": f"{iou:.8f}",
                    "intersection_area_px2": f"{intersection:.3f}",
                    "union_area_px2": f"{union:.3f}",
                })
    write_csv(
        report_root / "phase2_overlap_pairs.csv",
        overlap_rows,
        ["wsi_id", "left_source_xml", "left_object_index_0", "left_class", "left_fingerprint", "right_source_xml", "right_object_index_0", "right_class", "right_fingerprint", "bbox_iou", "intersection_area_px2", "union_area_px2"],
    )
    write_csv(report_root / "annotation_exceptions.csv", exceptions, ["wsi_id", "source_xml", "xml_path", "object_index_0", "reason"])

    selected_ids = choose_overlay_ids(old_root, records_by_wsi, wsi_rows, target=max(0, args.overlay_count))
    overlay_dir = report_root / "phase2_overlays"
    overlay_successes, overlay_failures = render_overlays(old_root, overlay_dir, selected_ids, records_by_wsi, wsi_rows)
    write_csv(report_root / "phase2_overlay_index.csv", overlay_successes, ["wsi_id", "source", "output", "objects"])
    write_csv(report_root / "phase2_overlay_exceptions.csv", overlay_failures, ["wsi_id", "source", "error"])

    class_counts = Counter(row.get("tls_class", "") for row in records)
    invalid_counts = Counter(reason for row in records for reason in (row.get("invalid_reasons", "") or "").split(";") if reason)
    small_any = sum(row.get("small_bbox_any_le_64") == "True" for row in records)
    small_both = sum(row.get("small_bbox_both_le_64") == "True" for row in records)
    edge_count = sum(bool(row.get("edge_flags")) for row in records)
    hard_fail: list[str] = []
    if len(xml_paths) != 562:
        hard_fail.append(f"xml_file_count_expected_562_got_{len(xml_paths)}")
    if sum(class_counts.values()) != 2878:
        hard_fail.append(f"raw_object_count_expected_2878_got_{sum(class_counts.values())}")
    if parse_errors:
        hard_fail.append(f"xml_parse_errors_{len(parse_errors)}")
    if phase1_mismatch:
        hard_fail.append(f"phase1_count_mismatches_{len(phase1_mismatch)}")
    if old_records and raw_geometry_keys != old_geometry_keys:
        hard_fail.append("parser_geometry_multiset_differs_from_old_annotation_manifest")
    status = "PASS_WITH_LIMITATION" if not hard_fail else "FAIL"
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "old_root_read_only": str(old_root),
        "deeptls_root": str(deeptls_root),
        "annotation_root": str(annotation_root),
        "xml_file_count": len(xml_paths),
        "empty_xml_file_count": len(empty_xml),
        "empty_xml_examples": empty_xml[:20],
        "xml_parse_error_count": len(parse_errors),
        "raw_object_count": len(records),
        "valid_polygon_record_count": sum(row.get("record_status") == "PASS" and row.get("geometry_type") == "polygon" for row in records),
        "invalid_record_count": sum(row.get("record_status") != "PASS" for row in records),
        "class_counts": dict(sorted(class_counts.items())),
        "schema_root_tags": dict(sorted(schema_roots.items())),
        "object_tag_counts": dict(sorted(object_tag_counts.items())),
        "raw_labels": dict(sorted(labels.items())),
        "object_attribute_names": sorted(object_attributes),
        "all_child_tags": sorted(child_tags),
        "explicit_instance_identifier_fields": sorted(identifier_fields),
        "cell_level_ground_truth": "NOT FOUND (raw XML labels are TLS-level only; no cell/tumor/lymphocyte labels detected)",
        "polygon_semantics": "Point contours are preserved. BBox extrema are derived audit fields only; bndbox is not treated as rectangular ground truth.",
        "duplicate_exact_fingerprint_group_count": len(duplicate_groups),
        "duplicate_exact_record_count": sum(len(group) for group in duplicate_groups.values()),
        "parser_vs_old_manifest_record_count": len(old_records),
        "parser_vs_old_manifest_geometry_multiset_match": bool(old_records) and raw_geometry_keys == old_geometry_keys,
        "parser_vs_old_manifest_fingerprint_multiset_match": bool(old_records) and raw_fps == old_fps,
        "phase1_wsi_class_count_mismatch_count": len(phase1_mismatch),
        "positive_bbox_overlap_pair_count": overlap_count,
        "bbox_iou_ge_0_5_pair_count": len(overlap_rows),
        "small_bbox_any_le_64_count": small_any,
        "small_bbox_both_le_64_count": small_both,
        "edge_flag_record_count": edge_count,
        "overlay_requested_count": max(0, args.overlay_count),
        "overlay_selected_count": len(selected_ids),
        "overlay_success_count": len(overlay_successes),
        "overlay_failure_count": len(overlay_failures),
        "hard_fail": hard_fail,
        "limitations": [
            "No cell-level ground-truth labels were found in the raw XML; Cell Mask R-CNN supervision is therefore not established.",
            "No explicit TLS instance identifier field was found in the XML schema; source XML/object index and polygon fingerprint are retained as provenance keys.",
            "Patient metadata remains unavailable in Phase 1, so the split grouping is still the historical filename-prefix grouping.",
        ],
        "output_records": str(output_records),
        "output_overlap_pairs": str(report_root / "phase2_overlap_pairs.csv"),
        "output_overlays": str(overlay_dir),
    }
    (report_root / "phase2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# DeepTLS Phase 2 — Raw XML Schema / Polygon Geometry Audit",
        "",
        f"Audit time (UTC): {summary['generated_at_utc']}",
        f"Status: **{status}**",
        "",
        "## Scope",
        "",
        f"Old project was read only: `{old_root}`.",
        f"Independent outputs were written only below: `{deeptls_root}`.",
        "The parser keeps each XML point contour and derives bbox extrema only for diagnostics; it does not create rectangular pseudo-masks or cell labels.",
        "",
        "## Confirmed XML schema",
        "",
        f"- XML files: **{len(xml_paths)}**; empty XML files: **{len(empty_xml)}**.",
        f"- Root tags: `{dict(schema_roots)}`.",
        "- Object structure: `object -> name + bndbox -> point -> x/y`.",
        f"- Raw object records: **{len(records)}**; valid polygon records: **{summary['valid_polygon_record_count']}**.",
        f"- Raw labels: `{dict(sorted(labels.items()))}`.",
        f"- Object attribute names: `{sorted(object_attributes) or 'NOT FOUND'}`.",
        f"- Explicit instance identifier fields: `{sorted(identifier_fields) or 'NOT FOUND'}`.",
        "",
        "## Reconciliation",
        "",
        f"- Phase 1 WSI class-count mismatches: **{len(phase1_mismatch)}**.",
        f"- Independent parser vs old annotation manifest canonical point multiset: **{'MATCH' if summary['parser_vs_old_manifest_geometry_multiset_match'] else 'NOT FOUND / MISMATCH'}**.",
        f"- The independent fingerprint includes a documented label+point payload and is not required to equal the old project's opaque `Fingerprint` hash: **{'same' if summary['parser_vs_old_manifest_fingerprint_multiset_match'] else 'different / not used as a failure'}**.",
        f"- Exact duplicate fingerprint groups: **{len(duplicate_groups)}** groups / **{summary['duplicate_exact_record_count']}** records.",
        f"- Positive bbox-overlap pairs: **{overlap_count}**; bbox IoU >= 0.5 pairs: **{len(overlap_rows)}** (diagnostic only; not a claim that polygons overlap).",
        f"- Records with any bbox side <=64 px: **{small_any}**; both sides <=64 px: **{small_both}**.",
        f"- Records touching or outside known WSI bounds: **{edge_count}**.",
        "",
        "## Ground-truth availability",
        "",
        "- TLS-level polygon-like contours: **FOUND** for the parsed Primary/Secondary TLS objects.",
        "- Cell-level labels for tumor cells / lymphocytes / other cells: **NOT FOUND** in the raw XML audit. Cell Mask R-CNN training cannot be declared reproducible from these files alone.",
        "- Explicit TLS instance IDs: **NOT FOUND**; source XML, object index, and polygon fingerprint are kept for traceability.",
        "",
        "## Visual audit",
        "",
        f"- Requested overlays: {summary['overlay_requested_count']}; selected: {summary['overlay_selected_count']}; successfully rendered: {summary['overlay_success_count']}; failures: {summary['overlay_failure_count']}.",
        f"- Overlay directory: `{overlay_dir}`.",
        "",
        "## Limitations / next gate",
        "",
        "- The XML wrapper is named `bndbox`, but its child points form polygon-like contours; rectangular bbox conversion is explicitly not used as a replacement mask.",
        "- Cell-level GT is absent from the discovered XML labels. The next implementation gate may proceed with TLS-level geometry and RGB/WSI alignment, but Cell Mask R-CNN must remain marked incomplete unless an independently verified cell annotation source is found.",
        "- Patient metadata is unavailable, so the historical filename-prefix split grouping remains provisional as recorded in Phase 1.",
        "",
        "## Outputs",
        "",
        f"- `{output_records}`",
        f"- `{report_root / 'annotation_exceptions.csv'}`",
        f"- `{report_root / 'phase2_overlap_pairs.csv'}`",
        f"- `{report_root / 'phase2_summary.json'}`",
        f"- `{report_root / 'phase2_overlays'}`",
        "",
        "## Conclusion",
        "",
        f"**{status}** — raw TLS contour parsing and reconciliation are complete, with the cell-level supervision limitation explicitly preserved.",
    ]
    (report_root / "phase2_annotation_audit.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "xml_files": len(xml_paths), "objects": len(records), "classes": dict(class_counts), "exceptions": len(exceptions), "overlays": len(overlay_successes), "hard_fail": hard_fail}, ensure_ascii=False))
    return 0 if status != "FAIL" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

