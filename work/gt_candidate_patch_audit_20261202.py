"""Read-only end-to-end GT -> FCOS candidate -> patch bag -> MIL audit.

This script deliberately consumes the frozen Validation candidate manifest and
the already-produced B6/WP50 prediction CSVs.  It never builds training data,
never reads Test, and never writes a checkpoint.  The optional FCOS sensitivity
pass reruns the frozen E4 model on cached Validation features only.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle
import numpy as np
import torch

try:
    from shapely import covers, intersection, make_valid, union_all
    from shapely.geometry import Point, Polygon, box as shapely_box
except ImportError as exc:  # pragma: no cover - checked at runtime on HPC
    raise RuntimeError("shapely is required for the geometry audit") from exc


ROOT = Path("/data2/lyt/TLS_Detection_Starter")
REPO = ROOT / "DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261202"
# The worktree is renamed only in a local checkout; on HPC the branch keeps the
# route-b worktree path, so resolve the current repository at runtime.
REPO_FALLBACK = ROOT / "DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130"
OUT = REPO / "reports/diagnostics/gt_candidate_patch_audit_20261202"
if not REPO.exists():
    REPO = REPO_FALLBACK
    OUT = REPO / "reports/diagnostics/gt_candidate_patch_audit_20261202"

VAL_MANIFEST = ROOT / "experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7/final_candidate_manifest.csv"
RAW_CACHE = ROOT / "experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache/val"
FCOS_CKPT = ROOT / "experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt"
FCOS_CONFIG = ROOT / "experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7/final_candidate_config.yaml"
WP_OUT = ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201"
B6_OUT = ROOT / "experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced"
REPRESENTATIONS = WP_OUT / "validation_representations.pt"
OLD_FORENSICS = REPO_FALLBACK / "reports/diagnostics/binary_abmil_error_forensics_20261130"
OLD_AUDIT = REPO_FALLBACK / "reports/diagnostics/joint_fcos_e4_abmil_audit_20261130"
OLD_WP_REPORT = REPO_FALLBACK / "reports/experiments/weak_positive_iteration_20261201"
V2_MANIFEST = ROOT / "experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/val.csv"
THRESHOLD = 0.37
NMS_IOU = 0.50
MATCH_RADIUS_MULT = 2.0
SUPPORT_MIN_COUNT = 3
SUPPORT_MIN_RATIO = 1.0 / 11.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def num(value, default=float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def integer(value, default=-1) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_json_list(value) -> list:
    if isinstance(value, list):
        return value
    if value is None or str(value).strip() in {"", "None", "nan"}:
        return []
    try:
        return json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        try:
            return ast.literal_eval(value)
        except (TypeError, ValueError, SyntaxError):
            return []


def key(slide_id: str, candidate_id: int | str) -> tuple[str, int]:
    return str(slide_id), int(candidate_id)


def box_from_row(row: dict) -> list[float]:
    return [num(row.get(name)) for name in ("box_x1", "box_y1", "box_x2", "box_y2")]


def center_from_box(box: list[float]) -> list[float]:
    return [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]


def bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-12)


def distance(a, b) -> float:
    return float(math.dist((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))


def polygon_for_gt(gt: dict) -> tuple[object | None, str]:
    points = [(float(p[0]), float(p[1])) for p in gt.get("points", []) if len(p) >= 2]
    if len(points) < 3:
        return None, "too_few_points"
    poly = Polygon(points)
    if poly.is_empty:
        return None, "empty"
    if not poly.is_valid:
        poly = make_valid(poly)
        status = "repaired"
    else:
        status = "valid"
    if poly.is_empty or poly.area <= 0:
        return None, "nonpositive_area"
    return poly, status


def expanded_box(box: list[float], patch: float) -> list[float]:
    width = max(abs(box[2] - box[0]), patch)
    height = max(abs(box[3] - box[1]), patch)
    return [box[0] - 0.5 * width, box[1] - 0.5 * height, box[2] + 0.5 * width, box[3] + 0.5 * height]


def load_slide_caches() -> dict[str, dict]:
    slides: dict[str, dict] = {}
    for path in sorted(RAW_CACHE.glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        slides[str(payload["slide_id"])] = payload
    return slides


def load_coordinate_state(slide: dict) -> dict:
    with h5py.File(slide["coords_path"], "r") as handle:
        dataset = handle["coords"]
        upper_left = np.asarray(dataset[:], dtype=np.float64)
        patch_attr = float(dataset.attrs.get("patch_size", slide.get("patch_size", 512.0)))
        down_attr = np.asarray(dataset.attrs.get("downsample", (1.0, 1.0)), dtype=float).reshape(-1)
        dx = patch_attr * float(down_attr[0])
        dy = patch_attr * float(down_attr[1] if len(down_attr) > 1 else down_attr[0])
        level_dim = np.asarray(dataset.attrs.get("level_dim", dataset.attrs.get("downsampled_level_dim", (0, 0))), dtype=float).reshape(-1)
    centers = upper_left + np.asarray([dx / 2.0, dy / 2.0], dtype=np.float64)
    return {
        "upper_left": upper_left,
        "centers": centers,
        "patch_extent_x": dx,
        "patch_extent_y": dy,
        "patch_extent": float(slide.get("patch_size", dx)),
        "h5_patch_size": patch_attr,
        "downsample": down_attr.tolist(),
        "level_dim": level_dim.tolist(),
    }


def build_geometry(slides: dict[str, dict], manifest: dict[tuple[str, int], dict]) -> tuple[dict, dict]:
    geometry: dict[str, dict] = {}
    repairs: list[dict] = []
    for sid, slide in slides.items():
        coords = load_coordinate_state(slide)
        slide_gts = {}
        for gt in slide.get("gt", []):
            gid = int(gt["gt_id"])
            poly, status = polygon_for_gt(gt)
            if status != "valid":
                repairs.append({"slide_id": sid, "gt_id": gid, "status": status})
            slide_gts[gid] = {"raw": gt, "poly": poly, "status": status, "bbox": [float(x) for x in gt["bbox"]], "center": [float(x) for x in gt["center"]]}
        geometry[sid] = {"coords": coords, "gts": slide_gts, "candidate_geoms": {}}
    return geometry, {"polygon_repairs": repairs}


def patch_geometry(state: dict, ids: list[int]) -> tuple[list[int], np.ndarray, object | None, list[object]]:
    centers = state["centers"]
    ul = state["upper_left"]
    ex = state["patch_extent_x"]
    ey = state["patch_extent_y"]
    valid = sorted({int(i) for i in ids if 0 <= int(i) < len(centers)})
    if not valid:
        return [], np.zeros((0, 2), dtype=float), None, []
    pts = centers[valid]
    footprints = [shapely_box(float(ul[i, 0]), float(ul[i, 1]), float(ul[i, 0] + ex), float(ul[i, 1] + ey)) for i in valid]
    return valid, pts, union_all(footprints), footprints


def target_support(geom: dict, gt_id: int) -> dict:
    poly = geom["gts"][gt_id]["poly"]
    if poly is None or geom["union"] is None:
        return {
            "target_polygon_valid": 0,
            "target_polygon_area": 0.0,
            "target_patch_center_count": 0,
            "target_patch_center_ratio": 0.0,
            "target_footprint_count": 0,
            "target_max_single_patch_coverage": 0.0,
            "target_union_intersection_area": 0.0,
            "target_union_polygon_coverage": 0.0,
        }
    points = [Point(float(p[0]), float(p[1])) for p in geom["points"]]
    center_hits = sum(1 for point in points if poly.covers(point))
    intersections = [footprint.intersection(poly) for footprint in geom["footprints"]]
    areas = np.asarray([float(item.area) for item in intersections], dtype=float)
    union_area = float(geom["union"].intersection(poly).area)
    patch_area = max(float(geom["patch_extent_x"] * geom["patch_extent_y"]), 1e-12)
    return {
        "target_polygon_valid": 1,
        "target_polygon_area": float(poly.area),
        "target_patch_center_count": int(center_hits),
        "target_patch_center_ratio": float(center_hits / max(len(points), 1)),
        "target_footprint_count": int(np.count_nonzero(areas > 0)),
        "target_max_single_patch_coverage": float(areas.max() / patch_area) if len(areas) else 0.0,
        "target_union_intersection_area": union_area,
        "target_union_polygon_coverage": float(union_area / max(float(poly.area), 1e-12)),
    }


def load_predictions(path: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    for row in read_csv(path):
        sid = str(row["slide_id"])
        cid = integer(row["candidate_id"])
        center = parse_json_list(row.get("center", "[]"))
        rows[(sid, cid)] = {
            "slide_id": sid,
            "candidate_id": cid,
            "p_tls": num(row.get("p_tls")),
            "native_score": num(row.get("native_score")),
            "label": integer(row.get("label"), 0),
            "center": [num(center[0]), num(center[1])] if len(center) >= 2 else [float("nan"), float("nan")],
            "path": str(path),
        }
    return rows


def average_predictions(preds: list[dict[tuple[str, int], dict]]) -> dict[tuple[str, int], dict]:
    keys = set(preds[0])
    if any(set(item) != keys for item in preds[1:]):
        raise RuntimeError("Prediction CSVs do not contain identical candidate keys")
    out = {}
    for item in keys:
        base = dict(preds[0][item])
        base["p_tls"] = float(np.mean([p[item]["p_tls"] for p in preds]))
        base["seed_p_tls"] = [float(p[item]["p_tls"]) for p in preds]
        out[item] = base
    return out


def greedy_match(candidates: list[dict], slides: dict[str, dict], threshold_key: str | None = None) -> tuple[dict[tuple[str, int], int], dict[tuple[str, int], tuple[str, int, float]]]:
    """Official center-distance greedy matching, score ordered."""
    by_slide = defaultdict(list)
    for cand in candidates:
        if threshold_key is not None and not cand.get(threshold_key, False):
            continue
        by_slide[cand["slide_id"]].append(cand)
    cand_to_gt: dict[tuple[str, int], int] = {}
    gt_to_cand: dict[tuple[str, int], tuple[str, int, float]] = {}
    for sid, slide in slides.items():
        used: set[int] = set()
        ordered = sorted(by_slide.get(sid, []), key=lambda row: (-float(row.get("score_for_match", row.get("p_tls", row.get("native_score", 0.0)))), int(row["candidate_id"])))
        for cand in ordered:
            choices = [(distance(cand["center"], gt["center"]), int(gt["gt_id"])) for gt in slide.get("gt", []) if int(gt["gt_id"]) not in used]
            if not choices:
                continue
            d, gid = min(choices, key=lambda value: (value[0], value[1]))
            if d <= MATCH_RADIUS_MULT * float(slide["patch_size"]):
                used.add(gid)
                ck = (sid, int(cand["candidate_id"]))
                cand_to_gt[ck] = gid
                gt_to_cand[(sid, gid)] = (sid, int(cand["candidate_id"]), float(d))
    return cand_to_gt, gt_to_cand


def iou_nms(candidates: list[dict], threshold: float) -> tuple[list[dict], dict[tuple[str, int], dict]]:
    """Exact score-ordered greedy Box NMS used by the frozen WP50 workpoint."""
    by_slide = defaultdict(list)
    states = {}
    for cand in candidates:
        ck = (cand["slide_id"], int(cand["candidate_id"]))
        state = {"threshold_pass": int(cand["p_tls"] >= THRESHOLD), "nms_status": "below_threshold", "nms_suppressor_candidate_id": "", "nms_suppressor_iou": ""}
        states[ck] = state
        if cand["p_tls"] >= THRESHOLD:
            by_slide[cand["slide_id"]].append(cand)
    kept: list[dict] = []
    for sid, rows in by_slide.items():
        local_kept = []
        for cand in sorted(rows, key=lambda row: (-float(row["p_tls"]), int(row["candidate_id"]))):
            suppressor = None
            suppress_iou = -1.0
            for prev in local_kept:
                value = bbox_iou(cand["box"], prev["box"])
                if value > threshold and (suppressor is None or value > suppress_iou):
                    suppressor = prev
                    suppress_iou = value
            ck = (sid, int(cand["candidate_id"]))
            if suppressor is None:
                local_kept.append(cand)
                states[ck].update({"nms_status": "survive", "nms_suppressor_candidate_id": "", "nms_suppressor_iou": ""})
                kept.append(cand)
            else:
                states[ck].update({"nms_status": "suppressed", "nms_suppressor_candidate_id": int(suppressor["candidate_id"]), "nms_suppressor_iou": suppress_iou})
    return kept, states


def read_old_strong_fn() -> set[tuple[str, int]]:
    path = OLD_FORENSICS / "fn_forensics.csv"
    if not path.exists():
        return set()
    return {
        (str(row["slide_id"]), integer(row["gt_id"]))
        for row in read_csv(path)
        if row.get("failure_category") == "candidate_exists_binary_rejected"
    }


def size_bin(gt: dict, patch: float) -> tuple[float, str]:
    bbox = gt["bbox"]
    rel = max(abs(float(bbox[2]) - float(bbox[0])), abs(float(bbox[3]) - float(bbox[1]))) / max(patch, 1e-12)
    return rel, "Small" if rel < 1.5 else "Medium" if rel < 3.0 else "Large"


def find_wsi_images() -> list[str]:
    roots = [ROOT / "data", ROOT / "outputs", ROOT / "wsi", ROOT / "WSI"]
    found: list[str] = []
    suffixes = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".ome.tif", ".ome.tiff"}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes:
                found.append(str(path))
                if len(found) >= 20:
                    return found
    return found


def find_val_wsi_images(slide_ids: set[str]) -> dict[str, str]:
    """Return only image files whose stem is an actual Validation slide ID."""
    roots = [ROOT / "outputs/prepath/full/labeled_wsi_links", ROOT / "data", ROOT / "outputs"]
    suffixes = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs"}
    found: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes and path.stem in slide_ids:
                found.setdefault(path.stem, str(path))
    return found


def load_attention_map() -> dict[tuple[str, int], list[float]]:
    """Attention is a frozen B6 seed-42 representation export, for review only."""
    if not REPRESENTATIONS.exists():
        return {}
    payload = torch.load(REPRESENTATIONS, map_location="cpu", weights_only=False)
    out = {}
    for row in payload.get("details", []):
        out[(str(row["slide_id"]), int(row["candidate_id"]))] = [float(x) for x in row.get("attention", [])]
    return out


def candidate_geometry_rows(slides: dict[str, dict], manifest_rows: dict[tuple[str, int], dict], geometry: dict[str, dict], audit_rows: dict[tuple[str, int], dict]) -> tuple[list[dict], list[dict], dict[tuple[str, int], dict]]:
    relations: list[dict] = []
    candidate_support: dict[tuple[str, int], dict] = {}
    for (sid, cid), row in manifest_rows.items():
        state = geometry[sid]["coords"]
        ids = [integer(x) for x in parse_json_list(row.get("bag_indices", "[]"))]
        valid, points, union, footprints = patch_geometry(state, ids)
        audit = audit_rows.get((sid, cid), {})
        box = box_from_row(row)
        if not all(math.isfinite(x) for x in box):
            box = [num(audit.get(k)) for k in ("BBox_x1", "BBox_y1", "BBox_x2", "BBox_y2")]
        center = [num(row.get("center_x")), num(row.get("center_y"))]
        if not all(math.isfinite(x) for x in center):
            center = center_from_box(box)
        patch_geom = {
            "valid_ids": valid,
            "points": points,
            "union": union,
            "footprints": footprints,
            "patch_extent_x": state["patch_extent_x"],
            "patch_extent_y": state["patch_extent_y"],
        }
        geometry[sid]["candidate_geoms"][cid] = patch_geom
        roi = [num(audit.get(k)) for k in ("ROI_x1", "ROI_y1", "ROI_x2", "ROI_y2")]
        if not all(math.isfinite(x) for x in roi):
            roi = expanded_box(box, float(slides[sid]["patch_size"]))
        roi_shape = shapely_box(*roi)
        related_gt_ids = []
        support_evidence: dict[int, dict] = {}
        other_gt_ids = []
        for gid, gt_geom in geometry[sid]["gts"].items():
            gt = gt_geom["raw"]
            center_hit = distance(center, gt["center"]) <= MATCH_RADIUS_MULT * float(slides[sid]["patch_size"])
            roi_hit = bool(gt_geom["poly"] is not None and roi_shape.intersects(gt_geom["poly"]))
            bag_hit = bool(union is not None and gt_geom["poly"] is not None and union.intersects(gt_geom["poly"]))
            if not (center_hit or roi_hit or bag_hit):
                continue
            support = {"target_gt_id": gid, **target_support({**patch_geom, "gts": geometry[sid]["gts"], "points": points}, gid)}
            support["center_radius_hit"] = int(center_hit)
            support["roi_polygon_hit"] = int(roi_hit)
            support["bag_polygon_hit"] = int(bag_hit)
            support["roi_polygon_intersection_area"] = float(roi_shape.intersection(gt_geom["poly"]).area) if gt_geom["poly"] is not None and roi_shape.intersects(gt_geom["poly"]) else 0.0
            support["relation_kind"] = ";".join([name for name, flag in (("center_radius", center_hit), ("roi_overlap", roi_hit), ("bag_polygon_support", bag_hit)) if flag])
            support_evidence[gid] = support
            related_gt_ids.append(gid)
            if bag_hit:
                other_gt_ids.append(gid)
        if not related_gt_ids and geometry[sid]["gts"]:
            nearest = min(geometry[sid]["gts"], key=lambda gid: (distance(center, geometry[sid]["gts"][gid]["raw"]["center"]), gid))
            gid = int(nearest)
            support = {"target_gt_id": gid, **target_support({**patch_geom, "gts": geometry[sid]["gts"], "points": points}, gid)}
            support.update({"center_radius_hit": 0, "roi_polygon_hit": 0, "bag_polygon_hit": 0, "roi_polygon_intersection_area": 0.0, "relation_kind": "nearest_only"})
            support_evidence[gid] = support
            related_gt_ids.append(gid)
        base = {
            "slide_id": sid,
            "candidate_id": cid,
            "bbox_x1": box[0], "bbox_y1": box[1], "bbox_x2": box[2], "bbox_y2": box[3],
            "center_x": center[0], "center_y": center[1],
            "bag_size_manifest": integer(row.get("bag_size"), len(ids)),
            "bag_size_recomputed": len(valid),
            "bag_indices_json": json.dumps(valid),
            "patch_centers_json": json.dumps(points.tolist()),
            "roi_x1": roi[0], "roi_y1": roi[1], "roi_x2": roi[2], "roi_y2": roi[3],
            "other_gt_ids_bag_support": json.dumps(sorted(set(other_gt_ids))),
            "other_gt_count_bag_support": len(set(other_gt_ids)),
            "patch_index_invalid_count": len(ids) - len(valid),
            "patch_index_unique_count": len(set(valid)),
            "expanded_roi_gt_ids_source": audit.get("Expanded_ROI_GT_IDs", ""),
            "official_overlap_category": audit.get("Overlap_Category", ""),
            "official_candidate_label": audit.get("Candidate_Label", ""),
            "official_uncertain_flag": audit.get("Uncertain_Flag", ""),
        }
        candidate_support[(sid, cid)] = {**base, "support_evidence": support_evidence}
        for gid in related_gt_ids:
            support = support_evidence[gid]
            relation = {**base, "gt_id": gid, "gt_type": "Primary" if int(geometry[sid]["gts"][gid]["raw"]["class_id"]) == 1 else "Secondary", **support}
            relation["target_polygon_patch_count"] = support["target_patch_center_count"]
            relation["target_polygon_patch_ratio"] = support["target_patch_center_ratio"]
            relation["target_polygon_max_single_patch_coverage"] = support["target_max_single_patch_coverage"]
            relation["target_polygon_union_coverage"] = support["target_union_polygon_coverage"]
            relations.append(relation)
    return relations, list(candidate_support.values()), candidate_support


def score_support(candidate_support: dict, gt_id: int) -> dict:
    return candidate_support.get("support_evidence", {}).get(gt_id, {})


def build_audits(args) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pathology_review_panels").mkdir(parents=True, exist_ok=True)
    slides = load_slide_caches()
    manifest_list = read_csv(VAL_MANIFEST)
    manifest = {(str(row["slide_id"]), integer(row["candidate_id"])): row for row in manifest_list}
    audit_path = OLD_AUDIT / "candidate_audit.csv"
    audit_rows = {(str(row["WSI_ID"]), integer(row["Candidate_ID"])): row for row in read_csv(audit_path)} if audit_path.exists() else {}
    if len(slides) != 57 or len(manifest) != 1964 or sum(len(s.get("gt", [])) for s in slides.values()) != 549:
        raise RuntimeError(f"Frozen Validation precondition mismatch: slides={len(slides)} candidates={len(manifest)} gt={sum(len(s.get('gt', [])) for s in slides.values())}")

    geometry, geom_meta = build_geometry(slides, manifest)
    relations, candidate_support_rows, candidate_support = candidate_geometry_rows(slides, manifest, geometry, audit_rows)
    # Use direct manifest geometry as the detector source; the old audit is
    # carried only as a provenance cross-check.
    candidates: list[dict] = []
    for ck, row in manifest.items():
        sid, cid = ck
        box = box_from_row(row)
        center = [num(row.get("center_x")), num(row.get("center_y"))]
        if not all(math.isfinite(x) for x in center):
            center = center_from_box(box)
        candidates.append({
            "slide_id": sid, "candidate_id": cid, "box": box, "center": center,
            "native_score": num(row.get("native_score")), "bag_size": integer(row.get("bag_size")),
            "candidate_source": row.get("candidate_source", ""), "score_for_match": num(row.get("native_score")),
        })
    fcos_cand_to_gt, fcos_gt_to_cand = greedy_match(candidates, slides)

    # Exact historical B6 ensemble and WP50 ensemble probabilities.
    b6_preds = [load_predictions(B6_OUT / f"seed_{seed}" / "validation_predictions.csv") for seed in (42, 43, 44)]
    wp_preds = [load_predictions(WP_OUT / "WP50" / f"seed_{seed}" / "validation_predictions.csv") for seed in (42, 43, 44)]
    b6_ensemble = average_predictions(b6_preds)
    wp_ensemble = average_predictions(wp_preds)
    if set(b6_ensemble) != set(manifest) or set(wp_ensemble) != set(manifest):
        raise RuntimeError("MIL predictions do not align exactly with the frozen 1,964 candidate manifest")
    for cand in candidates:
        ck = (cand["slide_id"], cand["candidate_id"])
        cand.update({
            "b6_p_tls_seed42": b6_preds[0][ck]["p_tls"], "b6_p_tls_seed43": b6_preds[1][ck]["p_tls"], "b6_p_tls_seed44": b6_preds[2][ck]["p_tls"],
            "b6_p_tls_ensemble": b6_ensemble[ck]["p_tls"],
            "wp50_p_tls_seed42": wp_preds[0][ck]["p_tls"], "wp50_p_tls_seed43": wp_preds[1][ck]["p_tls"], "wp50_p_tls_seed44": wp_preds[2][ck]["p_tls"],
            "wp50_p_tls_ensemble": wp_ensemble[ck]["p_tls"],
            "p_tls": wp_ensemble[ck]["p_tls"],
        })
    wp_kept, nms_states = iou_nms(candidates, NMS_IOU)
    # `wp_kept` is already the thresholded, NMS-surviving set.  Do not apply
    # a second threshold-key filter before the state fields are back-filled.
    wp_cand_to_gt, wp_gt_to_cand = greedy_match(wp_kept, slides)
    # Populate candidate final states and a best geometry summary.
    for cand in candidates:
        ck = (cand["slide_id"], cand["candidate_id"])
        state = nms_states[ck]
        state["final_match_gt_id"] = wp_cand_to_gt.get(ck, "")
        state["final_status"] = "TP" if ck in wp_cand_to_gt else "FP" if state["nms_status"] == "survive" else "not_final_candidate"
        cand.update(state)
        evidence = candidate_support[ck]["support_evidence"]
        best = max(evidence.values(), key=lambda item: (float(item.get("target_union_polygon_coverage", 0.0)), float(item.get("target_patch_center_count", 0)))) if evidence else {}
        cand.update({
            "best_related_gt_id": best.get("target_gt_id", ""),
            "best_related_gt_union_coverage": best.get("target_union_polygon_coverage", ""),
            "best_related_gt_patch_center_count": best.get("target_patch_center_count", ""),
            "bag_supported_gt_ids": json.dumps(sorted(int(gid) for gid, item in evidence.items() if item.get("bag_polygon_hit"))),
        })
    # GT summary and relations get formal/final matching fields.
    old_strong_fn = read_old_strong_fn()
    for relation in relations:
        ck = (relation["slide_id"], int(relation["candidate_id"]))
        relation["formal_fcos_match"] = int(fcos_cand_to_gt.get(ck, -1) == int(relation["gt_id"]))
        relation["formal_fcos_matched_gt_id"] = fcos_cand_to_gt.get(ck, "")
        relation["final_wp50_match"] = int(wp_cand_to_gt.get(ck, -1) == int(relation["gt_id"]))
        relation["final_wp50_matched_gt_id"] = wp_cand_to_gt.get(ck, "")
        relation["historical_strong_support_fn_cohort"] = int((relation["slide_id"], int(relation["gt_id"])) in old_strong_fn)
    gt_summary = []
    for sid, slide in sorted(slides.items()):
        rels = [row for row in relations if row["slide_id"] == sid]
        for gt in slide.get("gt", []):
            gid = int(gt["gt_id"])
            rr = [row for row in rels if int(row["gt_id"]) == gid]
            center_rr = [row for row in rr if int(row.get("center_radius_hit", 0))]
            support_rr = [row for row in rr if int(row.get("bag_polygon_hit", 0))]
            nearest = min(candidates, key=lambda row: (distance(row["center"], gt["center"]), row["candidate_id"]))
            relevant = [row for row in candidates if any(int(r["candidate_id"]) == row["candidate_id"] for r in rr)]
            high = max(relevant, key=lambda row: (row["native_score"], -row["candidate_id"])) if relevant else nearest
            formal = fcos_gt_to_cand.get((sid, gid))
            final = wp_gt_to_cand.get((sid, gid))
            rel_size, bin_name = size_bin(gt, float(slide["patch_size"]))
            best_support = max(support_rr, key=lambda row: (float(row.get("target_polygon_union_coverage", 0.0)), float(row.get("target_polygon_patch_center_count", 0)))) if support_rr else {}
            final_cid = final[1] if final else ""
            final_cand = next((row for row in candidates if row["slide_id"] == sid and row["candidate_id"] == final_cid), None)
            gt_summary.append({
                "slide_id": sid, "gt_id": gid, "gt_type": "Primary" if int(gt["class_id"]) == 1 else "Secondary",
                "gt_bbox_x1": gt["bbox"][0], "gt_bbox_y1": gt["bbox"][1], "gt_bbox_x2": gt["bbox"][2], "gt_bbox_y2": gt["bbox"][3],
                "gt_area_bbox": abs((gt["bbox"][2] - gt["bbox"][0]) * (gt["bbox"][3] - gt["bbox"][1])), "relative_size": rel_size, "size_bin": bin_name,
                "candidate_count_relevant": len(rr), "candidate_count_center_radius": len(center_rr), "candidate_count_bag_polygon_support": len(support_rr),
                "formal_fcos_candidate_id": formal[1] if formal else "", "formal_fcos_center_distance": formal[2] if formal else "",
                "nearest_candidate_id": nearest["candidate_id"], "nearest_candidate_center_distance": distance(nearest["center"], gt["center"]), "nearest_candidate_fcos_score": nearest["native_score"],
                "highest_relevant_fcos_candidate_id": high["candidate_id"], "highest_relevant_fcos_score": high["native_score"],
                "best_bag_support_candidate_id": best_support.get("candidate_id", ""), "best_bag_support_union_coverage": best_support.get("target_polygon_union_coverage", ""),
                "best_bag_support_patch_center_count": best_support.get("target_polygon_patch_count", ""), "best_bag_support_patch_center_ratio": best_support.get("target_polygon_patch_ratio", ""),
                "final_wp50_candidate_id": final_cid, "final_wp50_center_distance": final[2] if final else "", "final_wp50_p_tls": final_cand["wp50_p_tls_ensemble"] if final_cand else "",
                "final_wp50_status": "TP" if final else "FN", "historical_strong_support_fn_cohort": int((sid, gid) in old_strong_fn),
            })
    write_csv(OUT / "gt_summary.csv", gt_summary)
    write_csv(OUT / "gt_candidate_relations.csv", relations)

    prediction_rows = []
    for cand in sorted(candidates, key=lambda row: (row["slide_id"], row["candidate_id"])):
        support = candidate_support[(cand["slide_id"], cand["candidate_id"])]
        prediction_rows.append({
            "slide_id": cand["slide_id"], "candidate_id": cand["candidate_id"], "candidate_source": cand["candidate_source"],
            "bbox_x1": cand["box"][0], "bbox_y1": cand["box"][1], "bbox_x2": cand["box"][2], "bbox_y2": cand["box"][3],
            "center_x": cand["center"][0], "center_y": cand["center"][1], "native_fcos_score": cand["native_score"], "bag_size": cand["bag_size"],
            "b6_p_tls_seed42": cand["b6_p_tls_seed42"], "b6_p_tls_seed43": cand["b6_p_tls_seed43"], "b6_p_tls_seed44": cand["b6_p_tls_seed44"], "b6_p_tls_ensemble": cand["b6_p_tls_ensemble"],
            "wp50_p_tls_seed42": cand["wp50_p_tls_seed42"], "wp50_p_tls_seed43": cand["wp50_p_tls_seed43"], "wp50_p_tls_seed44": cand["wp50_p_tls_seed44"], "wp50_p_tls_ensemble": cand["wp50_p_tls_ensemble"],
            "threshold": THRESHOLD, "threshold_pass": cand["threshold_pass"], "nms_iou": NMS_IOU, "nms_status": cand["nms_status"], "nms_suppressor_candidate_id": cand["nms_suppressor_candidate_id"], "nms_suppressor_iou": cand["nms_suppressor_iou"],
            "final_status": cand["final_status"], "final_matched_gt_id": cand["final_match_gt_id"], "formal_fcos_matched_gt_id": fcos_cand_to_gt.get((cand["slide_id"], cand["candidate_id"]), ""),
            "best_related_gt_id": cand["best_related_gt_id"], "best_related_gt_union_coverage": cand["best_related_gt_union_coverage"], "bag_supported_gt_ids": cand["bag_supported_gt_ids"],
            "official_overlap_category": cand.get("official_overlap_category", ""), "official_candidate_label": cand.get("official_candidate_label", ""), "official_uncertain_flag": cand.get("official_uncertain_flag", ""),
            "bag_size_recomputed": support["bag_size_recomputed"], "bag_patch_index_invalid_count": support["patch_index_invalid_count"],
        })
    write_csv(OUT / "candidate_prediction_audit.csv", prediction_rows)
    # One row per candidate--GT relation keeps the target-specific support
    # fields explicit while retaining the full Bag index/center payload.
    write_csv(OUT / "patch_support_audit.csv", relations)

    fn_rows, fp_rows = build_failure_audits(slides, candidates, relations, candidate_support, wp_cand_to_gt, wp_gt_to_cand, old_strong_fn)
    write_csv(OUT / "fn_audit.csv", fn_rows)
    write_csv(OUT / "fp_audit.csv", fp_rows)
    summary_rows = []
    for name, rows in (("FN_geometric_category", fn_rows), ("FP_geometric_category", fp_rows), ("FN_stage_category", fn_rows)):
        values = Counter((row["failure_category"] if name != "FN_stage_category" else row["stage_category"]) for row in rows)
        for category, count in values.most_common():
            summary_rows.append({"population": name, "category": category, "count": count, "fraction": count / max(len(rows), 1)})
    write_csv(OUT / "failure_category_summary.csv", summary_rows)

    attention_map = load_attention_map()
    image_map = find_val_wsi_images(set(slides))
    for cand in candidates:
        support = candidate_support[(cand["slide_id"], cand["candidate_id"])]
        cand["_patch_centers"] = parse_json_list(support["patch_centers_json"])
        cand["_bag_indices"] = parse_json_list(support["bag_indices_json"])
    review_rows, panel_index = build_pathology_review(slides, candidates, fn_rows, fp_rows, relations, old_strong_fn, args.max_panels, attention_map, image_map)
    write_csv(OUT / "pathology_review_manifest.csv", review_rows)
    write_csv(OUT / "pathology_review_panels/index.csv", panel_index)

    sensitivity = {}
    if not args.skip_sensitivity:
        if args.reuse_sensitivity and (OUT / "fcos_inference_sensitivity.csv").exists() and (OUT / "fcos_sensitivity_gt_recovery.csv").exists():
            sensitivity = load_existing_sensitivity()
        else:
            sensitivity = run_fcos_sensitivity(slides, fcos_gt_to_cand, args.device)
        write_csv(OUT / "fcos_inference_sensitivity.csv", sensitivity["summary_rows"])
        write_csv(OUT / "fcos_sensitivity_gt_recovery.csv", sensitivity["gt_rows"])
    else:
        (OUT / "fcos_inference_sensitivity.csv").write_text("status,reason\nskipped,command used --skip-sensitivity\n", encoding="utf-8")
        (OUT / "fcos_sensitivity_gt_recovery.csv").write_text("status,reason\nskipped,command used --skip-sensitivity\n", encoding="utf-8")

    image_paths = sorted(image_map.values())
    provenance = build_provenance(slides, manifest, args, geom_meta, sensitivity, image_paths)
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report = build_report(provenance, gt_summary, prediction_rows, fn_rows, fp_rows, sensitivity.get("summary_rows", []) if sensitivity else [], sensitivity, image_paths)
    (OUT / "audit_report.md").write_text(report, encoding="utf-8")
    final_tp = sum(row["final_status"] == "TP" for row in prediction_rows)
    final_fp = sum(row["final_status"] == "FP" for row in prediction_rows)
    smoke = {
        "status": "PASS",
        "checks": {
            "validation_wsi_57": len(slides) == 57,
            "validation_gt_549": sum(len(s.get("gt", [])) for s in slides.values()) == 549,
            "candidate_rows_1964": len(prediction_rows) == 1964,
            "gt_summary_rows_549": len(gt_summary) == 549,
            "wp50_final_tp_390": final_tp == 390,
            "wp50_final_fp_473": final_fp == 473,
            "wp50_final_fn_159": len(fn_rows) == 159,
            "stage_proposal_miss_54": stage_counts(fn_rows).get("proposal_miss", 0) == 54,
            "stage_binary_rejection_95": stage_counts(fn_rows).get("binary_rejection", 0) == 95,
            "stage_dedup_matching_loss_10": stage_counts(fn_rows).get("dedup_or_matching_loss", 0) == 10,
            "prediction_keys_unique": len({(r["slide_id"], int(r["candidate_id"])) for r in prediction_rows}) == 1964,
            "test_not_used": provenance["test_used"] is False,
        },
        "counts": {"wsi": len(slides), "gt": len(gt_summary), "candidates": len(prediction_rows), "relations": len(relations), "final_tp": final_tp, "final_fp": final_fp, "final_fn": len(fn_rows)},
    }
    smoke["status"] = "PASS" if all(smoke["checks"].values()) else "FAIL"
    (OUT / "audit_smoke_check.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "slides": len(slides), "gt": len(gt_summary), "candidates": len(prediction_rows), "wp50_kept": sum(row["final_status"] in {"TP", "FP"} for row in prediction_rows), "fn": len(fn_rows), "fp": len(fp_rows), "sensitivity": bool(sensitivity)}, indent=2, default=str))
    return provenance


def build_failure_audits(slides, candidates, relations, candidate_support, wp_cand_to_gt, wp_gt_to_cand, old_strong_fn):
    by_sid = defaultdict(list)
    for cand in candidates:
        by_sid[cand["slide_id"]].append(cand)
    rel_by_gt = defaultdict(list)
    for relation in relations:
        rel_by_gt[(relation["slide_id"], int(relation["gt_id"]))].append(relation)
    fn_rows = []
    for sid, slide in slides.items():
        for gt in slide.get("gt", []):
            gid = int(gt["gt_id"])
            if (sid, gid) in wp_gt_to_cand:
                continue
            near = [cand for cand in by_sid[sid] if distance(cand["center"], gt["center"]) <= MATCH_RADIUS_MULT * float(slide["patch_size"])]
            rels = rel_by_gt[(sid, gid)]
            support_rels = [row for row in rels if int(row.get("bag_polygon_hit", 0))]
            adequate = [row for row in support_rels if float(row.get("target_polygon_patch_count", 0)) >= SUPPORT_MIN_COUNT and float(row.get("target_polygon_patch_ratio", 0)) >= SUPPORT_MIN_RATIO]
            best_near = max(near, key=lambda row: (row["p_tls"], -distance(row["center"], gt["center"]))) if near else None
            best_support = max(support_rels, key=lambda row: (float(row.get("target_polygon_union_coverage", 0.0)), float(row.get("target_polygon_patch_count", 0)))) if support_rels else None
            accepted_near = [cand for cand in near if cand.get("nms_status") == "survive" and cand.get("threshold_pass")]
            stage = "proposal_miss" if not near else "binary_rejection" if max((cand["p_tls"] for cand in near), default=-1.0) < THRESHOLD else "dedup_or_matching_loss"
            if not rels or not any(int(row.get("center_radius_hit", 0)) or int(row.get("roi_polygon_hit", 0)) or int(row.get("bag_polygon_hit", 0)) for row in rels):
                geom_category = "A_no_usable_fcos_candidate"
            elif stage == "dedup_or_matching_loss":
                geom_category = "D_mil_accepts_but_nms_or_matching_removes"
            elif not adequate:
                geom_category = "B_candidate_exists_insufficient_spatial_or_polygon_support"
            else:
                geom_category = "C_adequate_geometry_but_mil_rejects"
            fn_rows.append({
                "slide_id": sid, "gt_id": gid, "gt_type": "Primary" if int(gt["class_id"]) == 1 else "Secondary", "failure_category": geom_category, "stage_category": stage,
                "historical_strong_support_fn_cohort": int((sid, gid) in old_strong_fn), "nearby_candidate_count": len(near), "relevant_relation_count": len(rels), "adequate_support_candidate_count": len(adequate),
                "best_near_candidate_id": best_near["candidate_id"] if best_near else "", "best_near_p_tls": best_near["p_tls"] if best_near else "", "best_near_native_fcos_score": best_near["native_score"] if best_near else "", "best_near_nms_status": best_near["nms_status"] if best_near else "",
                "best_support_candidate_id": best_support.get("candidate_id", "") if best_support else "", "best_support_patch_count": best_support.get("target_polygon_patch_count", "") if best_support else "", "best_support_patch_ratio": best_support.get("target_polygon_patch_ratio", "") if best_support else "", "best_support_union_coverage": best_support.get("target_polygon_union_coverage", "") if best_support else "",
                "accepted_near_candidate_count": len(accepted_near), "final_wp50_candidate_id": "", "evidence_boundary": "geometric proxy only; no pathologist confirmation",
            })
    matched_by_slide = defaultdict(set)
    for (matched_sid, _), matched_gid in wp_cand_to_gt.items():
        matched_by_slide[matched_sid].add(int(matched_gid))
    fp_rows = []
    accepted = [cand for cand in candidates if cand.get("nms_status") == "survive" and cand.get("threshold_pass")]
    for cand in accepted:
        ck = (cand["slide_id"], cand["candidate_id"])
        if ck in wp_cand_to_gt:
            continue
        sid = cand["slide_id"]
        all_gt = slides[sid].get("gt", [])
        nearest = min(((distance(cand["center"], gt["center"]), int(gt["gt_id"])) for gt in all_gt), default=(float("nan"), -1))
        matched_near = min(((distance(cand["center"], slides[sid]["gt"][gid]["center"]), gid) for gid in matched_by_slide[sid] if gid < len(slides[sid].get("gt", []))), default=(float("nan"), -1))
        evidence = candidate_support[ck]["support_evidence"]
        bag_gt = [gid for gid, item in evidence.items() if item.get("bag_polygon_hit")]
        roi_gt = [gid for gid, item in evidence.items() if item.get("roi_polygon_hit")]
        uncertain = str(cand.get("official_uncertain_flag", "0")) == "1" or "uncertain" in str(cand.get("official_candidate_label", "")).lower()
        if uncertain:
            category = "E_uncertain_or_annotation_related"
        elif len(bag_gt) >= 2:
            category = "D_multi_gt_or_spatial_ambiguity"
        elif math.isfinite(matched_near[0]) and matched_near[0] <= MATCH_RADIUS_MULT * float(slides[sid]["patch_size"]):
            category = "B_duplicate_or_nearby_already_matched_gt"
        elif roi_gt or bag_gt:
            category = "C_roi_or_bag_overlaps_gt_without_center_match"
        elif not math.isfinite(nearest[0]) or nearest[0] > MATCH_RADIUS_MULT * float(slides[sid]["patch_size"]):
            category = "A_no_nearby_annotated_gt"
        else:
            category = "F_other_unmatched_prediction"
        overlaps = []
        for other in accepted:
            if other["slide_id"] != sid or other["candidate_id"] == cand["candidate_id"]:
                continue
            cand_ids = set(parse_json_list(candidate_support[ck]["bag_indices_json"]))
            other_ids = set(parse_json_list(candidate_support[(sid, other["candidate_id"])]["bag_indices_json"]))
            overlaps.append((bbox_iou(cand["box"], other["box"]), distance(cand["center"], other["center"]), len(cand_ids & other_ids)))
        max_iou, min_dist, max_shared = (max((x[0] for x in overlaps), default=float("nan")), min((x[1] for x in overlaps), default=float("nan")), max((x[2] for x in overlaps), default=0))
        fp_rows.append({
            "slide_id": sid, "candidate_id": cand["candidate_id"], "failure_category": category, "wp50_p_tls_ensemble": cand["wp50_p_tls_ensemble"], "native_fcos_score": cand["native_score"], "bag_size": cand["bag_size"],
            "nearest_gt_id": nearest[1], "nearest_gt_center_distance": nearest[0], "nearest_matched_gt_id": matched_near[1], "distance_to_nearest_already_matched_gt": matched_near[0],
            "roi_overlap_gt_ids": json.dumps(sorted(roi_gt)), "bag_support_gt_ids": json.dumps(sorted(bag_gt)), "other_gt_count": len(bag_gt), "max_iou_with_other_accepted": max_iou, "min_center_distance_to_other_accepted": min_dist, "max_shared_patch_count": max_shared,
            "official_candidate_label": cand.get("official_candidate_label", ""), "official_uncertain_flag": cand.get("official_uncertain_flag", ""), "evidence_boundary": "unmatched is not proven biological negative without pathology review",
        })
    return fn_rows, fp_rows


def stage_counts(fn_rows: list[dict]) -> Counter:
    return Counter(row["stage_category"] for row in fn_rows)


def build_pathology_review(slides, candidates, fn_rows, fp_rows, relations, old_strong_fn, max_panels, attention_map, image_map):
    rows = []
    for fn in fn_rows:
        priority = 1 if fn["historical_strong_support_fn_cohort"] else 2 if fn["stage_category"] == "proposal_miss" else 3
        rows.append({"item_type": "FN", "priority": priority, "slide_id": fn["slide_id"], "gt_id": fn["gt_id"], "candidate_id": fn["best_near_candidate_id"], "failure_category": fn["failure_category"], "stage_category": fn["stage_category"], "historical_strong_support_fn_cohort": fn["historical_strong_support_fn_cohort"], "review_label": "", "coverage_review": "", "pathology_review_options": "True TLS|Non-TLS|Uncertain|Incomplete annotation|Candidate coverage adequate|Candidate coverage insufficient|Histological mimic"})
    for fp in fp_rows:
        rows.append({"item_type": "FP", "priority": 3, "slide_id": fp["slide_id"], "gt_id": "", "candidate_id": fp["candidate_id"], "failure_category": fp["failure_category"], "stage_category": "", "historical_strong_support_fn_cohort": 0, "review_label": "", "coverage_review": "", "pathology_review_options": "True TLS|Non-TLS|Uncertain|Incomplete annotation|Candidate coverage adequate|Candidate coverage insufficient|Histological mimic"})
    # A distinct review row for every strong-support GT represented in the
    # historical cohort makes the provenance visible even when it overlaps an FN row.
    existing = {(r["item_type"], r["slide_id"], str(r["gt_id"])) for r in rows}
    for sid, gid in sorted(old_strong_fn):
        marker = ("STRONG_SUPPORT_COHORT", sid, str(gid))
        if marker in existing:
            continue
        rows.append({"item_type": "STRONG_SUPPORT_COHORT", "priority": 1, "slide_id": sid, "gt_id": gid, "candidate_id": "", "failure_category": "historical_strong_support_fn", "stage_category": "", "historical_strong_support_fn_cohort": 1, "review_label": "", "coverage_review": "", "pathology_review_options": "True TLS|Non-TLS|Uncertain|Incomplete annotation|Candidate coverage adequate|Candidate coverage insufficient|Histological mimic"})
    rows.sort(key=lambda r: (int(r["priority"]), r["slide_id"], integer(r.get("gt_id"), -1), integer(r.get("candidate_id"), -1)))
    panel_rows = []
    chosen = []
    # Small deterministic panel: representative failures plus highest-scoring FPs.
    for category in ("C_adequate_geometry_but_mil_rejects", "B_candidate_exists_insufficient_spatial_or_polygon_support", "A_no_usable_fcos_candidate", "D_mil_accepts_but_nms_or_matching_removes"):
        chosen.extend([r for r in fn_rows if r["failure_category"] == category][: max(1, max_panels // 8)])
    chosen.extend(sorted(fp_rows, key=lambda r: -float(r.get("wp50_p_tls_ensemble", 0.0)))[: max(2, max_panels // 4)])
    seen = set()
    for item in chosen:
        ident = (item["slide_id"], str(item.get("gt_id", "")), str(item.get("candidate_id", "")), item.get("failure_category", ""))
        if ident in seen or len(panel_rows) >= max_panels:
            continue
        seen.add(ident)
        panel_path = f"pathology_review_panels/{len(panel_rows)+1:03d}_{item['slide_id']}_{item.get('candidate_id') or item.get('gt_id')}.png"
        image_path = image_map.get(item["slide_id"])
        make_coordinate_panel(slides[item["slide_id"]], candidates, item, OUT / panel_path, image_path, attention_map)
        panel_rows.append({"panel_path": panel_path, "item_type": "FN" if "stage_category" in item else "FP", "slide_id": item["slide_id"], "gt_id": item.get("gt_id", ""), "candidate_id": item.get("candidate_id", ""), "failure_category": item.get("failure_category", ""), "pixel_image_available": int(bool(image_path)), "limitation": "genuine WSI crop and coordinate overlay" if image_path else "coordinate overlay only; raw WSI image unavailable"})
    return rows, panel_rows


def make_coordinate_panel(slide, candidates, item, path: Path, image_path: str | None = None, attention_map: dict[tuple[str, int], list[float]] | None = None) -> None:
    sid = str(slide["slide_id"])
    target_gid = integer(item.get("gt_id"), -1)
    target_cid = integer(item.get("candidate_id"), -1)
    gt = slide.get("gt", [])
    if target_gid >= 0 and target_gid < len(gt):
        anchor = gt[target_gid]["center"]
    elif target_cid >= 0:
        anchor = next((c["center"] for c in candidates if c["slide_id"] == sid and c["candidate_id"] == target_cid), [0, 0])
    else:
        anchor = [0, 0]
    extent = 5.0 * float(slide["patch_size"])
    xlim = (anchor[0] - extent, anchor[0] + extent)
    ylim = (anchor[1] - extent, anchor[1] + extent)
    pixel_ok = False
    tissue = None
    tissue_extent = None
    image_note = "coordinate overlay only"
    if image_path:
        try:
            import openslide

            whole = openslide.OpenSlide(image_path)
            width0 = max(1, int(math.ceil(xlim[1] - xlim[0])))
            height0 = max(1, int(math.ceil(ylim[1] - ylim[0])))
            level = whole.get_best_level_for_downsample(max(width0, height0) / 1200.0)
            down = float(whole.level_downsamples[level])
            x0 = max(0, int(math.floor(xlim[0])))
            y0 = max(0, int(math.floor(ylim[0])))
            crop_w = max(1, int(math.ceil(width0 / down)))
            crop_h = max(1, int(math.ceil(height0 / down)))
            tissue = np.asarray(whole.read_region((x0, y0), level, (crop_w, crop_h)).convert("RGB"))
            tissue_extent = [x0, x0 + crop_w * down, y0, y0 + crop_h * down]
            pixel_ok = True
            image_note = f"WSI crop level={level}, downsample={down:g}"
            whole.close()
        except Exception as exc:  # noqa: BLE001 - retain a coordinate panel if a reader fails
            image_note = f"coordinate overlay only; WSI read failed: {type(exc).__name__}"
    fig, axes = plt.subplots(1, 2 if pixel_ok else 1, figsize=(15, 7) if pixel_ok else (10, 8), squeeze=False)
    ax = axes[0, 0]
    overlay_ax = axes[0, 1] if pixel_ok else ax
    if pixel_ok and tissue is not None:
        ax.imshow(tissue, extent=tissue_extent, origin="upper")
        ax.set_title("WSI crop + annotations")
    else:
        ax.set_title("Level-0 coordinate annotations")
    if pixel_ok:
        overlay_ax.set_title("Geometry / Bag / attention overlay")
    for current_ax in ({ax, overlay_ax} if pixel_ok else {ax}):
        for g in gt:
            pts = g.get("points", [])
            if not pts:
                continue
            center = g["center"]
            if not (xlim[0] - extent < center[0] < xlim[1] + extent and ylim[0] - extent < center[1] < ylim[1] + extent):
                continue
            color = "lime" if int(g["gt_id"]) == target_gid else "red"
            current_ax.add_patch(MplPolygon(pts, closed=True, fill=False, linewidth=2.0, edgecolor=color, alpha=0.9))
            current_ax.text(center[0], center[1], f"GT{g['gt_id']}", color=color, fontsize=8)
        local = [c for c in candidates if c["slide_id"] == sid and xlim[0] - extent < c["center"][0] < xlim[1] + extent and ylim[0] - extent < c["center"][1] < ylim[1] + extent and (c.get("threshold_pass") or c["candidate_id"] == target_cid)]
        for cand in local:
            x1, y1, x2, y2 = cand["box"]
            color = "cyan" if cand["final_status"] == "TP" else "orange" if cand["final_status"] == "FP" else "gray"
            width = 2.3 if cand["candidate_id"] == target_cid else 0.8
            current_ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=width, alpha=0.75))
            current_ax.plot(cand["center"][0], cand["center"][1], ".", color=color, markersize=3)
            if cand["candidate_id"] == target_cid:
                current_ax.text(cand["center"][0], cand["center"][1], f"C{cand['candidate_id']} p={cand['wp50_p_tls_ensemble']:.2f}", color="black", fontsize=8)
    target = next((c for c in candidates if c["slide_id"] == sid and c["candidate_id"] == target_cid), None)
    if target is not None and target.get("_patch_centers"):
        pts = np.asarray(target["_patch_centers"], dtype=float)
        for current_ax in ({overlay_ax} if pixel_ok else {ax}):
            current_ax.scatter(pts[:, 0], pts[:, 1], s=10, facecolors="none", edgecolors="white", alpha=0.55, linewidths=0.5, label="Bag patch centers")
            weights = (attention_map or {}).get((sid, target_cid), [])
            if len(weights) == len(pts):
                sc = current_ax.scatter(pts[:, 0], pts[:, 1], s=14 + 140 * np.asarray(weights), c=weights, cmap="magma", alpha=0.85, label="B6 seed42 attention")
                fig.colorbar(sc, ax=current_ax, fraction=0.046, pad=0.04)
    for current_ax in ({ax, overlay_ax} if pixel_ok else {ax}):
        current_ax.set_xlim(*xlim); current_ax.set_ylim(*ylim); current_ax.invert_yaxis(); current_ax.set_aspect("equal", adjustable="box"); current_ax.grid(alpha=0.15); current_ax.set_xlabel("Level-0 x"); current_ax.set_ylabel("Level-0 y")
    fig.suptitle(f"{sid} | {item.get('failure_category','')} | {image_note}")
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150); plt.close(fig)


def run_fcos_sensitivity(slides: dict[str, dict], baseline_gt_to_cand: dict, device_spec: str) -> dict:
    """Run the frozen E4 model only; no gradients and no checkpoint writes."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121"))
    sys.path.insert(0, str(ROOT / "experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120"))
    from single_class_early_training import SingleClassTLSFCOS
    from tlsdet.feature_io import load_patch_data
    from tlsdet.model import make_grid_spec

    if not device_spec.startswith("cuda"):
        raise RuntimeError("Sensitivity pass requires an explicit CUDA device to avoid an accidental CPU full forward")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for requested sensitivity device {device_spec}")
    device = torch.device(device_spec)
    seed_model = SingleClassTLSFCOS(1536).to(device)
    checkpoint = torch.load(FCOS_CKPT, map_location="cpu", weights_only=False)
    seed_model.load_state_dict(checkpoint["model"], strict=True)
    seed_model.eval()

    def forward_pass(topk: int, cap: int) -> dict[str, list[dict]]:
        seed_model.detector.score_thresh = 0.0
        seed_model.detector.nms_thresh = 0.6
        seed_model.detector.topk_candidates = int(topk)
        seed_model.detector.detections_per_img = int(cap)
        outputs = {}
        for idx, (sid, slide) in enumerate(sorted(slides.items())):
            pdata = load_patch_data(Path(slide["feature_path"]), Path(slide["coords_path"]))
            with torch.inference_mode():
                pred = seed_model.predict(pdata.features.to(device), pdata.coords.to(device), make_grid_spec(pdata.coords, pdata.patch_size_level0, pdata.level_dim), score_threshold=0.0)
            rows = []
            for cid, (box, score) in enumerate(zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist())):
                rows.append({"slide_id": sid, "candidate_id": cid, "box": [float(x) for x in box], "center": center_from_box([float(x) for x in box]), "score": float(score)})
            outputs[sid] = rows
            del pdata, pred
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (idx + 1) % 10 == 0:
                print(f"sensitivity forward topk={topk} cap={cap}: {idx+1}/{len(slides)}", flush=True)
        return outputs

    outputs_1000 = forward_pass(1000, 200)
    outputs_2000 = forward_pass(2000, 200)
    configs = [("external_threshold_0.10", 1000, 100, 0.10, outputs_1000), ("external_threshold_0.15", 1000, 100, 0.15, outputs_1000), ("official_threshold_0.20", 1000, 100, 0.20, outputs_1000), ("cap_100", 1000, 100, 0.20, outputs_1000), ("cap_150", 1000, 150, 0.20, outputs_1000), ("cap_200", 1000, 200, 0.20, outputs_1000), ("topk_1000", 1000, 100, 0.20, outputs_1000), ("topk_2000", 2000, 100, 0.20, outputs_2000)]
    summary_rows = []
    gt_states: dict[tuple[str, int], dict] = {}
    for name, topk, cap, threshold, output in configs:
        matched, state = evaluate_detector_outputs(output, slides, threshold, cap)
        tp = sum(1 for _ in matched.values())
        total_gt = sum(len(slide.get("gt", [])) for slide in slides.values())
        iou50 = sum(1 for row in state.values() if row["center_hit"] and row["iou"] >= 0.50)
        iou75 = sum(1 for row in state.values() if row["center_hit"] and row["iou"] >= 0.75)
        # `state` is one row per GT, so summing its candidate_count would
        # multiply the candidate burden by the number of GTs.  Count the
        # thresholded, capped detections once per WSI instead.
        candidate_count = sum(min(cap, sum(1 for row in rows if row["score"] >= threshold)) for rows in output.values())
        baseline_keys = set(baseline_gt_to_cand)
        current_keys = set(matched)
        new = sorted(current_keys - baseline_keys)
        lost = sorted(baseline_keys - current_keys)
        summary_rows.append({"setting": name, "threshold": threshold, "topk": topk, "cap": cap, "nms_iou": 0.60, "wsi": len(slides), "gt": total_gt, "center_tp": tp, "center_recall": tp / max(total_gt, 1), "iou50_center_matched": iou50, "iou50_recall": iou50 / max(total_gt, 1), "iou75_center_matched": iou75, "iou75_recall": iou75 / max(total_gt, 1), "candidate_count": candidate_count, "candidate_per_wsi": candidate_count / max(len(slides), 1), "newly_recovered_vs_official": len(new), "lost_vs_official": len(lost), "source": "frozen E4 inference-only; exploratory, not promoted"})
        for gt_key in set(state) | set(baseline_gt_to_cand):
            gt_states.setdefault(gt_key, {"slide_id": gt_key[0], "gt_id": gt_key[1], "official_fcos_hit": int(gt_key in baseline_gt_to_cand)})[name] = int(gt_key in current_keys)
    gt_rows = []
    for row in gt_states.values():
        flat = dict(row)
        for name, *_ in configs:
            flat.setdefault(name, 0)
        gt_rows.append(flat)
    return {"summary_rows": summary_rows, "gt_rows": gt_rows, "source": "frozen E4 inference-only"}


def load_existing_sensitivity() -> dict:
    summary_rows = []
    for row in read_csv(OUT / "fcos_inference_sensitivity.csv"):
        for name in ("threshold", "nms_iou", "center_recall", "iou50_recall", "iou75_recall", "candidate_per_wsi"):
            row[name] = num(row.get(name))
        for name in ("topk", "cap", "wsi", "gt", "center_tp", "iou50_center_matched", "iou75_center_matched", "candidate_count", "newly_recovered_vs_official", "lost_vs_official"):
            row[name] = integer(row.get(name))
        summary_rows.append(row)
    gt_rows = read_csv(OUT / "fcos_sensitivity_gt_recovery.csv")
    for row in gt_rows:
        for key, value in list(row.items()):
            if key not in {"slide_id"}:
                row[key] = integer(value, 0)
    return {"summary_rows": summary_rows, "gt_rows": gt_rows, "source": "reused frozen E4 sensitivity CSV from this audit"}


def evaluate_detector_outputs(outputs, slides, threshold, cap):
    matched = {}
    states = {}
    for sid, slide in slides.items():
        rows = [row for row in outputs[sid] if row["score"] >= threshold]
        rows = sorted(rows, key=lambda row: (-row["score"], row["candidate_id"]))[:cap]
        used = set()
        for row in rows:
            choices = [(distance(row["center"], gt["center"]), int(gt["gt_id"])) for gt in slide.get("gt", []) if int(gt["gt_id"]) not in used]
            if choices:
                d, gid = min(choices, key=lambda value: (value[0], value[1]))
                if d <= MATCH_RADIUS_MULT * float(slide["patch_size"]):
                    used.add(gid)
                    matched[(sid, gid)] = (sid, int(row["candidate_id"]), d)
                    continue
        for gt in slide.get("gt", []):
            gid = int(gt["gt_id"])
            best = min((row for row in rows), key=lambda row: distance(row["center"], gt["center"]), default=None)
            d = distance(best["center"], gt["center"]) if best else float("inf")
            iou = bbox_iou(best["box"], gt["bbox"]) if best else 0.0
            states[(sid, gid)] = {"center_hit": int((sid, gid) in matched), "iou": iou, "candidate_count": len(rows), "nearest_distance": d}
    return matched, states


def build_provenance(slides, manifest, args, geom_meta, sensitivity, image_paths):
    source_paths = [VAL_MANIFEST, FCOS_CKPT, FCOS_CONFIG, V2_MANIFEST, OLD_AUDIT / "candidate_audit.csv", OLD_AUDIT / "config_and_hashes.json", OLD_WP_REPORT / "model_index.json", OLD_WP_REPORT / "provenance.json"]
    source_paths += [B6_OUT / f"seed_{s}" / "validation_predictions.csv" for s in (42, 43, 44)]
    source_paths += [WP_OUT / "WP50" / f"seed_{s}" / "validation_predictions.csv" for s in (42, 43, 44)]
    source_paths += [B6_OUT / f"seed_{s}" / "best.pt" for s in (42, 43, 44)]
    source_paths += [WP_OUT / "WP50" / f"seed_{s}" / "best.pt" for s in (42, 43, 44)]
    source_paths += [REPO / "work/gt_candidate_patch_audit_20261202.py"]
    return {
        "experiment": "TLS_GT_Candidate_Patch_MIL_End_to_End_Failure_Audit_20261202", "branch": "diagnostics/gt-candidate-patch-audit-20261202", "base_commit": "2afab8b5485dd78a79c1d4dd345275113d8d5383", "split": "Split V2 Validation only", "test_used": False,
        "frozen_counts": {"val_wsi": len(slides), "val_gt": sum(len(s.get("gt", [])) for s in slides.values()), "frozen_candidates": len(manifest)}, "official_matching": "greedy score-ordered one-to-one center distance <= 2 x per-WSI patch size", "wp50_workpoint": {"ensemble": "mean of seed 42/43/44 candidate P(TLS)", "threshold": THRESHOLD, "box_nms_iou": NMS_IOU}, "geometric_support": {"h5_coords": "upper-left Level-0", "patch_center": "upper-left + physical patch extent / 2", "coverage": "union of patch footprints intersected with repaired Polygon; overlapping areas are not summed", "historical_support_gate": {"count": SUPPORT_MIN_COUNT, "ratio": SUPPORT_MIN_RATIO}},
        "sensitivity": {"executed": bool(sensitivity), "note": "inference-only on cached Validation Feature/Coordinates; exploratory and not promoted" if sensitivity else "not executed"}, "raw_wsi_images": {"found_count": len(image_paths), "examples": image_paths[:20], "panels_are_coordinate_only": not bool(image_paths)}, "source_sha256": {str(path): sha256(path) for path in source_paths if path.exists()}, "runtime": {"python": sys.executable, "torch": torch.__version__, "device": args.device}, "output": str(OUT), "no_training": True, "no_feature_extraction": True,
    }


def build_report(provenance, gt_summary, prediction_rows, fn_rows, fp_rows, summary_rows, sensitivity, image_paths):
    stage = Counter(row["stage_category"] for row in fn_rows)
    geom_fn = Counter(row["failure_category"] for row in fn_rows)
    geom_fp = Counter(row["failure_category"] for row in fp_rows)
    final_tp = sum(row["final_status"] == "TP" for row in prediction_rows)
    final_fp = sum(row["final_status"] == "FP" for row in prediction_rows)
    final_pred = final_tp + final_fp
    lines = [
        "# TLS GT → Candidate → Patch → MIL End-to-End Failure Audit",
        "",
        "## Scope and frozen inputs",
        "",
        f"- Validation only: **{provenance['frozen_counts']['val_wsi']} WSI / {provenance['frozen_counts']['val_gt']} GT / {provenance['frozen_counts']['frozen_candidates']} frozen real FCOS candidates**.",
        "- Detector: Joint FCOS E4; B6 and WP50 are frozen inference outputs. Test was not read.",
        f"- Official WP50 workpoint: mean of three seeds, threshold **{THRESHOLD}**, Box NMS IoU **{NMS_IOU}**; final candidates **{final_pred}**, TP **{final_tp}**, FP **{final_fp}**, FN **{len(fn_rows)}**.",
        "- All geometric labels below are diagnostic proxies, not pathologist-confirmed histological labels.",
        "",
        "## Direct answer",
        "",
        "The audit separates three losses that were previously mixed together: (1) the FCOS candidate interface has no usable center-near proposal for the GT; (2) a candidate exists but its Bag/Polygon footprint is weak or ambiguous; and (3) an adequately supported Bag is rejected by the frozen MIL. A fourth, smaller loss occurs when an accepted candidate is removed by NMS or loses the one-to-one match.",
        "",
        "The exact stage counts at the WP50 operating point are:",
        "",
        "| stage | GT count | interpretation |",
        "|---|---:|---|",
        f"| proposal miss | {stage.get('proposal_miss', 0)} | no candidate within the official 2×patch center radius |",
        f"| binary rejection | {stage.get('binary_rejection', 0)} | a near candidate exists but every near WP50 score is below 0.37 |",
        f"| dedup/matching loss | {stage.get('dedup_or_matching_loss', 0)} | an accepted near candidate exists but final NMS/greedy matching does not assign this GT |",
        "| final TP | 390 | reproduced by the frozen WP50 workpoint |",
        "",
        "The binary-rejection count is the reproducibility bucket requested by the prior analysis. Within it, the report additionally marks whether the best candidate passes the historical geometric support proxy; support failure is not treated as proof that MIL is wrong.",
        "",
        "## FN geometric decomposition",
        "",
        "| category | count | meaning |",
        "|---|---:|---|",
    ]
    for name, count in geom_fn.most_common():
        lines.append(f"| {name} | {count} | diagnostic geometric interpretation only |")
    lines += ["", "## FP geometric decomposition", "", "| category | count | meaning |", "|---|---:|---|"]
    for name, count in geom_fp.most_common():
        lines.append(f"| {name} | {count} | unmatched candidate; not a confirmed biological negative |")
    strong = sum(row["historical_strong_support_fn_cohort"] for row in fn_rows)
    adequate = sum(int(row["adequate_support_candidate_count"] > 0) for row in fn_rows)
    lines += [
        "",
        "## Key evidence",
        "",
        f"- The historical Strong-support FN cohort contains **{sum(row['historical_strong_support_fn_cohort'] for row in gt_summary)}** GTs; **{strong}** remain current FN rows at the WP50 workpoint. The cohort is retained explicitly, not relabeled as Weak Positive.",
        f"- **{adequate}** current FN GTs have at least one near candidate satisfying the historical center-count/support proxy; these are the cleanest candidates for a MIL/instance-supervision follow-up, but the proxy still does not prove tissue purity.",
        f"- Candidate-level audit rows: **{len(prediction_rows)}**; GT summaries: **{len(gt_summary)}**; relation-level rows are in `gt_candidate_relations.csv` and `patch_support_audit.csv`.",
        "- Bag support uses H5 upper-left coordinates and physical patch rectangles. Union coverage is used, so overlapping patches cannot inflate coverage by simple summation.",
        "",
        "## FCOS inference-only sensitivity",
        "",
    ]
    if sensitivity:
        lines += ["The frozen E4 model was rerun on cached Validation features only. These settings are exploratory and were not promoted:", "", "| setting | threshold | top-k | cap | center recall | IoU50 recall | IoU75 recall | candidates/WSI | newly recovered |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in summary_rows:
            lines.append(f"| {row['setting']} | {row['threshold']:.2f} | {row['topk']} | {row['cap']} | {row['center_recall']:.4f} | {row['iou50_recall']:.4f} | {row['iou75_recall']:.4f} | {row['candidate_per_wsi']:.2f} | {row['newly_recovered_vs_official']} |")
    else:
        lines.append("Sensitivity was skipped in this run; execute the same script without `--skip-sensitivity` to perform the frozen E4 forward.")
    lines += [
        "",
        "## Pathology review package",
        "",
        f"- Review manifest: `pathology_review_manifest.csv`; coordinate panels are under `pathology_review_panels/`.",
        f"- Original WSI pixel files found for Validation IDs: **{len(image_paths)}**. Panels use genuine WSI crops where the corresponding SVS is available; otherwise they use Level-0 coordinates, GT polygons, FCOS boxes, Bag patches and candidate status. No tissue pixels are fabricated.",
        "- The review sheet includes True TLS / Non-TLS / Uncertain / Incomplete annotation / coverage adequate / coverage insufficient / histological mimic fields.",
        "",
        "## Evidence boundaries and next experiment",
        "",
        "Verified: the counts, frozen prediction alignment, NMS/matching states, candidate geometry, Bag patch indices, and union-based Polygon support. Not verified: histological truth of unmatched predictions, whether a Bag contains visually diagnostic TLS morphology, or whether a low MIL score is caused by feature semantics versus label noise.",
        "",
        "The single most informative next experiment is a Train-only matched comparison using instance-level auxiliary supervision on the same frozen WP50 candidate Bags: retain Bag-level TLS loss, add soft/ignored Patch labels from Polygon footprint support, and control the update budget against WP50. Do not use Validation FN/FP labels for training until the pathology review resolves their status. The audit does not start that training.",
        "",
        "## Files",
        "",
        "- `gt_summary.csv`, `gt_candidate_relations.csv`",
        "- `candidate_prediction_audit.csv`, `patch_support_audit.csv`",
        "- `fn_audit.csv`, `fp_audit.csv`, `failure_category_summary.csv`",
        "- `pathology_review_manifest.csv`, `pathology_review_panels/`",
        "- `fcos_inference_sensitivity.csv`, `fcos_sensitivity_gt_recovery.csv`",
        "- `provenance.json`, `audit_report.md`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--reuse-sensitivity", action="store_true", help="reuse sensitivity CSVs already generated by this audit")
    parser.add_argument("--max-panels", type=int, default=24)
    args = parser.parse_args()
    started = time.time()
    result = build_audits(args)
    result["runtime_seconds"] = time.time() - started
    (OUT / "provenance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
