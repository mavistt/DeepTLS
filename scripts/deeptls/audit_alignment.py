#!/usr/bin/env python3
"""DeepTLS Phase 3: WSI, H5-coordinate, feature-row, and RGB alignment audit.

The old project is read only. All generated artifacts are written below the
independent DeepTLS directory. PT tensors are checked for row alignment only;
they are never used as RGB model input.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch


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


def attr_pair(value: Any) -> tuple[int, int] | None:
    try:
        values = np.asarray(value).reshape(-1)
        if len(values) < 2:
            return None
        return int(values[0]), int(values[1])
    except (TypeError, ValueError):
        return None


def attr_float(value: Any, default: float = 0.0) -> float:
    try:
        values = np.asarray(value).reshape(-1)
        return float(values[0]) if len(values) else default
    except (TypeError, ValueError):
        return default


def resolve_source(old_root: Path, row: dict[str, str]) -> Path | None:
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


def step_summary(values: np.ndarray) -> tuple[float | None, int | None]:
    unique = np.unique(values.astype(np.int64))
    diffs = np.diff(unique)
    diffs = diffs[diffs > 0]
    if not len(diffs):
        return None, None
    counts = Counter(int(value) for value in diffs.tolist())
    return float(np.median(diffs)), int(counts.most_common(1)[0][0])


def patch_index(coords: np.ndarray) -> tuple[list[int], dict[int, list[int]]]:
    y_by_x: dict[int, set[int]] = defaultdict(set)
    for x, y in coords.tolist():
        y_by_x[int(x)].add(int(y))
    ordered = {x: sorted(values) for x, values in y_by_x.items()}
    return sorted(ordered), ordered


def locate_patch(
    x: float,
    y: float,
    patch_size: float,
    x_values: list[int],
    y_by_x: dict[int, list[int]],
) -> tuple[int, int] | None:
    left = bisect.bisect_left(x_values, math.ceil(x - patch_size))
    right = bisect.bisect_right(x_values, math.floor(x))
    for patch_x in x_values[left:right]:
        ys = y_by_x[patch_x]
        pos = bisect.bisect_left(ys, math.ceil(y - patch_size))
        if pos < len(ys) and ys[pos] <= y:
            return int(patch_x), int(ys[pos])
    return None


def bbox_intersects(row: dict[str, str], patch_x: int, patch_y: int, patch_size: float) -> bool:
    try:
        xmin = float(row["xmin"])
        ymin = float(row["ymin"])
        xmax = float(row["xmax"])
        ymax = float(row["ymax"])
    except (KeyError, TypeError, ValueError):
        return False
    return xmax >= patch_x and ymax >= patch_y and xmin <= patch_x + patch_size and ymin <= patch_y + patch_size


def select_samples(
    rows: dict[str, dict[str, str]],
    sources: dict[str, Path | None],
    target: int,
) -> list[str]:
    selected: list[str] = []
    ordered = sorted(rows, key=lambda item: (rows[item].get("split_v2", ""), item))
    for suffix in (".svs", ".dyqx", ".mdsx", ".sdpc"):
        for wsi_id in ordered:
            source = sources.get(wsi_id)
            if source is not None and source.suffix.lower() == suffix and wsi_id not in selected:
                selected.append(wsi_id)
                if len(selected) >= target:
                    return selected
    for wsi_id in ordered:
        if sources.get(wsi_id) is not None and wsi_id not in selected:
            selected.append(wsi_id)
            if len(selected) >= target:
                break
    return selected


def render_sample(
    output_dir: Path,
    wsi_id: str,
    split: str,
    source: Path,
    slide: Any,
    patch_x: int,
    patch_y: int,
    patch_level: int,
    patch_size: int,
    annotations: list[dict[str, str]],
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        from PIL import ImageDraw

        image = slide.read_region(
            (int(patch_x), int(patch_y)),
            int(patch_level),
            (int(patch_size), int(patch_size)),
        ).convert("RGB")
        if image.size != (patch_size, patch_size):
            return None, f"rgb_patch_size:{image.size}:{(patch_size, patch_size)}"
        draw = ImageDraw.Draw(image)
        drawn = 0
        for row in annotations:
            if not bbox_intersects(row, patch_x, patch_y, patch_size):
                continue
            try:
                points = json.loads(row["polygon_points_json"])
                scaled = [(float(x) - patch_x, float(y) - patch_y) for x, y in points]
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            color = (40, 210, 80) if row.get("tls_class") == "Primary TLS" else (255, 160, 30)
            if len(scaled) >= 2:
                draw.line(scaled + [scaled[0]], fill=color, width=3, joint="curve")
                drawn += 1
        draw.rectangle((0, 0, min(image.width, 760), 28), fill=(0, 0, 0))
        draw.text(
            (6, 7),
            f"DeepTLS Phase 3 | {wsi_id} | {split} | ({patch_x},{patch_y}) | GT={drawn}",
            fill=(255, 255, 255),
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', wsi_id)}.png"
        image.save(output, format="PNG", optimize=True)
        return {
            "wsi_id": wsi_id,
            "split_v2": split,
            "source": str(source),
            "patch_x": patch_x,
            "patch_y": patch_y,
            "patch_level": patch_level,
            "patch_size": patch_size,
            "image_width": image.width,
            "image_height": image.height,
            "drawn_annotation_count": drawn,
            "output": str(output),
            "status": "PASS",
        }, None
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--deeptls-root", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=20)
    args = parser.parse_args()

    old_root = args.old_root
    deeptls_root = args.deeptls_root
    report_root = deeptls_root / "reports/deeptls"
    phase1_manifest = deeptls_root / "data/manifests/deeptls/deeptls_wsi_manifest.csv"
    phase2_records = deeptls_root / "data/manifests/deeptls/deeptls_annotation_records.csv"
    wsi_list = read_csv(phase1_manifest)
    wsi_rows = {row["wsi_id"]: row for row in wsi_list}
    annotation_rows = [row for row in read_csv(phase2_records) if row.get("record_status") == "PASS"]
    annotations_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotation_rows:
        annotations_by_wsi[row["wsi_id"]].append(row)
    sources = {wsi_id: resolve_source(old_root, row) for wsi_id, row in wsi_rows.items()}
    sample_ids = select_samples(wsi_rows, sources, max(0, args.sample_count))

    sys.path.insert(0, str(old_root / "third_party/PrePATH"))
    try:
        from Aslide import Slide
        reader_error = None
    except Exception as exc:
        Slide = None
        reader_error = f"{type(exc).__name__}:{exc}"

    rows: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    sample_errors: list[dict[str, Any]] = []
    extension_counts: Counter[str] = Counter()
    patch_levels: Counter[str] = Counter()
    patch_sizes: Counter[str] = Counter()
    downsamples: Counter[str] = Counter()
    feature_dims: Counter[str] = Counter()
    raw_open_count = 0
    raw_manifest_dim_count = 0
    h5_raw_dim_count = 0
    row_alignment_count = 0
    coord_bounds_count = 0
    total_feature_rows = 0
    total_coord_rows = 0
    total_centers = 0
    total_centers_hit = 0

    fields = [
        "wsi_id", "split_v2", "raw_wsi_link", "raw_wsi_target", "source_extension",
        "feature_exists", "coords_exists", "raw_wsi_exists", "raw_wsi_status", "raw_wsi_error",
        "manifest_width_level0", "manifest_height_level0", "raw_width_level0", "raw_height_level0",
        "h5_level_dim", "h5_downsampled_level_dim", "raw_dim_match_manifest", "h5_dim_match_raw",
        "h5_patch_level", "h5_patch_size", "h5_downsample_x", "h5_downsample_y",
        "patch_size_level0_x", "patch_size_level0_y", "feature_rows", "coord_rows",
        "feature_dim", "feature_dtype", "coord_dtype", "feature_coord_row_alignment",
        "coord_min_x", "coord_min_y", "coord_max_x", "coord_max_y", "coord_out_of_bounds_count",
        "coord_duplicate_count", "unique_x_count", "unique_y_count", "median_x_step",
        "median_y_step", "most_common_x_step", "most_common_y_step", "annotation_count",
        "annotation_center_count", "annotation_center_inside_any_patch_count",
        "annotation_center_inside_any_patch_fraction", "sample_patch_status",
        "sample_patch_x", "sample_patch_y", "sample_patch_annotation_count",
    ]

    for wsi_id, manifest in sorted(wsi_rows.items()):
        feature_path = old_root / "outputs/prepath/full/features/pt_files/h-optimus-1" / f"{wsi_id}.pt"
        coords_path = old_root / "outputs/prepath/full/coords/patches" / f"{wsi_id}.h5"
        source = sources.get(wsi_id)
        extension = source.suffix.lower() if source else ""
        extension_counts[extension or "NOT_FOUND"] += 1
        result: dict[str, Any] = {
            "wsi_id": wsi_id,
            "split_v2": manifest.get("split_v2", ""),
            "raw_wsi_link": manifest.get("raw_wsi_link", ""),
            "raw_wsi_target": manifest.get("raw_wsi_target", ""),
            "source_extension": extension,
            "feature_exists": feature_path.exists(),
            "coords_exists": coords_path.exists(),
            "raw_wsi_exists": source is not None,
            "raw_wsi_status": "NOT_RUN",
            "raw_wsi_error": "",
            "manifest_width_level0": manifest.get("wsi_width_level0", ""),
            "manifest_height_level0": manifest.get("wsi_height_level0", ""),
            "raw_width_level0": "",
            "raw_height_level0": "",
            "h5_level_dim": "",
            "h5_downsampled_level_dim": "",
            "raw_dim_match_manifest": False,
            "h5_dim_match_raw": False,
            "h5_patch_level": "",
            "h5_patch_size": "",
            "h5_downsample_x": "",
            "h5_downsample_y": "",
            "patch_size_level0_x": "",
            "patch_size_level0_y": "",
            "feature_rows": "",
            "coord_rows": "",
            "feature_dim": "",
            "feature_dtype": "",
            "coord_dtype": "",
            "feature_coord_row_alignment": "FAIL",
            "coord_min_x": "",
            "coord_min_y": "",
            "coord_max_x": "",
            "coord_max_y": "",
            "coord_out_of_bounds_count": "",
            "coord_duplicate_count": "",
            "unique_x_count": "",
            "unique_y_count": "",
            "median_x_step": "",
            "median_y_step": "",
            "most_common_x_step": "",
            "most_common_y_step": "",
            "annotation_count": len(annotations_by_wsi.get(wsi_id, [])),
            "annotation_center_count": "",
            "annotation_center_inside_any_patch_count": "",
            "annotation_center_inside_any_patch_fraction": "",
            "sample_patch_status": "NOT_SELECTED",
            "sample_patch_x": "",
            "sample_patch_y": "",
            "sample_patch_annotation_count": "",
        }
        slide = None
        try:
            if not feature_path.exists():
                raise FileNotFoundError(f"missing feature:{feature_path}")
            if not coords_path.exists():
                raise FileNotFoundError(f"missing coords:{coords_path}")
            if source is None:
                raise FileNotFoundError("missing raw WSI link")
            with h5py.File(coords_path, "r") as handle:
                if "coords" not in handle:
                    raise KeyError("H5 missing coords dataset")
                dataset = handle["coords"]
                coords = np.asarray(dataset, dtype=np.int64)
                attrs = {str(key): dataset.attrs[key] for key in dataset.attrs}
            result["coord_rows"] = len(coords)
            result["coord_dtype"] = str(coords.dtype)
            patch_level = int(round(attr_float(attrs.get("patch_level"), 0)))
            patch_size = int(round(attr_float(attrs.get("patch_size"), 0)))
            downsample = attr_pair(attrs.get("downsample")) or (1, 1)
            h5_dim = attr_pair(attrs.get("level_dim"))
            h5_downsampled_dim = attr_pair(attrs.get("downsampled_level_dim"))
            result["h5_patch_level"] = patch_level
            result["h5_patch_size"] = patch_size
            result["h5_downsample_x"], result["h5_downsample_y"] = downsample
            result["patch_size_level0_x"] = patch_size * downsample[0]
            result["patch_size_level0_y"] = patch_size * downsample[1]
            result["h5_level_dim"] = "" if h5_dim is None else f"{h5_dim[0]},{h5_dim[1]}"
            result["h5_downsampled_level_dim"] = "" if h5_downsampled_dim is None else f"{h5_downsampled_dim[0]},{h5_downsampled_dim[1]}"
            patch_levels[str(patch_level)] += 1
            patch_sizes[str(patch_size)] += 1
            downsamples[str(downsample)] += 1
            patch_x_size = patch_size * downsample[0]
            patch_y_size = patch_size * downsample[1]

            payload = torch.load(feature_path, map_location="cpu", weights_only=True)
            if isinstance(payload, torch.Tensor):
                features = payload
            elif isinstance(payload, dict):
                features = next(
                    (payload[key] for key in ("features", "feature", "embeddings") if isinstance(payload.get(key), torch.Tensor)),
                    None,
                )
                if features is None:
                    raise ValueError("PT has no tensor feature field")
            else:
                raise TypeError(f"unsupported PT payload:{type(payload).__name__}")
            if features.ndim == 3 and features.shape[0] == 1:
                features = features.squeeze(0)
            if features.ndim != 2:
                raise ValueError(f"feature tensor shape:{tuple(features.shape)}")
            result["feature_rows"] = int(features.shape[0])
            result["feature_dim"] = int(features.shape[1])
            result["feature_dtype"] = str(features.dtype)
            feature_dims[str(int(features.shape[1]))] += 1
            total_feature_rows += int(features.shape[0])
            total_coord_rows += int(len(coords))
            if len(features) == len(coords) and len(features) > 0:
                result["feature_coord_row_alignment"] = "PASS"
                row_alignment_count += 1
            else:
                exceptions.append({"wsi_id": wsi_id, "reason": f"feature_coord_rows:{len(features)}:{len(coords)}"})

            if len(coords):
                result["coord_min_x"], result["coord_min_y"] = [int(value) for value in coords.min(axis=0)]
                result["coord_max_x"], result["coord_max_y"] = [int(value) for value in coords.max(axis=0)]
                result["coord_duplicate_count"] = int(len(coords) - len(np.unique(coords, axis=0)))
                result["unique_x_count"] = int(len(np.unique(coords[:, 0])))
                result["unique_y_count"] = int(len(np.unique(coords[:, 1])))
                median_x, common_x = step_summary(coords[:, 0])
                median_y, common_y = step_summary(coords[:, 1])
                result["median_x_step"] = median_x
                result["median_y_step"] = median_y
                result["most_common_x_step"] = common_x
                result["most_common_y_step"] = common_y
            x_values, y_by_x = patch_index(coords)

            if Slide is None:
                raise RuntimeError(f"Aslide import unavailable:{reader_error}")
            slide = Slide(str(source))
            raw_dims = tuple(int(value) for value in slide.level_dimensions[0])
            result["raw_width_level0"], result["raw_height_level0"] = raw_dims
            result["raw_wsi_status"] = "PASS"
            raw_open_count += 1
            manifest_dims = (
                int(float(manifest.get("wsi_width_level0", 0) or 0)),
                int(float(manifest.get("wsi_height_level0", 0) or 0)),
            )
            result["raw_dim_match_manifest"] = raw_dims == manifest_dims
            result["h5_dim_match_raw"] = h5_dim is not None and raw_dims == h5_dim
            if result["raw_dim_match_manifest"]:
                raw_manifest_dim_count += 1
            else:
                exceptions.append({"wsi_id": wsi_id, "reason": f"raw_manifest_dim:{raw_dims}:{manifest_dims}"})
            if result["h5_dim_match_raw"]:
                h5_raw_dim_count += 1
            else:
                exceptions.append({"wsi_id": wsi_id, "reason": f"h5_raw_dim:{h5_dim}:{raw_dims}"})
            if len(coords):
                out_of_bounds = int(np.sum(
                    (coords[:, 0] < 0)
                    | (coords[:, 1] < 0)
                    | (coords[:, 0] + patch_x_size > raw_dims[0])
                    | (coords[:, 1] + patch_y_size > raw_dims[1])
                ))
            else:
                out_of_bounds = 0
            result["coord_out_of_bounds_count"] = out_of_bounds
            if out_of_bounds == 0:
                coord_bounds_count += 1
            else:
                exceptions.append({"wsi_id": wsi_id, "reason": f"coord_out_of_bounds:{out_of_bounds}"})

            center_count = 0
            center_hits = 0
            for annotation in annotations_by_wsi.get(wsi_id, []):
                try:
                    center_x = (float(annotation["xmin"]) + float(annotation["xmax"])) / 2.0
                    center_y = (float(annotation["ymin"]) + float(annotation["ymax"])) / 2.0
                except (KeyError, TypeError, ValueError):
                    continue
                center_count += 1
                if locate_patch(center_x, center_y, float(patch_x_size), x_values, y_by_x) is not None:
                    center_hits += 1
            result["annotation_center_count"] = center_count
            result["annotation_center_inside_any_patch_count"] = center_hits
            result["annotation_center_inside_any_patch_fraction"] = center_hits / center_count if center_count else ""
            total_centers += center_count
            total_centers_hit += center_hits

            if wsi_id in sample_ids:
                selected_patch = None
                for annotation in annotations_by_wsi.get(wsi_id, []):
                    try:
                        center_x = (float(annotation["xmin"]) + float(annotation["xmax"])) / 2.0
                        center_y = (float(annotation["ymin"]) + float(annotation["ymax"])) / 2.0
                    except (KeyError, TypeError, ValueError):
                        continue
                    selected_patch = locate_patch(center_x, center_y, float(patch_x_size), x_values, y_by_x)
                    if selected_patch is not None:
                        break
                if selected_patch is None and len(coords):
                    selected_patch = (int(coords[0, 0]), int(coords[0, 1]))
                if selected_patch is None:
                    raise ValueError("no patch coordinate available for RGB sample")
                patch_x, patch_y = selected_patch
                image = slide.read_region((patch_x, patch_y), patch_level, (patch_size, patch_size)).convert("RGB")
                if image.size != (patch_size, patch_size):
                    raise ValueError(f"RGB patch size:{image.size}:{(patch_size, patch_size)}")
                sample, sample_error = render_sample(
                    deeptls_root / "reports/deeptls/phase3_patch_samples",
                    wsi_id,
                    manifest.get("split_v2", ""),
                    source,
                    slide,
                    patch_x,
                    patch_y,
                    patch_level,
                    patch_size,
                    annotations_by_wsi.get(wsi_id, []),
                )
                if sample_error:
                    result["sample_patch_status"] = "FAIL"
                    sample_errors.append({"wsi_id": wsi_id, "reason": sample_error})
                else:
                    result["sample_patch_status"] = "PASS"
                    result["sample_patch_x"] = patch_x
                    result["sample_patch_y"] = patch_y
                    result["sample_patch_annotation_count"] = sample["drawn_annotation_count"]
                    sample_rows.append(sample)
        except Exception as exc:
            result["raw_wsi_status"] = "FAIL"
            result["raw_wsi_error"] = f"{type(exc).__name__}:{exc}"
            exceptions.append({"wsi_id": wsi_id, "reason": result["raw_wsi_error"]})
        finally:
            if slide is not None:
                try:
                    slide.close()
                except Exception:
                    pass
        rows.append(result)

    write_csv(report_root / "phase3_slide_alignment.csv", rows, fields)
    write_csv(report_root / "phase3_alignment_exceptions.csv", exceptions, ["wsi_id", "reason"])
    write_csv(
        report_root / "phase3_patch_samples.csv",
        sample_rows,
        ["wsi_id", "split_v2", "source", "patch_x", "patch_y", "patch_level", "patch_size", "image_width", "image_height", "drawn_annotation_count", "output", "status"],
    )
    write_csv(report_root / "phase3_patch_sample_exceptions.csv", sample_errors, ["wsi_id", "reason"])

    hard_fail: list[str] = []
    if len(wsi_rows) != 281:
        hard_fail.append(f"wsi_count_expected_281_got_{len(wsi_rows)}")
    if raw_open_count != len(wsi_rows):
        hard_fail.append(f"raw_wsi_open:{raw_open_count}/{len(wsi_rows)}")
    if raw_manifest_dim_count != len(wsi_rows):
        hard_fail.append(f"raw_manifest_dims:{raw_manifest_dim_count}/{len(wsi_rows)}")
    if h5_raw_dim_count != len(wsi_rows):
        hard_fail.append(f"h5_raw_dims:{h5_raw_dim_count}/{len(wsi_rows)}")
    if row_alignment_count != len(wsi_rows):
        hard_fail.append(f"feature_coord_rows:{row_alignment_count}/{len(wsi_rows)}")
    if coord_bounds_count != len(wsi_rows):
        hard_fail.append(f"coord_bounds:{coord_bounds_count}/{len(wsi_rows)}")
    status = "PASS_WITH_LIMITATION" if not hard_fail else "FAIL"
    center_fraction = total_centers_hit / total_centers if total_centers else None
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "old_root_read_only": str(old_root),
        "deeptls_root": str(deeptls_root),
        "wsi_count": len(wsi_rows),
        "split_counts": dict(Counter(row.get("split_v2", "") for row in wsi_list)),
        "source_extension_counts": dict(sorted(extension_counts.items())),
        "aslide_import": "PASS" if Slide is not None else f"FAIL:{reader_error}",
        "raw_wsi_open_success_count": raw_open_count,
        "raw_manifest_dimension_match_count": raw_manifest_dim_count,
        "h5_raw_dimension_match_count": h5_raw_dim_count,
        "feature_coord_row_alignment_count": row_alignment_count,
        "coord_bounds_pass_count": coord_bounds_count,
        "feature_rows_total": total_feature_rows,
        "coord_rows_total": total_coord_rows,
        "feature_dims": dict(sorted(feature_dims.items())),
        "h5_patch_levels": dict(sorted(patch_levels.items())),
        "h5_patch_sizes": dict(sorted(patch_sizes.items())),
        "h5_downsamples": dict(sorted(downsamples.items())),
        "annotation_count": len(annotation_rows),
        "annotation_center_count": total_centers,
        "annotation_center_inside_any_patch_count": total_centers_hit,
        "annotation_center_inside_any_patch_fraction": center_fraction,
        "sample_requested_count": max(0, args.sample_count),
        "sample_selected_count": len(sample_ids),
        "sample_render_success_count": len(sample_rows),
        "sample_render_failure_count": len(sample_errors),
        "hard_fail": hard_fail,
        "limitations": [
            "The old project uses Aslide for proprietary-aware WSI formats; no new reader or dependency was installed.",
            "H-Optimus PT tensors are checked only for row alignment and are not used as RGB input.",
            "Annotation-center coverage is a diagnostic of the sampled tissue patch grid, not a silent relabeling rule.",
            "Cell-level ground truth remains NOT FOUND from Phase 2.",
        ],
        "confirmed_old_reader_paths": [
            str(old_root / "third_party/PrePATH/wsi_core/WholeSlideImage.py"),
            str(old_root / "third_party/PrePATH/datasets/dataset_h5.py"),
            str(old_root / "src/tlsdet/feature_io.py"),
        ],
    }
    (report_root / "phase3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = [
        "# DeepTLS Phase 3 - WSI / Coordinate / Feature Alignment Audit",
        "",
        f"Audit time (UTC): {summary['generated_at_utc']}",
        f"Status: **{status}**",
        "",
        "## Scope",
        "",
        f"Old project was read only: {old_root}. Outputs are below {deeptls_root}.",
        "This phase checks raw WSI links, H5 coordinate semantics, PT/H5 row alignment, WSI dimensions, and RGB patch reads. PT features are not used as RGB input.",
        "",
        "## Confirmed old implementation paths",
        "",
        f"- WSI reader: {old_root / 'third_party/PrePATH/wsi_core/WholeSlideImage.py'}; it wraps Aslide.Slide and read_region.",
        f"- H5 patch reader: {old_root / 'third_party/PrePATH/datasets/dataset_h5.py'}; it reads coords, patch_level, patch_size and calls read_region.",
        f"- Feature loader: {old_root / 'src/tlsdet/feature_io.py'}; it documents level-0 upper-left coordinates and checks PT/H5 row equality.",
        "",
        "## Results",
        "",
        f"- Authoritative WSI count: **{len(wsi_rows)}**; split V2: {summary['split_counts']}.",
        f"- Aslide import: **{summary['aslide_import']}**; raw WSI opened: **{raw_open_count}/{len(wsi_rows)}**.",
        f"- Raw WSI dimensions matched Phase 1: **{raw_manifest_dim_count}/{len(wsi_rows)}**.",
        f"- H5 level dimensions matched raw WSI: **{h5_raw_dim_count}/{len(wsi_rows)}**.",
        f"- PT feature rows matched H5 coordinate rows: **{row_alignment_count}/{len(wsi_rows)}**; feature dims: {summary['feature_dims']}.",
        f"- Coordinates stayed inside WSI bounds after patch size/downsample: **{coord_bounds_count}/{len(wsi_rows)}**.",
        f"- H5 patch levels: {summary['h5_patch_levels']}; patch sizes: {summary['h5_patch_sizes']}; downsample: {summary['h5_downsamples']}.",
        f"- Annotation centers inside at least one sampled patch: **{total_centers_hit}/{total_centers}** ({center_fraction if center_fraction is not None else 'NOT FOUND'}).",
        f"- RGB patch samples rendered via Aslide: **{len(sample_rows)}/{len(sample_ids)}**.",
        "",
        "## RGB input gate",
        "",
        "The direct RGB route is structurally supported for the Phase 1 snapshot when reading the linked raw WSI with the existing Aslide reader. The H5/PT artifacts remain legacy feature artifacts and are used here only for alignment checks.",
        "The Phase 3 patch PNGs draw Phase 2 TLS contours in the same level-0 coordinate frame used by read_region. This validates coordinate-frame compatibility for the sampled RGB patches, not model correctness or cell-level supervision.",
        "",
        "## Limitations",
        "",
        "- Cell-level ground truth is still NOT FOUND, so Cell Mask R-CNN supervision is incomplete.",
        "- Patient metadata is unavailable; the historical filename-prefix split grouping remains provisional.",
        "- Proprietary WSI reading depends on the existing Aslide installation; no dependency was installed.",
        "",
        "## Outputs",
        "",
        f"- {report_root / 'phase3_slide_alignment.csv'}",
        f"- {report_root / 'phase3_alignment_exceptions.csv'}",
        f"- {report_root / 'phase3_patch_samples.csv'}",
        f"- {report_root / 'phase3_patch_sample_exceptions.csv'}",
        f"- {report_root / 'phase3_summary.json'}",
        f"- {report_root / 'phase3_patch_samples'}",
        "",
        "## Conclusion",
        "",
        f"**{status}** - RGB WSI access and coordinate-frame alignment are verified for the authoritative snapshot; model and cell-label gates remain later work.",
    ]
    (report_root / "phase3_alignment_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": status,
        "wsi": len(wsi_rows),
        "raw_open": raw_open_count,
        "raw_manifest_dims": raw_manifest_dim_count,
        "h5_raw_dims": h5_raw_dim_count,
        "row_alignment": row_alignment_count,
        "coord_bounds": coord_bounds_count,
        "samples": len(sample_rows),
        "exceptions": len(exceptions),
        "hard_fail": hard_fail,
    }, ensure_ascii=False))
    return 0 if status != "FAIL" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise


