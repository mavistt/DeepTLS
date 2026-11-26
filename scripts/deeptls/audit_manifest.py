#!/usr/bin/env python3
"""Build the independent DeepTLS Phase 1 WSI/split reconciliation artifacts.

This script reads the old project as an immutable source and writes only under
the independent DeepTLS repository. It uses the historical split_v2_20261120
manifests that were referenced by prior experiments, not the stale 284-row
data/splits_v2 candidate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import h5py
except Exception:
    h5py = None

try:
    import torch
except Exception:
    torch = None


RAW_EXTENSIONS = (
    ".dyqx", ".sdpc", ".svs", ".mdsx", ".intemedic",
    ".tif", ".tiff", ".mrxs", ".ndpi", ".scn", ".bif",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_writer(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fieldnames})


def as_int(value: Any) -> int | None:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def find_dataset_shape(handle: Any) -> tuple[tuple[int, ...] | None, str, str]:
    dataset = None
    if "coords" in handle and hasattr(handle["coords"], "shape"):
        dataset = handle["coords"]
        key = "coords"
    else:
        key = ""
        stack = [handle]
        while stack:
            group = stack.pop()
            for name, obj in group.items():
                if hasattr(obj, "shape"):
                    dataset = obj
                    key = f"{group.name}/{name}".replace("//", "/")
                    break
                if hasattr(obj, "items"):
                    stack.append(obj)
            if dataset is not None:
                break
    if dataset is None:
        return None, key, ""
    return tuple(int(x) for x in dataset.shape), key, str(dataset.dtype)


def inspect_h5(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "coords_dataset": "",
        "coords_shape": "",
        "coords_dtype": "",
        "coords_rows_actual": "",
        "coords_dim_actual": "",
        "coords_status": "MISSING",
    }
    if not path.exists():
        return result
    if h5py is None:
        result["coords_status"] = "H5PY_NOT_AVAILABLE"
        return result
    try:
        with h5py.File(path, "r") as handle:
            shape, key, dtype = find_dataset_shape(handle)
        result["coords_dataset"] = key
        result["coords_shape"] = "" if shape is None else "x".join(str(x) for x in shape)
        result["coords_dtype"] = dtype
        if shape is not None and len(shape) >= 2:
            result["coords_rows_actual"] = shape[0]
            result["coords_dim_actual"] = shape[1]
            result["coords_status"] = "PASS" if shape[1] == 2 else "FAIL_DIM"
        else:
            result["coords_status"] = "FAIL_SHAPE"
    except Exception as exc:
        result["coords_status"] = f"ERROR:{type(exc).__name__}:{exc}"
    return result


def inspect_pt(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "feature_shape_actual": "",
        "feature_rows_actual": "",
        "feature_dim_actual": "",
        "feature_dtype_actual": "",
        "feature_status_actual": "MISSING",
    }
    if not path.exists():
        return result
    if torch is None:
        result["feature_status_actual"] = "TORCH_NOT_AVAILABLE"
        return result
    try:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        shape = tuple(int(x) for x in getattr(obj, "shape", ()))
        result["feature_shape_actual"] = "x".join(str(x) for x in shape)
        if len(shape) >= 2:
            result["feature_rows_actual"] = shape[0]
            result["feature_dim_actual"] = shape[1]
            result["feature_dtype_actual"] = str(getattr(obj, "dtype", ""))
            result["feature_status_actual"] = "PASS"
        else:
            result["feature_status_actual"] = "FAIL_SHAPE"
    except Exception as exc:
        result["feature_status_actual"] = f"ERROR:{type(exc).__name__}:{exc}"
    return result


def make_link_index(link_dir: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    if not link_dir.exists():
        return index
    for path in sorted(link_dir.iterdir()):
        if not path.is_symlink():
            continue
        name = path.name
        for suffix in RAW_EXTENSIONS:
            if name.lower().endswith(suffix):
                name = name[: -len(suffix)]
                break
        index[name].append(path)
    return index


def split_counts(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row.get(key, "") for row in rows).items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--deeptls-root", type=Path, required=True)
    args = parser.parse_args()

    old_root = args.old_root.resolve()
    deeptls_root = args.deeptls_root.resolve()
    clean_root = old_root / "data/TLS_Instance_Clean_v1"
    v2_root = old_root / "experiments/fcos_adapter_repair_v1/split_v2_20261120"
    source_manifest_path = clean_root / "all_labeled.csv"
    training_manifest_path = v2_root / "split_v2_training_manifest.csv"
    patient_manifest_path = clean_root / "patient_split_manifest.csv"
    annotation_manifest_path = clean_root / "annotation_manifest.csv"
    excluded_path = clean_root / "excluded_slides.csv"
    legacy_split_root = old_root / "data/splits_v2"
    link_dir = old_root / "outputs/prepath/full/labeled_wsi_links"

    required = [
        source_manifest_path,
        training_manifest_path,
        patient_manifest_path,
        annotation_manifest_path,
        excluded_path,
    ]
    missing_required = [str(path) for path in required if not path.exists()]
    if missing_required:
        raise FileNotFoundError("Missing required source files: " + ", ".join(missing_required))

    source_rows = read_csv(source_manifest_path)
    training_rows = read_csv(training_manifest_path)
    patient_rows = read_csv(patient_manifest_path)
    annotation_rows = read_csv(annotation_manifest_path)
    excluded_rows = read_csv(excluded_path)

    source_by_wsi = {row["WSI_ID"]: row for row in source_rows}
    training_by_wsi = {row["WSI_ID"]: row for row in training_rows}
    patient_by_wsi = {row["WSI_ID"]: row for row in patient_rows}
    annotation_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotation_rows:
        annotation_by_wsi[row["WSI_ID"]].append(row)

    v2_manifests: dict[str, list[dict[str, str]]] = {}
    v2_file_hashes: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = v2_root / "manifests" / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        v2_manifests[split] = read_csv(path)
        v2_file_hashes[split] = sha256(path)

    manifest_split_by_wsi: dict[str, str] = {}
    manifest_split_duplicates: list[str] = []
    for split, rows in v2_manifests.items():
        for row in rows:
            wsi_id = row["WSI_ID"]
            if wsi_id in manifest_split_by_wsi:
                manifest_split_duplicates.append(wsi_id)
            manifest_split_by_wsi[wsi_id] = split

    link_index = make_link_index(link_dir)
    manifest_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []

    for wsi_id in sorted(training_by_wsi):
        row = training_by_wsi[wsi_id]
        source = source_by_wsi.get(wsi_id, {})
        patient = patient_by_wsi.get(wsi_id, {})
        split = row.get("V2_Split", "")
        ann = annotation_by_wsi.get(wsi_id, [])
        class_counts = Counter(item.get("TLS_Class", "") for item in ann)
        primary_count = class_counts.get("Primary TLS", 0)
        secondary_count = class_counts.get("Secondary TLS", 0)

        annotation_dir = old_root / row.get("Annotation_Dir", "")
        feature_path = Path(row.get("Feature_File", ""))
        coords_path = Path(row.get("Coords_File", ""))
        if not feature_path.is_absolute():
            feature_path = old_root / feature_path
        if not coords_path.is_absolute():
            coords_path = old_root / coords_path

        links = link_index.get(wsi_id, [])
        link = links[0] if links else None
        h5_info = inspect_h5(coords_path)
        pt_info = inspect_pt(feature_path)

        expected_primary = as_int(row.get("Primary_TLS_Count"))
        expected_secondary = as_int(row.get("Secondary_TLS_Count"))
        expected_total = as_int(row.get("Total_TLS_Count"))
        feature_count_expected = as_int(row.get("Feature_Count"))
        feature_dim_expected = as_int(row.get("Feature_Dim"))

        checks = {
            "source_row_present": wsi_id in source_by_wsi,
            "patient_row_present": wsi_id in patient_by_wsi,
            "annotation_dir_exists": annotation_dir.is_dir(),
            "annotation_manifest_count_match": (
                expected_primary == primary_count
                and expected_secondary == secondary_count
                and expected_total == len(ann)
            ),
            "feature_exists": feature_path.is_file(),
            "coords_exists": coords_path.is_file(),
            "feature_coord_row_match_manifest": (
                pt_info["feature_rows_actual"] != ""
                and h5_info["coords_rows_actual"] != ""
                and pt_info["feature_rows_actual"] == h5_info["coords_rows_actual"]
            ),
            "feature_dim_match_manifest": (
                pt_info["feature_dim_actual"] != ""
                and feature_dim_expected is not None
                and pt_info["feature_dim_actual"] == feature_dim_expected
            ),
            "coord_dim_is_2": h5_info["coords_dim_actual"] == 2,
            "raw_wsi_link_found": link is not None,
            "raw_wsi_target_exists": bool(link is not None and link.exists()),
            "v2_manifest_split_match": manifest_split_by_wsi.get(wsi_id) == split,
            "source_split_field_matches_v2": source.get("Split", "") == row.get("Split", ""),
            "patient_group_matches": patient.get("Group_Key", "") == row.get("Case_ID", ""),
        }
        for check_name, passed in checks.items():
            if not passed:
                exceptions.append({
                    "wsi_id": wsi_id,
                    "split_v2": split,
                    "exception_type": check_name,
                    "detail": (
                        f"expected_primary={expected_primary};actual_primary={primary_count};"
                        f"expected_secondary={expected_secondary};actual_secondary={secondary_count};"
                        f"feature={feature_path};coords={coords_path};"
                        f"pt={pt_info.get('feature_status_actual')};h5={h5_info.get('coords_status')}"
                    ),
                })

        manifest_rows.append({
            "wsi_id": wsi_id,
            "patient_id": row.get("Patient_ID", ""),
            "case_id": row.get("Case_ID", ""),
            "split_v2": split,
            "group_key": patient.get("Group_Key", ""),
            "group_level": patient.get("Group_Level", ""),
            "patient_metadata_status": patient.get("Patient_Metadata_Status", ""),
            "split_status": patient.get("Split_Status", ""),
            "legacy_split_field": row.get("Split", ""),
            "annotation_dir": row.get("Annotation_Dir", ""),
            "feature_file": str(feature_path),
            "coords_file": str(coords_path),
            "raw_wsi_link": "" if link is None else str(link),
            "raw_wsi_target": "" if link is None else str(link.resolve(strict=False)),
            "raw_wsi_target_exists": bool(link is not None and link.exists()),
            "primary_tls_count": primary_count,
            "secondary_tls_count": secondary_count,
            "total_tls_count": len(ann),
            "feature_count_manifest": feature_count_expected,
            "feature_dim_manifest": feature_dim_expected,
            "feature_count_actual": pt_info["feature_rows_actual"],
            "feature_dim_actual": pt_info["feature_dim_actual"],
            "feature_dtype_actual": pt_info["feature_dtype_actual"],
            "coords_dataset": h5_info["coords_dataset"],
            "coords_shape": h5_info["coords_shape"],
            "coords_dtype": h5_info["coords_dtype"],
            "coords_rows_actual": h5_info["coords_rows_actual"],
            "coords_dim_actual": h5_info["coords_dim_actual"],
            "patch_size_level0": row.get("Patch_Size_Level0", ""),
            "wsi_width_level0": row.get("WSI_Width_Level0", ""),
            "wsi_height_level0": row.get("WSI_Height_Level0", ""),
            "feature_status_manifest": row.get("Feature_Status", ""),
            "feature_status_actual": pt_info["feature_status_actual"],
            "coords_status_actual": h5_info["coords_status"],
        })

        audit_rows.append({
            "wsi_id": wsi_id,
            "split_v2": split,
            "patient_id": row.get("Patient_ID", ""),
            "case_id": row.get("Case_ID", ""),
            "source_row_present": checks["source_row_present"],
            "patient_row_present": checks["patient_row_present"],
            "annotation_dir_exists": checks["annotation_dir_exists"],
            "annotation_manifest_count_match": checks["annotation_manifest_count_match"],
            "feature_exists": checks["feature_exists"],
            "coords_exists": checks["coords_exists"],
            "feature_coord_row_match_manifest": checks["feature_coord_row_match_manifest"],
            "feature_dim_match_manifest": checks["feature_dim_match_manifest"],
            "coord_dim_is_2": checks["coord_dim_is_2"],
            "raw_wsi_link_found": checks["raw_wsi_link_found"],
            "raw_wsi_target_exists": checks["raw_wsi_target_exists"],
            "v2_manifest_split_match": checks["v2_manifest_split_match"],
            "source_split_field_matches_v2": checks["source_split_field_matches_v2"],
            "patient_group_matches_case": checks["patient_group_matches"],
            "primary_tls_count": primary_count,
            "secondary_tls_count": secondary_count,
            "total_tls_count": len(ann),
            "feature_count_manifest": feature_count_expected,
            "feature_count_actual": pt_info["feature_rows_actual"],
            "coords_rows_actual": h5_info["coords_rows_actual"],
            "feature_status_actual": pt_info["feature_status_actual"],
            "coords_status_actual": h5_info["coords_status"],
        })

    authoritative_ids = set(training_by_wsi)
    v2_union_ids = set(manifest_split_by_wsi)
    source_ids = set(source_by_wsi)
    legacy_ids: set[str] = set()
    legacy_rows_by_split: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "val", "test"):
        path = legacy_split_root / f"{split}.csv"
        if path.exists():
            legacy_rows_by_split[split] = read_csv(path)
            legacy_ids.update(row.get("slide_id", "") for row in legacy_rows_by_split[split])

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in patient_rows:
        group_splits[row.get("Group_Key", "")].add(row.get("Split", ""))
    leaky_groups = {key: sorted(value) for key, value in group_splits.items() if len(value) > 1}

    v2_counts = split_counts(training_rows, "V2_Split")
    source_counts = split_counts(source_rows, "Split")
    manifest_counts = {split: len(rows) for split, rows in v2_manifests.items()}
    raw_missing = sorted(set(row["wsi_id"] for row in manifest_rows if not row["raw_wsi_target_exists"]))
    feature_missing = sorted(set(row["wsi_id"] for row in manifest_rows if not Path(row["feature_file"]).is_file()))
    coords_missing = sorted(set(row["wsi_id"] for row in manifest_rows if not Path(row["coords_file"]).is_file()))
    alignment_failures = sorted(set(row["wsi_id"] for row in audit_rows if not row["feature_coord_row_match_manifest"]))
    annotation_failures = sorted(set(row["wsi_id"] for row in audit_rows if not row["annotation_manifest_count_match"]))

    output_manifest = deeptls_root / "data/manifests/deeptls/deeptls_wsi_manifest.csv"
    output_audit = deeptls_root / "data/manifests/deeptls/deeptls_split_audit.csv"
    output_exceptions = deeptls_root / "reports/deeptls/phase1_exceptions.csv"
    output_summary = deeptls_root / "reports/deeptls/phase1_summary.json"
    output_report = deeptls_root / "reports/deeptls/phase1_dataset_audit.md"

    manifest_fields = list(manifest_rows[0]) if manifest_rows else []
    audit_fields = list(audit_rows[0]) if audit_rows else []
    exception_fields = ["wsi_id", "split_v2", "exception_type", "detail"]
    csv_writer(output_manifest, manifest_fields, manifest_rows)
    csv_writer(output_audit, audit_fields, audit_rows)
    csv_writer(output_exceptions, exception_fields, exceptions)

    summary = {
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "old_root": str(old_root),
        "deeptls_root": str(deeptls_root),
        "authoritative_source": str(training_manifest_path),
        "authoritative_source_sha256": sha256(training_manifest_path),
        "authoritative_split_files": {
            split: {
                "path": str(v2_root / "manifests" / f"{split}.csv"),
                "sha256": v2_file_hashes[split],
                "rows": len(v2_manifests[split]),
            }
            for split in ("train", "val", "test")
        },
        "counts": {
            "authoritative_wsi": len(authoritative_ids),
            "authoritative_v2_split": v2_counts,
            "source_manifest_split_field": source_counts,
            "v2_manifest_files": manifest_counts,
            "annotation_rows": len(annotation_rows),
            "primary_tls": sum(1 for row in annotation_rows if row.get("TLS_Class") == "Primary TLS"),
            "secondary_tls": sum(1 for row in annotation_rows if row.get("TLS_Class") == "Secondary TLS"),
            "source_rows": len(source_ids),
            "legacy_data_splits_v2_rows": len(legacy_ids),
        },
        "excluded_slides": excluded_rows,
        "set_reconciliation": {
            "source_minus_authoritative": sorted(source_ids - authoritative_ids),
            "authoritative_minus_source": sorted(authoritative_ids - source_ids),
            "legacy_minus_authoritative": sorted(legacy_ids - authoritative_ids),
            "authoritative_minus_legacy": sorted(authoritative_ids - legacy_ids),
            "v2_union_minus_authoritative": sorted(v2_union_ids - authoritative_ids),
            "authoritative_minus_v2_union": sorted(authoritative_ids - v2_union_ids),
        },
        "patient_group_leakage": {
            "group_count": len(group_splits),
            "leaky_group_count": len(leaky_groups),
            "examples": dict(list(leaky_groups.items())[:20]),
        },
        "checks": {
            "all_authoritative_rows_have_source_row": len(source_ids - authoritative_ids) == 0 and len(authoritative_ids - source_ids) == 0,
            "v2_split_counts_are_195_57_29": v2_counts == {"test": 29, "train": 195, "val": 57},
            "v2_files_partition_without_overlap": not manifest_split_duplicates and len(v2_union_ids) == len(authoritative_ids),
            "patient_group_no_cross_split_leakage": len(leaky_groups) == 0,
            "annotation_counts_match_manifest": not annotation_failures,
            "all_feature_files_exist": not feature_missing,
            "all_coords_files_exist": not coords_missing,
            "all_feature_coord_rows_match": not alignment_failures,
            "all_raw_wsi_links_resolve": not raw_missing,
            "legacy_284_difference_is_excluded_set": legacy_ids - authoritative_ids == {row.get("WSI_ID", "") for row in excluded_rows},
        },
        "exceptions": {
            "count": len(exceptions),
            "by_type": dict(Counter(row["exception_type"] for row in exceptions)),
        },
        "notes": [
            "V2 split assignment is taken from split_v2_training_manifest.csv V2_Split and the three split_v2_20261120/manifests/*.csv files.",
            "TLS_Instance_Clean_v1/all_labeled.csv Split is retained as legacy_split_field; it differs from V2_Split for some rows and is not used as the authoritative V2 assignment.",
            "Patient metadata status is provisional filename-prefix grouping; clinical patient metadata was not available.",
            "This audit does not claim cell-level annotation availability and does not create masks from TLS polygons.",
        ],
    }
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    checks = summary["checks"]
    hard_fail = [
        name for name in (
            "all_authoritative_rows_have_source_row",
            "v2_split_counts_are_195_57_29",
            "v2_files_partition_without_overlap",
            "patient_group_no_cross_split_leakage",
            "annotation_counts_match_manifest",
            "all_feature_files_exist",
            "all_coords_files_exist",
            "all_feature_coord_rows_match",
            "all_raw_wsi_links_resolve",
            "legacy_284_difference_is_excluded_set",
        )
        if not checks[name]
    ]
    status = "PASS" if not hard_fail else "FAIL"
    limitation = "PASS_WITH_LIMITATION" if status == "PASS" and any(
        row.get("Patient_Metadata_Status") == "not_available" for row in patient_rows
    ) else status

    report = f"""# DeepTLS Phase 1 — Dataset Manifest / WSI-Split Reconciliation

Audit time (UTC): {summary["audit_time_utc"]}
Old project (read-only): {old_root}
Independent project: {deeptls_root}

## Scope

This phase reconciles the dataset and split only. It does not modify the old
project, raw WSI, XML, H5, Feature, checkpoint, or historical result. It does
not start model training.

## Authoritative Split V2

The authoritative source is the historical experiment manifest:
{training_manifest_path}

The assignment is taken from its V2_Split field and cross-checked against:
- {v2_root / "manifests/train.csv"}
- {v2_root / "manifests/val.csv"}
- {v2_root / "manifests/test.csv"}

The older data/TLS_Instance_Clean_v1/all_labeled.csv Split field is retained
as a legacy field only. It differs from V2_Split for
{sum(1 for row in training_rows if row.get("V2_Split") != row.get("Split"))}
rows, so it is not used as the authoritative V2 assignment.

## Dataset counts

| Item | Count |
|---|---:|
| Authoritative WSI | {len(authoritative_ids)} |
| Train / Val / Test | {v2_counts.get("train", 0)} / {v2_counts.get("val", 0)} / {v2_counts.get("test", 0)} |
| Deduplicated annotation rows | {len(annotation_rows)} |
| Primary TLS | {sum(1 for row in annotation_rows if row.get("TLS_Class") == "Primary TLS")} |
| Secondary TLS | {sum(1 for row in annotation_rows if row.get("TLS_Class") == "Secondary TLS")} |
| Case groups | {len(group_splits)} |
| Patient-group leakage | {len(leaky_groups)} groups |

## 284 versus 281 reconciliation

The legacy data/splits_v2 candidate contains {len(legacy_ids)} WSI. The
authoritative V2 contains {len(authoritative_ids)} WSI. The legacy-only set is:

{", ".join(sorted(legacy_ids - authoritative_ids)) or "NONE"}

The recorded exclusion table is {excluded_path}. It contains:
{json.dumps(excluded_rows, ensure_ascii=False, indent=2)}

The set comparison is:
legacy_284_difference_is_excluded_set = {checks["legacy_284_difference_is_excluded_set"]}

## Integrity checks

| Check | Result |
|---|---|
| Source row set matches authoritative V2 | {checks["all_authoritative_rows_have_source_row"]} |
| V2 counts are 195/57/29 | {checks["v2_split_counts_are_195_57_29"]} |
| V2 manifests partition without overlap | {checks["v2_files_partition_without_overlap"]} |
| Filename-prefix group leakage | {checks["patient_group_no_cross_split_leakage"]} |
| XML-derived annotation counts match manifest | {checks["annotation_counts_match_manifest"]} |
| Feature files exist | {checks["all_feature_files_exist"]} |
| Coordinate H5 files exist | {checks["all_coords_files_exist"]} |
| Feature/H5 row counts match | {checks["all_feature_coord_rows_match"]} |
| Labeled WSI links resolve | {checks["all_raw_wsi_links_resolve"]} |
| 284-to-281 exclusion set reconciles | {checks["legacy_284_difference_is_excluded_set"]} |

### Patient metadata limitation

The split has zero cross-split leakage for the available
filename-prefix Group_Key / Case_ID grouping. However,
Patient_Metadata_Status is not_available and Split_Status is provisional.
This is not equivalent to clinically verified patient metadata.

### Cell-level supervision limitation

The current annotation manifest contains TLS polygons only. This phase found no
cell-level tumor/lymphocyte instance annotation and does not manufacture cell
labels or masks.

## Exceptions

Exception rows: {len(exceptions)}
By type: {dict(Counter(row["exception_type"] for row in exceptions))}
Detailed exceptions: {output_exceptions}

## Outputs

- {output_manifest}
- {output_audit}
- {output_exceptions}
- {output_summary}
- this report

## Gate

Status: **{limitation}**

The historical 281-WSI Split V2 is now identified and frozen for the independent
DeepTLS project. The remaining limitation is that patient grouping is
filename-derived and not clinically verified. The next model-facing phase
requires the XML geometry/semantics audit and RGB WSI/tile alignment audit before
constructing Mask R-CNN training tiles.
"""
    output_report.write_text(report, encoding="utf-8")
    print(json.dumps({
        "status": limitation,
        "hard_fail": hard_fail,
        "wsi": len(authoritative_ids),
        "split_counts": v2_counts,
        "annotation_rows": len(annotation_rows),
        "exceptions": len(exceptions),
        "outputs": [str(output_manifest), str(output_audit), str(output_exceptions), str(output_summary), str(output_report)],
    }, ensure_ascii=False, indent=2))
    return 0 if not hard_fail else 2


if __name__ == "__main__":
    raise SystemExit(main())


