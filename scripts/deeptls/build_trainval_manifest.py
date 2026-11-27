#!/usr/bin/env python3
"""Create an auditable Train+Val manifest without touching Split V2 Test."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--output-prefix", default="deeptls_rgb_tile_complete_s1024_v2_trainval")
    args = parser.parse_args()
    data_root = args.deeptls_root.resolve() / "data/manifests/deeptls"
    manifest = read_rows(data_root / f"{args.source_prefix}_manifest.csv")
    target = read_rows(data_root / f"{args.source_prefix}_target_map.csv")
    selected_manifest = []
    for row in manifest:
        source_split = row.get("split_v2", "")
        if source_split not in {"train", "val"}:
            continue
        copy = dict(row)
        copy["source_split_v2"] = source_split
        copy["split_v2"] = "train"
        selected_manifest.append(copy)
    selected_tiles = {row["tile_id"] for row in selected_manifest}
    selected_target = []
    for row in target:
        if row.get("tile_id") not in selected_tiles:
            continue
        copy = dict(row)
        copy["source_split_v2"] = row.get("split_v2", "")
        copy["split_v2"] = "train"
        selected_target.append(copy)
    write_rows(data_root / f"{args.output_prefix}_manifest.csv", selected_manifest)
    write_rows(data_root / f"{args.output_prefix}_target_map.csv", selected_target)
    result = {
        "status": "PASS_TRAIN_PLUS_VAL_ONLY",
        "source_prefix": args.source_prefix,
        "output_prefix": args.output_prefix,
        "manifest_rows": len(selected_manifest),
        "target_rows": len(selected_target),
        "source_split_counts": {split: sum(row.get("source_split_v2") == split for row in selected_manifest) for split in ("train", "val")},
        "test_rows_included": 0,
        "note": "Split V2 Test is excluded and remains frozen for final evaluation.",
    }
    report = args.deeptls_root.resolve() / "reports/deeptls/trainval_manifest_build.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
