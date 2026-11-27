#!/usr/bin/env python3
"""Materialize audited RGB tiles once so training does not reopen every WSI per step.

The cache is a reproducible acceleration artifact, not a new annotation source:
each PNG is read from the existing raw WSI at the exact origin and tile size in
the audited manifest.  A CSV and JSON summary record status, source, geometry,
and a content hash for every requested tile.  Cache files are intentionally
ignored by Git because they contain raw pathology pixels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.dataset import read_csv, resolve_raw_wsi
from deeptls.wsi import AslideWSI


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter/DeepTLS"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()

    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("shard-index must be in [0, shard-count) and shard-count must be positive")

    data_root = args.deeptls_root / "data/manifests/deeptls"
    manifest_path = args.manifest or (data_root / "deeptls_rgb_tile_complete_s1024_v2_manifest.csv")
    output_dir = args.output_dir or (args.deeptls_root / "data/cache/rgb_s1024_v2")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in read_csv(manifest_path) if row.get("split_v2") in set(args.splits)]
    wsi_manifest = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_wsi[row["wsi_id"]].append(row)
    all_wsi_ids = sorted(by_wsi)
    selected_wsi_ids = [wsi_id for index, wsi_id in enumerate(all_wsi_ids) if index % args.shard_count == args.shard_index]
    by_wsi = {wsi_id: by_wsi[wsi_id] for wsi_id in selected_wsi_ids}
    selected_tile_count = sum(len(wsi_rows) for wsi_rows in by_wsi.values())

    result_rows: list[dict[str, Any]] = []
    counters = defaultdict(int)
    started = time.time()
    for wsi_index, (wsi_id, wsi_rows) in enumerate(sorted(by_wsi.items()), start=1):
        wsi_row = wsi_manifest.get(wsi_id)
        if wsi_row is None:
            for row in wsi_rows:
                result_rows.append({**row, "cache_path": "", "status": "FAIL", "error": "wsi_not_in_manifest"})
                counters["fail"] += 1
            continue
        try:
            source = resolve_raw_wsi(args.old_root, wsi_row)
        except Exception as exc:  # preserve the exact failure in the audit output
            for row in wsi_rows:
                result_rows.append({**row, "cache_path": "", "status": "FAIL", "error": f"resolve_wsi:{exc}"})
                counters["fail"] += 1
            continue

        print(json.dumps({"wsi": wsi_id, "wsi_index": wsi_index, "wsi_count": len(by_wsi), "tiles": len(wsi_rows)}), flush=True)
        try:
            with AslideWSI(source, args.old_root) as reader:
                for row in sorted(wsi_rows, key=lambda item: item["tile_id"]):
                    cache_path = output_dir / f"{row['tile_id']}.png"
                    base = {**row, "cache_path": str(cache_path), "source_path": str(source)}
                    try:
                        if cache_path.exists() and not args.overwrite:
                            with cache_path.open("rb") as handle:
                                header = handle.read(8)
                            if header == b"\x89PNG\r\n\x1a\n":
                                result_rows.append({**base, "status": "EXISTING", "error": "", "sha256": sha256_file(cache_path)})
                                counters["existing"] += 1
                                continue
                        image, padding = reader.read_rgb_tile(
                            int(row["origin_x"]),
                            int(row["origin_y"]), int(row["tile_size_level0"]),
                            pad_value=int(row.get("pad_value", 255)),
                        )
                        image.save(cache_path, format="PNG", optimize=False)
                        result_rows.append({
                            **base,
                            **padding,
                            "status": "PASS",
                            "error": "",
                            "sha256": sha256_file(cache_path),
                        })
                        counters["pass"] += 1
                    except Exception as exc:
                        result_rows.append({**base, "status": "FAIL", "error": repr(exc), "sha256": ""})
                        counters["fail"] += 1
        except Exception as exc:
            for row in wsi_rows:
                if not any(item.get("tile_id") == row["tile_id"] for item in result_rows):
                    result_rows.append({**row, "cache_path": str(output_dir / f"{row['tile_id']}.png"), "status": "FAIL", "error": f"open_wsi:{exc}", "sha256": ""})
                    counters["fail"] += 1

        print(json.dumps({"completed_wsi": wsi_id, "pass": counters["pass"], "existing": counters["existing"], "fail": counters["fail"], "elapsed_sec": round(time.time() - started, 1)}), flush=True)

    fields = sorted({key for row in result_rows for key in row})
    audit_name = "cache_manifest.csv" if args.shard_count == 1 else f"cache_manifest_shard{args.shard_index}of{args.shard_count}.csv"
    audit_csv = output_dir / audit_name
    write_csv(audit_csv, sorted(result_rows, key=lambda item: item.get("tile_id", "")), fields)
    summary = {
        "manifest": str(manifest_path),
        "output_dir": str(output_dir),
        "splits": args.splits,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "requested_tiles": selected_tile_count,
        "counters": dict(counters),
        "wsi_count": len(by_wsi),
        "elapsed_sec": round(time.time() - started, 2),
        "audit_csv": str(audit_csv),
        "status": "PASS" if counters["fail"] == 0 and counters["pass"] + counters["existing"] == selected_tile_count else "FAIL",
    }
    (output_dir / "cache_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
