#!/usr/bin/env python3
"""Match annotated slides to raw WSIs and prepare a link-only input directory.

The raw TLS folder contains more human WSIs than have annotations and also
contains separate mouse data.  This script intentionally scans *only* regular
files directly below ``paths.wsi_dir``.  It never copies, renames, moves, or
deletes raw WSI files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tlsdet.config import load_config, resolve_project_path


def configured_extensions(cfg: dict) -> tuple[str, ...]:
    raw = cfg["wsi"].get("supported_extensions", cfg["wsi"].get("slide_ext", ""))
    if isinstance(raw, str):
        values = raw.split(";")
    else:
        values = raw
    extensions = tuple(sorted({str(x).strip().casefold() if str(x).strip().startswith(".") else "." + str(x).strip().casefold() for x in values if str(x).strip()}, key=len, reverse=True))
    if not extensions:
        raise ValueError("No WSI extensions configured under wsi.supported_extensions")
    return extensions


def strip_known_extensions(value: str, extensions: tuple[str, ...]) -> str:
    """Strip one or more terminal WSI extensions, e.g. ``x.dyqx.sdpc``."""
    value = unicodedata.normalize("NFKC", value).strip().casefold()
    while True:
        for extension in extensions:
            if value.endswith(extension):
                value = value[: -len(extension)]
                break
        else:
            return value


def keys(value: str, extensions: tuple[str, ...]) -> dict[str, str]:
    core = strip_known_extensions(value, extensions)
    compact = re.sub(r"\s+", "", core)
    # This tier handles scanner filenames such as ``PA...,23+24, .dyqx``
    # while requiring a unique candidate before it is accepted.
    punctuation_folded = compact.replace(",", "").replace("+", "-")
    return {"normalized": compact, "punctuation_folded": punctuation_folded}


def read_split_rows(split_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                slide_id = row["slide_id"]
                if slide_id in seen:
                    raise ValueError(f"slide_id appears more than once across splits: {slide_id}")
                seen.add(slide_id)
                rows.append({**row, "split": split})
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "slide_id", "case_id", "split", "category", "n_primary", "n_secondary",
        "annotation_dir", "status", "match_rule", "wsi_path", "link_name",
        "wsi_extension", "candidate_paths",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_direct_entries(directory: Path, entry_type: str) -> list[Path]:
    """Enumerate a NAS directory without Python scandir hanging on a mount."""
    result = subprocess.run(
        ["find", str(directory), "-mindepth", "1", "-maxdepth", "1", "-type", entry_type, "-print0"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=300,
    )
    return [Path(raw.decode("utf-8", "surrogateescape")) for raw in result.stdout.split(b"\0") if raw]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match annotated TLS slides to raw human WSIs and create symlinks only for unambiguous matches."
    )
    parser.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    parser.add_argument("--copy", action="store_true", help="Copy matched WSI files instead of creating symlinks.")
    parser.add_argument("--dry-run", action="store_true", help="Validate matching only; do not write reports or links.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wsi_dir = Path(cfg["paths"]["wsi_dir"])
    split_dir = resolve_project_path(cfg, cfg["paths"]["split_dir"])
    output_dir = resolve_project_path(cfg, cfg["paths"]["prepath_output_dir"])
    link_dir = output_dir / "labeled_wsi_links"
    manifest_path = output_dir / "wsi_annotation_manifest.csv"
    qc_path = output_dir / "wsi_annotation_qc.json"
    extensions = configured_extensions(cfg)

    if not wsi_dir.is_dir():
        raise FileNotFoundError(f"WSI directory does not exist: {wsi_dir}")

    # Do not recurse: mouse data and scanner support directories live below this root.
    direct_files = find_direct_entries(wsi_dir, "f")
    raw_files = sorted(path for path in direct_files if path.suffix.casefold() in extensions)
    if not raw_files:
        raise RuntimeError(f"No files with {extensions} found directly under {wsi_dir}")

    indexes: dict[str, dict[str, list[Path]]] = {
        "normalized": defaultdict(list),
        "punctuation_folded": defaultdict(list),
    }
    for path in raw_files:
        for rule, key in keys(path.name, extensions).items():
            indexes[rule][key].append(path)

    records: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    matched_paths: set[Path] = set()
    for row in read_split_rows(split_dir):
        candidate_paths: list[Path] = []
        selected: Path | None = None
        selected_rule = ""
        for rule, key in keys(row["slide_id"], extensions).items():
            candidates = indexes[rule].get(key, [])
            if len(candidates) == 1:
                selected, selected_rule = candidates[0], rule
                candidate_paths = candidates
                break
            if candidates:
                candidate_paths = candidates
                selected_rule = rule
                break

        record = {
            **row,
            "status": "matched" if selected else ("ambiguous" if candidate_paths else "missing"),
            "match_rule": selected_rule,
            "wsi_path": str(selected) if selected else "",
            "link_name": row["slide_id"] + selected.suffix if selected else "",
            "wsi_extension": selected.suffix if selected else "",
            "candidate_paths": " | ".join(str(path) for path in candidate_paths),
        }
        records.append(record)
        if selected:
            if selected in matched_paths:
                raise RuntimeError(f"One raw WSI matched more than one annotation: {selected}")
            matched_paths.add(selected)
        else:
            failures.append(record)

    report = {
        "raw_wsi_directory": str(wsi_dir),
        "scan_scope": "regular files directly below raw_wsi_directory; subdirectories are excluded",
        "excluded_subdirectories": "not enumerated; recursive directories are intentionally excluded",
        "supported_extensions": list(extensions),
        "raw_wsi_files_considered": len(raw_files),
        "annotated_slides": len(records),
        "matched_slides": sum(record["status"] == "matched" for record in records),
        "unmatched_slides": failures,
        "match_rules": {
            rule: sum(record["match_rule"] == rule and record["status"] == "matched" for record in records)
            for rule in indexes
        },
    }

    print(json.dumps({key: value for key, value in report.items() if key != "unmatched_slides"}, ensure_ascii=False, indent=2))
    if failures:
        for failure in failures[:20]:
            print(f"{failure['status']}: {failure['slide_id']} -> {failure['candidate_paths']}")

    if args.dry_run:
        raise SystemExit(2 if failures else 0)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(manifest_path, records)
    qc_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit("Matching is incomplete; reports were written but no links were created.")

    link_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        src = Path(record["wsi_path"])
        dst = link_dir / record["link_name"]
        if dst.is_symlink() and dst.resolve() == src.resolve():
            continue
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Refusing to replace existing nonmatching link/file: {dst}")
        if args.copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)

    print(f"Matched {len(records)} annotated WSIs; manifest: {manifest_path}")
    print(f"Prepared link-only input directory: {link_dir}")


if __name__ == "__main__":
    main()
