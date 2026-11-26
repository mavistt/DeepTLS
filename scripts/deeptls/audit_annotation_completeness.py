#!/usr/bin/env python3
"""Audit annotation completeness and create unlabeled review samples.

This script never promotes regions without XML evidence to VERIFIED_NEGATIVE.
All samples outside known XML polygons are explicitly marked UNLABELED.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.annotation_io import bbox_intersects_tile, read_records
from deeptls.dataset import read_csv, resolve_raw_wsi
from deeptls.tiling import centered_tile_origin
from deeptls.wsi import AslideWSI


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_contact_sheet(paths: list[Path], output: Path, columns: int = 5, thumb_size: int = 256) -> None:
    from PIL import Image, ImageDraw

    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + 22)), (35, 35, 35))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_size, thumb_size))
        x = index % columns * thumb_size
        y = index // columns * (thumb_size + 22)
        sheet.paste(image, (x, y))
        draw.text((x + 3, y + thumb_size + 3), path.stem[:36], fill=(255, 255, 255))
    sheet.save(output, format="JPEG", quality=88, optimize=True)


def choose_hard_negative(wsi_row: dict[str, str], annotations: list[dict[str, str]], tile_size: int) -> tuple[int, int] | None:
    width = int(float(wsi_row["wsi_width_level0"]))
    height = int(float(wsi_row["wsi_height_level0"]))
    candidates: list[tuple[int, int]] = []
    for fx in (0.1, 0.3, 0.5, 0.7, 0.9):
        for fy in (0.1, 0.3, 0.5, 0.7, 0.9):
            cx, cy = width * fx, height * fy
            candidates.append(centered_tile_origin(cx, cy, tile_size, width, height))
    for origin_x, origin_y in candidates:
        if not any(bbox_intersects_tile(ann, origin_x, origin_y, tile_size) for ann in annotations):
            return origin_x, origin_y
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--sample-count", type=int, default=30)
    parser.add_argument("--tile-size", type=int, default=1024)
    args = parser.parse_args()

    from PIL import ImageDraw

    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    annotation_rows = [row for row in read_records(data_root / "deeptls_annotation_records.csv") if row.get("record_status") == "PASS"]
    annotations_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotation_rows:
        annotations_by_wsi[row["wsi_id"]].append(row)

    states: dict[str, str] = {}
    for wsi_id in wsi_rows:
        states[wsi_id] = "POSITIVE" if annotations_by_wsi.get(wsi_id) else "UNLABELED"
    state_counts = Counter(states.values())
    samples: list[dict] = []
    empty_wsi = [row for row in wsi_rows.values() if states[row["wsi_id"]] == "UNLABELED"]
    empty_wsi.sort(key=lambda row: (row.get("split_v2", ""), row["wsi_id"]))
    for row in empty_wsi[: max(0, args.sample_count // 2)]:
        width = int(float(row["wsi_width_level0"]))
        height = int(float(row["wsi_height_level0"]))
        origin_x, origin_y = centered_tile_origin(width / 2, height / 2, args.tile_size, width, height)
        samples.append({
            "sample_id": f"empty_{row['wsi_id']}",
            "sample_state": "UNLABELED",
            "reason": "WSI has no PASS XML TLS object in the audited records",
            "wsi_id": row["wsi_id"],
            "split_v2": row.get("split_v2", ""),
            "origin_x": origin_x,
            "origin_y": origin_y,
            "tile_size_level0": args.tile_size,
            "known_tls_intersects": 0,
        })

    positive_rows = [row for row in wsi_rows.values() if states[row["wsi_id"]] == "POSITIVE" and row.get("split_v2") in {"train", "val"}]
    positive_rows.sort(key=lambda row: (row.get("split_v2", ""), row["wsi_id"]))
    for row in positive_rows:
        if len(samples) >= args.sample_count:
            break
        origin = choose_hard_negative(row, annotations_by_wsi[row["wsi_id"]], args.tile_size)
        if origin is None:
            continue
        samples.append({
            "sample_id": f"hard_negative_candidate_{row['wsi_id']}",
            "sample_state": "UNLABELED",
            "reason": "candidate is outside known XML bboxes; tissue/TLS completeness is not verified",
            "wsi_id": row["wsi_id"],
            "split_v2": row.get("split_v2", ""),
            "origin_x": origin[0],
            "origin_y": origin[1],
            "tile_size_level0": args.tile_size,
            "known_tls_intersects": 0,
        })

    samples = samples[: max(0, args.sample_count)]
    sample_dir = report_root / "annotation_completeness_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for old in sample_dir.glob("*.png"):
        old.unlink()
    output_paths: list[Path] = []
    for sample in samples:
        source = resolve_raw_wsi(args.old_root, wsi_rows[sample["wsi_id"]])
        with AslideWSI(source, args.old_root) as reader:
            image, padding = reader.read_rgb_tile(sample["origin_x"], sample["origin_y"], args.tile_size, pad_value=255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, min(args.tile_size, 1000), 32), fill=(0, 0, 0))
        draw.text((6, 8), f"{sample['sample_state']} | {sample['sample_id']}", fill=(255, 220, 50))
        output = sample_dir / f"{sample['sample_id']}.png"
        image.save(output, format="PNG", optimize=True)
        sample.update({"output": str(output), **padding})
        output_paths.append(output)

    fields = ["sample_id", "sample_state", "reason", "wsi_id", "split_v2", "origin_x", "origin_y", "tile_size_level0", "known_tls_intersects", "output", "pad_left", "pad_top", "pad_right", "pad_bottom", "visible_width", "visible_height"]
    index_path = report_root / "annotation_completeness_samples.csv"
    write_csv(index_path, samples, fields)
    contact_sheet = report_root / "annotation_completeness_contact_sheet.jpg"
    render_contact_sheet(output_paths, contact_sheet)
    result = {
        "status": "BLOCKED_REQUIRES_PATHOLOGIST_REVIEW",
        "wsi_count": len(wsi_rows),
        "tls_annotation_count": len(annotation_rows),
        "empty_xml_file_count": "UNKNOWN",
        "wsi_state_counts": dict(state_counts),
        "verified_negative_wsi_count": 0,
        "ignore_wsi_count": 0,
        "sample_count": len(samples),
        "sample_state_counts": dict(Counter(row["sample_state"] for row in samples)),
        "outputs": [str(index_path), str(contact_sheet), str(sample_dir)],
        "limitations": [
            "An empty XML file or an area outside known XML polygons is not evidence of no TLS.",
            "No pathologist-verified negative region was found in the audited source.",
            "The generated samples are for manual review only and are not used as formal negatives.",
            "Patient IDs are unavailable; filename-prefix grouping remains the split limitation.",
        ],
    }
    phase2_summary = report_root / "phase2_summary.json"
    if phase2_summary.exists():
        try:
            phase2 = json.loads(phase2_summary.read_text(encoding="utf-8"))
            result["empty_xml_file_count"] = phase2.get("empty_xml_file_count", "UNKNOWN")
            result["xml_file_count"] = phase2.get("xml_file_count", "UNKNOWN")
        except (OSError, json.JSONDecodeError):
            result["empty_xml_file_count"] = "UNKNOWN"
    (report_root / "annotation_completeness_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (report_root / "annotation_completeness_audit.md").write_text(
        "# DeepTLS annotation completeness audit\n\n"
        f"- Status: **{result['status']}**\n"
        f"- WSI state counts: `{result['wsi_state_counts']}`\n"
        f"- Verified negatives: **0**; review samples: **{len(samples)}**\n\n"
        "All regions without audited XML evidence remain `UNLABELED`. They are "
        "not used as training or evaluation negatives. Pathologist review is "
        "required before formal WSI-level detection/counting claims.\n\n"
        f"- Samples: `{index_path}`\n- Contact sheet: `{contact_sheet}`\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

