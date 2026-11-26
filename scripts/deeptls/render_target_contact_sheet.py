#!/usr/bin/env python3
"""Render RGB tiles with all-overlap Polygon, bbox, ID, and truncation overlays."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.dataset import read_csv, resolve_raw_wsi
from deeptls.wsi import AslideWSI


def write_contact_sheet(paths: list[Path], output: Path, columns: int, thumb_size: int) -> None:
    from PIL import Image, ImageDraw

    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + 24)), (35, 35, 35))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_size, thumb_size))
        x = (index % columns) * thumb_size
        y = (index // columns) * (thumb_size + 24)
        sheet.paste(image, (x, y))
        draw.text((x + 4, y + thumb_size + 4), path.stem[:42], fill=(255, 255, 255))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="JPEG", quality=88, optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--report-prefix", default="phase4_complete_s1024_v2")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()

    from PIL import ImageDraw

    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    tile_rows = read_csv(data_root / f"{args.input_prefix}_manifest.csv")
    target_rows = read_csv(data_root / f"{args.input_prefix}_target_map.csv")
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    tile_by_id = {row["tile_id"]: row for row in tile_rows}
    targets_by_tile: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in target_rows:
        targets_by_tile[row["tile_id"]].append(row)

    selected = sorted(
        targets_by_tile,
        key=lambda tile_id: (
            -len(targets_by_tile[tile_id]),
            -sum(row["tls_class"] == "Secondary TLS" for row in targets_by_tile[tile_id]),
            tile_by_id[tile_id]["split_v2"],
            tile_id,
        ),
    )[: max(0, args.count)]
    output_dir = report_root / f"{args.report_prefix}_visuals"
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.png"):
        old.unlink()
    outputs: list[Path] = []
    for tile_id in selected:
        tile = tile_by_id[tile_id]
        source = resolve_raw_wsi(args.old_root, wsi_rows[tile["wsi_id"]])
        size = int(tile["tile_size_level0"])
        with AslideWSI(source, args.old_root) as reader:
            image, _ = reader.read_rgb_tile(int(tile["origin_x"]), int(tile["origin_y"]), size, pad_value=int(tile["pad_value"]))
        draw = ImageDraw.Draw(image)
        for index, target in enumerate(targets_by_tile[tile_id]):
            points = json.loads(target["polygon_points_tile_clipped_json"])
            polygon = [(float(x), float(y)) for x, y in points]
            color = (50, 230, 80) if target["tls_class"] == "Primary TLS" else (255, 165, 20)
            if len(polygon) >= 2:
                draw.line(polygon + [polygon[0]], fill=color, width=max(2, size // 512), joint="curve")
            xmin = float(target["visible_bbox_xmin"])
            ymin = float(target["visible_bbox_ymin"])
            xmax = float(target["visible_bbox_xmax"])
            ymax = float(target["visible_bbox_ymax"])
            draw.rectangle((xmin, ymin, xmax, ymax), outline=color, width=max(2, size // 512))
            marker = f"{index}:{'P' if target['tls_class']=='Primary TLS' else 'S'} {'TRUNC' if target['is_truncated']=='True' else 'FULL'}"
            draw.text((max(0, xmin), max(0, ymin - 16)), marker, fill=color)
        draw.rectangle((0, 0, min(size, 1024), 30), fill=(0, 0, 0))
        draw.text((6, 7), f"{tile_id} | GT={len(targets_by_tile[tile_id])} | split={tile['split_v2']}", fill=(255, 255, 255))
        output = output_dir / f"{tile_id}.png"
        image.save(output, format="PNG", optimize=True)
        outputs.append(output)

    contact_sheet = report_root / f"{args.report_prefix}_contact_sheet.jpg"
    write_contact_sheet(outputs, contact_sheet, args.columns, 256)
    index_path = report_root / f"{args.report_prefix}_visual_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tile_id", "output", "target_count", "split_v2", "wsi_id"])
        writer.writeheader()
        for output in outputs:
            tile_id = output.stem
            tile = tile_by_id[tile_id]
            writer.writerow({"tile_id": tile_id, "output": str(output), "target_count": len(targets_by_tile[tile_id]), "split_v2": tile["split_v2"], "wsi_id": tile["wsi_id"]})
    summary = {
        "status": "PASS" if len(outputs) >= min(args.count, len(selected)) else "FAIL",
        "requested_count": args.count,
        "rendered_count": len(outputs),
        "multi_instance_tile_count": sum(len(targets_by_tile[tile_id]) > 1 for tile_id in selected),
        "secondary_tile_count": sum(any(row["tls_class"] == "Secondary TLS" for row in targets_by_tile[tile_id]) for tile_id in selected),
        "outputs": [str(path) for path in outputs],
        "contact_sheet": str(contact_sheet),
        "index": str(index_path),
    }
    (report_root / f"{args.report_prefix}_visual_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

