#!/usr/bin/env python3
"""Render coordinate-space overlays for the worst diagnostic slides.

The plots deliberately use level-0 coordinates rather than a WSI image. They
are still useful for separating missed instances from duplicate/suppression
errors and remain reproducible when the original WSI is not mounted.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("outputs/datasets/center_targets_v1/manifest.csv"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=12)
    args = ap.parse_args()

    diag = args.run_dir / "diagnostics"
    rows = read_csv(diag / f"{args.split}_per_slide.csv")
    rows.sort(key=lambda r: float(r["primary_abs_error"]) + float(r["secondary_abs_error"]), reverse=True)
    selected = rows[: max(1, args.top_k)]
    predictions = {r["slide_id"]: r for r in json.loads((diag / f"{args.split}_predictions.json").read_text())}
    manifest = {r["slide_id"]: r for r in read_csv(args.manifest)}
    out_dir = diag / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, str]] = []
    for row in selected:
        sid = row["slide_id"]
        target_path = Path(manifest[sid]["center_targets_path"])
        if not target_path.is_absolute():
            target_path = args.run_dir.parent.parent.parent / target_path
        target = json.loads(target_path.read_text())
        pred = predictions[sid]
        fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
        dims = target["level_dim"]
        ax.set_xlim(0, dims[0])
        ax.set_ylim(dims[1], 0)
        ax.set_aspect("equal", adjustable="box")

        gt_x = [t["center"][0] for t in target["targets"]]
        gt_y = [t["center"][1] for t in target["targets"]]
        gt_c = ["#d62728" if int(t["label"]) == 0 else "#1f77b4" for t in target["targets"]]
        ax.scatter(gt_x, gt_y, s=18, c=gt_c, marker="o", alpha=0.75, label="GT center")

        for d in pred["detections"]:
            x1, y1, x2, y2 = d["box"]
            color = "#ff7f0e" if int(d["label"]) == 0 else "#2ca02c"
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.1, ec=color, alpha=0.8))
            ax.scatter([(x1 + x2) / 2], [(y1 + y2) / 2], s=26, c=color, marker="x", alpha=0.9)

        title = (
            f"{sid} | density={row['density_bin']} | "
            f"GT P/S={row['gt_primary']}/{row['gt_secondary']} "
            f"Pred P/S={row['pred_primary']}/{row['pred_secondary']}\n"
            f"center TP/FP/FN={row['center_tp']}/{row['center_fp']}/{row['center_fn']}"
        )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("level-0 x")
        ax.set_ylabel("level-0 y")
        ax.grid(alpha=0.15)
        fig.tight_layout()
        out = out_dir / f"{args.split}_{sid.replace('/', '_')}_overlay.png"
        fig.savefig(out)
        plt.close(fig)
        index_rows.append({**row, "overlay": str(out)})

    with (out_dir / "index.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"wrote {len(index_rows)} overlays to {out_dir}")


if __name__ == "__main__":
    main()
