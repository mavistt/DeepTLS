#!/usr/bin/env python3
"""Simulate train-only Natural/Balanced class-aware tile exposure."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.sampler import build_exposure_rows, sample_indices, sampling_weights, summarize_draw


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_manifest.csv",
    )
    parser.add_argument(
        "--target-map",
        type=Path,
        default=ROOT / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_target_map.csv",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output-prefix", default="sampler_exposure")
    args = parser.parse_args()

    tile_rows = read_csv(args.manifest)
    target_rows = read_csv(args.target_map)
    exposure_rows = build_exposure_rows(tile_rows, target_rows, split=args.split)
    if not exposure_rows:
        raise SystemExit(f"no annotation-bearing tiles found for split={args.split!r}")
    sample_size = len(exposure_rows) if args.sample_size is None else args.sample_size
    results: dict[str, object] = {}
    wsi_csv_rows: list[dict[str, object]] = []
    for mode in ("Natural", "Balanced-40", "Balanced-50"):
        indices, weights, beta = sample_indices(
            exposure_rows, mode, sample_size=sample_size, seed=args.seed
        )
        expected_weights, expected_beta, expected_fraction = sampling_weights(exposure_rows, mode)
        summary = summarize_draw(exposure_rows, indices)
        summary.update(
            {
                "mode": mode,
                "seed": args.seed,
                "weight_beta": beta,
                "expected_weight_beta": expected_beta,
                "expected_secondary_exposure_fraction": expected_fraction,
                "weight_min": float(weights.min()),
                "weight_max": float(weights.max()),
                "weight_sum": float(weights.sum()),
            }
        )
        results[mode] = summary
        for wsi_id, count in summary["wsi_tile_selection_counts"].items():
            wsi_csv_rows.append({"mode": mode, "wsi_id": wsi_id, "sampled_tile_count": count})

    result = {
        "status": "PASS_WITH_LIMITATION",
        "manifest": str(args.manifest),
        "target_map": str(args.target_map),
        "split": args.split,
        "tile_pool_count": len(exposure_rows),
        "sample_size": sample_size,
        "class_exposure_pool": {
            "primary": sum(int(row["n_primary"]) for row in exposure_rows),
            "secondary": sum(int(row["n_secondary"]) for row in exposure_rows),
        },
        "modes": results,
        "limitations": [
            "Simulation is restricted to annotation-bearing positive tiles in the train split.",
            "Unlabeled regions are not treated as verified negatives.",
            "Balanced fractions are target exposure fractions; realized draws vary with the seed.",
            "WSI-level exposure counts are reported separately from unique WSI counts.",
        ],
    }
    report_dir = ROOT / "reports/deeptls"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{args.output_prefix}_summary.json"
    md_path = report_dir / f"{args.output_prefix}.md"
    csv_path = report_dir / f"{args.output_prefix}_wsi_exposure.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mode", "wsi_id", "sampled_tile_count"])
        writer.writeheader()
        writer.writerows(wsi_csv_rows)
    lines = [
        "# DeepTLS train-only sampler exposure",
        "",
        f"Status: **{result['status']}**",
        "",
        f"Split: `{args.split}`; tile pool: `{len(exposure_rows)}`; simulated samples: `{sample_size}`.",
        "",
        "| mode | unique WSI | sampled tiles | unique tiles | unique instances | primary exposures | secondary exposures | secondary fraction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, summary in results.items():
        exposure = summary["instance_exposures"]
        lines.append(
            f"| {mode} | {summary['unique_wsi_count']} | {summary['sampled_tile_count']} | "
            f"{summary['unique_tile_count']} | {summary['unique_instance_count']} | "
            f"{exposure['primary']} | {exposure['secondary']} | "
            f"{exposure['secondary_fraction']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The sampler is exposure-aware: every selected tile contributes all known target instances in that tile.",
            "It does not infer verified negatives from unlabeled areas.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "tile_pool": len(exposure_rows), "modes": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

