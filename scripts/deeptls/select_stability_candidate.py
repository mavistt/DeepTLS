#!/usr/bin/env python3
"""Select WSI-balanced or Size-aware from provisional Val stability evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def value(payload: dict, budget: str, key: str) -> float:
    return float(payload.get("froc_workpoints", {}).get(budget, {}).get(key, {}).get("mean") or 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deeptls-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    report_root = root / "reports/deeptls"
    paths = {
        "wsi_balanced": report_root / "stage7_candidate_stability_wsi_balanced_summary.json",
        "size_aware": report_root / "stage7_candidate_stability_size_aware_summary.json",
    }
    payloads = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    wsi = payloads["wsi_balanced"]
    size = payloads["size_aware"]
    wsi_stable = wsi.get("status") == "PASS_3_SEEDS_PROVISIONAL" and float(wsi.get("tile_metrics", {}).get("box_recall_iou_0_5", {}).get("std") or 999) <= 0.05
    wsi_reasonable = float(wsi.get("tile_metrics", {}).get("precision_iou_0_5", {}).get("mean") or 0.0) >= 0.30
    score = {}
    for name, payload in payloads.items():
        score[name] = 0.2 * value(payload, "0.5", "sensitivity") + 0.4 * value(payload, "1.0", "sensitivity") + 0.3 * value(payload, "2.0", "sensitivity") + 0.1 * value(payload, "5.0", "sensitivity")
    if wsi_stable and wsi_reasonable and score["wsi_balanced"] + 0.02 >= score["size_aware"]:
        selected = "wsi_balanced"
        selection_reason = "WSI-balanced stability and provisional precision guard passed; FROC score is not materially below Size-aware."
    else:
        selected = max(score, key=score.get)
        selection_reason = "Size-aware selected by provisional same-FP/WSI FROC score because WSI-balanced stability/precision guard or recall comparison did not dominate."
    selected_payload = payloads[selected]
    recommended = selected_payload.get("recommended_operating_point") or {}
    result = {
        "status": "PASS_PROVISIONAL_SELECTION",
        "selected_candidate": selected,
        "selected_sampling": "WSI-balanced" if selected == "wsi_balanced" else "Size-aware",
        "manifest_prefix": "deeptls_rgb_tile_complete_s1024_v2",
        "input_size": 512,
        "augmentation": "none",
        "threshold_for_final": recommended.get("score_threshold", 0.05),
        "selection_reason": selection_reason,
        "candidate_scores_same_fp_per_wsi": score,
        "wsi_balanced_stability_guard": {"stable": wsi_stable, "precision_reasonable_provisional": wsi_reasonable},
        "candidate_summaries": {name: str(path) for name, path in paths.items()},
        "test_used_for_selection": False,
        "annotation_completeness": "UNVERIFIED",
        "interpretation": "All WSI precision/FP-per-WSI/FROC comparisons are provisional XML-based diagnostics; unverified unlabeled regions are not definitive false positives.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output.with_suffix(".md")).write_text(
        "# Candidate Stability Selection\n\n"
        f"- Selected: **{selected}** ({result['selected_sampling']})\n"
        f"- Final Val threshold: `{result['threshold_for_final']}`\n"
        f"- Reason: {selection_reason}\n"
        f"- WSI-balanced guard: stable=`{wsi_stable}`, provisional precision reasonable=`{wsi_reasonable}`\n"
        "- Test remained frozen and was not used for selection.\n"
        "- WSI precision, FP/WSI and FROC remain provisional because XML completeness is unverified.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
