#!/usr/bin/env python3
"""Write final DeepTLS model card, checkpoint index, and pipeline status."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--deeptls-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    report = root / "reports/deeptls"
    selection = load(report / "stage7_candidate_stability_selection.json")
    selected = selection.get("selected_candidate", "")
    final_summary = load(report / f"stage8_final_trainval_{selected}_summary.json")
    final_test = load(report / "final_test_evaluation.json")
    final_wsi = report / "final_wsi_level_evaluation.csv"
    final_froc = report / "final_froc_results.csv"
    stability = {name: load(report / f"stage7_candidate_stability_{name}_summary.json") for name in ("wsi_balanced", "size_aware")}
    checkpoints = []
    for path in sorted((report / "stage1_checkpoints").glob("*.pt")):
        checkpoints.append({"path": str(path), "filename": path.name, "bytes": path.stat().st_size, "status": "HPC_LOCAL"})
    index_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": selected,
        "final_checkpoint": str(report / "stage1_checkpoints" / f"stage8_final_trainval_{selected}_latest.pt"),
        "checkpoints": checkpoints,
        "large_checkpoints_in_git": False,
    }
    (report / "checkpoint_index.json").write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (report / "final_checkpoint_index.json").write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = {
        "status": "PASS_COMPUTATIONAL_WITH_PROVISIONAL_WSI" if final_test.get("status") == "FROZEN_TEST_EVALUATION" and final_summary else "INCOMPLETE",
        "selected_candidate": selected,
        "selection": str(report / "stage7_candidate_stability_selection.json"),
        "final_trainval_summary": str(report / f"stage8_final_trainval_{selected}_summary.json"),
        "final_test_evaluation": str(report / "final_test_evaluation.json"),
        "final_wsi_evaluation": str(final_wsi),
        "final_froc": str(final_froc),
        "test_used_for_selection": False,
        "annotation_completeness": "UNVERIFIED",
        "wsi_metrics_interpretation": "PROVISIONAL; predictions in unverified unlabeled regions are not definitive false positives",
    }
    (report / "final_pipeline_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    seed_rows = []
    for candidate, payload in stability.items():
        for row in payload.get("per_seed", []):
            seed_rows.append({"candidate": candidate, **row})
    if seed_rows:
        fields = list(seed_rows[0])
        with (report / "multi_seed_results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(seed_rows)
    (report / "multi_seed_summary.json").write_text(json.dumps({"status": "PASS_3_SEEDS_EACH_CANDIDATE" if all(payload.get("status") == "PASS_3_SEEDS_PROVISIONAL" for payload in stability.values()) else "INCOMPLETE", "candidates": stability}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    selected_summary = stability.get(selected, {})
    (report / "final_model_card.md").write_text(
        "# DeepTLS Final Model Card\n\n"
        f"- Selected candidate: **{selected}** (`{selection.get('selected_sampling', '')}`)\n"
        f"- Val threshold locked before Test: `{selection.get('threshold_for_final', '')}`\n"
        "- Architecture: `torchvision Mask R-CNN ResNet50-FPN v2`, single foreground TLS class.\n"
        f"- Stability summary: `{report / f'stage7_candidate_stability_{selected}_summary.json'}`\n"
        f"- Final Train+Validation summary: `{report / f'stage8_final_trainval_{selected}_summary.json'}`\n"
        f"- Frozen Test evaluation: `{report / 'final_test_evaluation.json'}` ({final_test.get('status', 'NOT_RUN')})\n"
        f"- Full WSI grid evaluation: `{final_wsi}`\n"
        f"- FROC: `{final_froc}`\n\n"
        "## Selection policy\n\n"
        "WSI-balanced and Size-aware were each evaluated with the same 3 seeds, training budget, data split, architecture, and tile-level metric definitions. Candidate selection used only Validation tile metrics and provisional XML-derived WSI FROC/FP-per-WSI diagnostics; Split V2 Test was not used.\n\n"
        "## Limitations\n\n"
        "- XML annotation completeness remains **UNVERIFIED**. Empty XML files are not verified negatives.\n"
        "- WSI Precision, FP/WSI, FROC, Recall, and counting metrics are therefore **PROVISIONAL**. Predictions in unverified unlabeled regions are not definitive false positives.\n"
        "- Full WSI inference uses independent tissue-aware grid inference, Level-0 coordinate restoration, and global cross-tile box-IoU deduplication.\n",
        encoding="utf-8",
    )
    (report / "final_training_report.md").write_text(
        "# DeepTLS Final Training Report\n\n"
        f"- Pipeline status: **{status['status']}**\n"
        f"- Selected candidate: `{selected}`\n"
        f"- Candidate stability: WSI-balanced=`{stability['wsi_balanced'].get('status')}`, Size-aware=`{stability['size_aware'].get('status')}`\n"
        f"- Selected candidate tile metrics: `{json.dumps(selected_summary.get('tile_metrics', {}), ensure_ascii=False)}`\n"
        f"- Final Test status: `{final_test.get('status', 'NOT_RUN')}`\n"
        "- Test policy: Test remained frozen until configuration, threshold, and final checkpoint were locked.\n"
        "- Annotation gate: BLOCKED/PROVISIONAL pending pathology expert confirmation of XML/WSI completeness.\n",
        encoding="utf-8",
    )
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
