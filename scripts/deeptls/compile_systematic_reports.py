#!/usr/bin/env python3
"""Compile auditable DeepTLS experiment summaries without inventing metrics."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summary_row(path: Path, experiment_family: str) -> dict:
    payload = load(path) or {}
    final = payload.get("final_epoch_metrics", {})
    return {
        "experiment_family": experiment_family,
        "experiment_id": path.stem.replace("_summary", ""),
        "status": payload.get("status", "NOT_FOUND"),
        "sampling": payload.get("sampling", ""),
        "augmentation": payload.get("augmentation", ""),
        "manifest_prefix": payload.get("manifest_prefix", ""),
        "input_size": payload.get("input_size", ""),
        "epochs": payload.get("epochs", ""),
        "best_epoch": payload.get("best_epoch_by_box_recall", ""),
        "best_box_recall_iou_0_5": payload.get("best_box_recall_iou_0_5", ""),
        "final_box_recall_iou_0_5": final.get("box_recall_iou_0_5", ""),
        "final_mask_recall_iou_0_5": final.get("mask_recall_iou_0_5", ""),
        "final_precision_iou_0_5": final.get("precision_iou_0_5", ""),
        "final_f1_iou_0_5": final.get("f1_iou_0_5", ""),
        "final_ap50": final.get("ap50", ""),
        "final_ap75": final.get("ap75", ""),
        "final_count_mae": final.get("count_mae", ""),
        "summary_path": str(path),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    report_root = root / "reports/deeptls"
    checkpoint_root = report_root / "stage1_checkpoints"

    fields = ["experiment_family", "experiment_id", "status", "sampling", "augmentation", "manifest_prefix", "input_size", "epochs", "best_epoch", "best_box_recall_iou_0_5", "final_box_recall_iou_0_5", "final_mask_recall_iou_0_5", "final_precision_iou_0_5", "final_f1_iou_0_5", "final_ap50", "final_ap75", "final_count_mae", "summary_path"]
    sampling_rows = [summary_row(path, "sampling") for path in sorted(report_root.glob("stage3_sampling_*_summary.json"))]
    augmentation_rows = [summary_row(path, "augmentation") for path in sorted(report_root.glob("stage4_aug_*_summary.json"))]
    natural_path = report_root / "stage1_natural_epoch_baseline_s1024_i512_summary.json"
    if natural_path.exists():
        natural_row = summary_row(natural_path, "natural_baseline")
        sampling_rows.insert(0, natural_row)
        augmentation_rows.insert(0, natural_row)
        natural_payload = load(natural_path)
        (report_root / "natural_baseline_training_report.md").write_text(
            "# Natural Baseline Training Report\n\n"
            f"- Status: **{natural_payload.get('status', 'UNKNOWN')}**\n"
            f"- Manifest: `{natural_payload.get('manifest_prefix', '')}`\n"
            f"- Sampling: `{natural_payload.get('sampling', '')}`; augmentation: `{natural_payload.get('augmentation', 'none')}`\n"
            f"- Epochs: `{natural_payload.get('epochs', '')}`; train/val tiles: `{natural_payload.get('train_tile_count', '')}` / `{natural_payload.get('val_tile_count', '')}`\n"
            f"- Best epoch by Box Recall@0.5: `{natural_payload.get('best_epoch_by_box_recall', '')}`\n"
            f"- Best Box Recall@0.5: `{natural_payload.get('best_box_recall_iou_0_5', '')}`\n"
            "\n## Limitations\n\n"
            + "\n".join(f"- {item}" for item in natural_payload.get("limitations", []))
            + "\n",
            encoding="utf-8",
        )
    write_csv(report_root / "sampling_ablation_results.csv", sampling_rows, fields)
    write_csv(report_root / "augmentation_ablation_results.csv", augmentation_rows, fields)

    seed_rows = []
    for path in sorted(report_root.glob("stage7_seed*_summary.json")):
        payload = load(path) or {}
        final = payload.get("final_epoch_metrics", {})
        seed_rows.append({
            "experiment_id": path.stem.replace("_summary", ""),
            "seed": payload.get("seed", ""),
            "status": payload.get("status", "NOT_FOUND"),
            "sampling": payload.get("sampling", ""),
            "augmentation": payload.get("augmentation", ""),
            "manifest_prefix": payload.get("manifest_prefix", ""),
            "input_size": payload.get("input_size", ""),
            "best_box_recall_iou_0_5": payload.get("best_box_recall_iou_0_5", ""),
            "final_box_recall_iou_0_5": final.get("box_recall_iou_0_5", ""),
            "final_mask_recall_iou_0_5": final.get("mask_recall_iou_0_5", ""),
            "final_precision_iou_0_5": final.get("precision_iou_0_5", ""),
            "final_f1_iou_0_5": final.get("f1_iou_0_5", ""),
            "summary_path": str(path),
        })
    write_csv(report_root / "multi_seed_results.csv", seed_rows, list(seed_rows[0]) if seed_rows else ["status"])
    seed_values = []
    for row in seed_rows:
        try:
            seed_values.append(float(row["best_box_recall_iou_0_5"]))
        except (KeyError, TypeError, ValueError):
            pass
    seed_summary = {
        "status": "PASS_3_SEEDS" if len(seed_rows) >= 3 else ("IN_PROGRESS" if seed_rows else "NOT_RUN"),
        "seed_count": len(seed_rows),
        "best_box_recall_mean": statistics.mean(seed_values) if seed_values else None,
        "best_box_recall_std": statistics.stdev(seed_values) if len(seed_values) >= 2 else 0.0,
        "rows": seed_rows,
    }
    (report_root / "multi_seed_summary.json").write_text(json.dumps(seed_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    coverage = {"1024": 0.0483, "2048": 0.3954, "4096": 0.7394, "8192": 0.9562}
    scale_rows = []
    for size, input_size, status in [(1024, 512, "BASELINE"), (2048, 1024, "PILOT_PENDING"), (4096, 1024, "PILOT_PENDING"), (4096, 2048, "MEMORY_GATE_PENDING")]:
        prefix = f"stage2_scale_s{size}_i{input_size}_natural_pilot"
        summary_path = report_root / f"{prefix}_summary.json"
        payload = load(summary_path) or {}
        final = payload.get("final_epoch_metrics", {})
        if size == 4096 and input_size == 2048:
            gate = load(report_root / "stage2_scale_s4096_i2048_memory_gate.json") or {}
            status = gate.get("status", status)
        scale_rows.append({
            "configuration": f"{size}->{input_size}",
            "tile_size_level0": size,
            "input_size": input_size,
            "geometry_coverage_fraction": coverage.get(str(size), ""),
            "status": payload.get("status", status),
            "best_box_recall_iou_0_5": payload.get("best_box_recall_iou_0_5", ""),
            "final_box_recall_iou_0_5": final.get("box_recall_iou_0_5", ""),
            "final_mask_recall_iou_0_5": final.get("mask_recall_iou_0_5", ""),
            "final_precision_iou_0_5": final.get("precision_iou_0_5", ""),
            "summary_path": str(summary_path) if summary_path.exists() else "",
        })
    write_csv(report_root / "tile_scale_ablation.csv", scale_rows, list(scale_rows[0]))
    (report_root / "tile_scale_analysis.md").write_text(
        "# Tile Scale Analysis\n\n"
        "Geometry coverage fractions are audit values, not model Recall. Model rows remain NOT_RUN until the corresponding pilot summary exists.\n\n"
        + "\n".join(f"- `{row['configuration']}`: coverage `{row['geometry_coverage_fraction']}`; status `{row['status']}`; Box Recall `{row['best_box_recall_iou_0_5'] or 'NOT_RUN'}`" for row in scale_rows)
        + "\n",
        encoding="utf-8",
    )

    checkpoints = []
    for path in sorted(checkpoint_root.glob("*.pt")):
        checkpoints.append({"path": str(path), "filename": path.name, "bytes": path.stat().st_size, "status": "HPC_LOCAL_IGNORED"})
    (report_root / "checkpoint_index.json").write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "checkpoints": checkpoints, "note": "Large checkpoints are retained on HPC and excluded from Git."}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for filename, status, note in [("froc_results.csv", "PENDING", "FROC requires validated prediction/GT FP-per-WSI accounting."), ("wsi_level_evaluation.csv", "BLOCKED_PROVISIONAL", "Formal WSI evaluation is restricted by annotation completeness.")]:
        path = report_root / filename
        if not path.exists():
            write_csv(path, [{"status": status, "note": note}], ["status", "note"])

    threshold_path = report_root / "selected_config_score_threshold_analysis.csv"
    if not threshold_path.exists():
        threshold_path = report_root / "score_threshold_analysis.csv"
    threshold_rows = load_rows(threshold_path)
    threshold_note = "NOT_RUN"
    if threshold_rows:
        usable = []
        for row in threshold_rows:
            try:
                usable.append((float(row.get("f1_iou_0_5", "nan")), float(row.get("score_threshold", "nan"))))
            except ValueError:
                continue
        if usable:
            threshold_note = f"Val max F1 threshold={max(usable)[1]:g} from `{threshold_path.name}`; Test untouched"

    final_candidates = sorted(report_root.glob("stage8*summary.json"))
    final_payload = load(final_candidates[-1]) if final_candidates else None
    final_status = final_payload.get("status", "NOT_RUN") if final_payload else "NOT_RUN"
    final_checkpoint = ""
    if final_payload:
        final_checkpoint = str(final_payload.get("best_checkpoint", final_payload.get("checkpoint", "")))
        if not final_checkpoint:
            final_id = final_candidates[-1].stem.replace("_summary", "")
            for candidate in (checkpoint_root / f"{final_id}_latest.pt", checkpoint_root / f"{final_id}_best.pt"):
                if candidate.exists():
                    final_checkpoint = str(candidate)
                    break
    elif (checkpoint_root / "stage1_natural_epoch_baseline_s1024_i512_best.pt").exists():
        final_checkpoint = str(checkpoint_root / "stage1_natural_epoch_baseline_s1024_i512_best.pt")
    (report_root / "final_model_card.md").write_text(
        "# DeepTLS Final Model Card\n\n"
        f"- Final selection status: **{final_status}**\n"
        f"- Candidate checkpoint: `{final_checkpoint or 'NOT_RUN'}`\n"
        "- Architecture: `torchvision Mask R-CNN ResNet50-FPN v2`, single foreground class `TLS`.\n"
        f"- Validation threshold note: `{threshold_note}`.\n"
        "- Test policy: Split V2 Test remains frozen and must only be evaluated after all configuration, threshold, and checkpoint choices are locked.\n"
        "- WSI evaluation policy: independent grid inference, global Level-0 coordinates, tissue-aware tile filtering, and cross-tile box-IoU deduplication.\n\n"
        "## Known limitations\n\n"
        "- XML annotation completeness is currently **UNVERIFIED** (empty XML files are not verified negatives). WSI-level Recall, Precision, FROC, and count claims therefore remain provisional until expert confirmation.\n"
        "- The current training/validation pool is annotation-bearing positive tiles; unlabeled tissue is not a verified negative pool.\n"
        "- A model card is not a claim of clinical readiness.\n",
        encoding="utf-8",
    )
    final_test_payload = load(report_root / "final_test_evaluation.json") or {}
    wsi_rows = load_rows(report_root / "wsi_level_evaluation.csv")
    (report_root / "final_training_report.md").write_text(
        "# DeepTLS Final Training Report\n\n"
        f"- Final selection status: **{final_status}**\n"
        f"- Candidate checkpoint: `{final_checkpoint or 'NOT_RUN'}`\n"
        f"- Natural baseline summary: `{natural_path}` ({'FOUND' if natural_path.exists() else 'NOT_FOUND'})\n"
        f"- Sampling ablation rows: `{len(sampling_rows)}`; augmentation rows: `{len(augmentation_rows)}`.\n"
        f"- Multi-seed rows: `{len(seed_rows)}`; seed gate: `{seed_summary['status']}`.\n"
        f"- Tile-scale rows: `{len(scale_rows)}`.\n"
        f"- Threshold analysis: `{threshold_note}`.\n"
        f"- Frozen Test evaluation: `{final_test_payload.get('status', 'NOT_RUN')}`.\n"
        f"- WSI evaluation rows: `{len(wsi_rows)}`; status: `{wsi_rows[0].get('status', 'NOT_RUN') if wsi_rows else 'NOT_RUN'}`.\n\n"
        "## Decision gate\n\n"
        "This report becomes final only when the selected configuration has completed multi-seed confirmation, final Train+Val fitting, frozen Test evaluation, full independent WSI inference, and the annotation-completeness gate.\n",
        encoding="utf-8",
    )
    selected = (load(report_root / "pilot_configuration_selection.json") or {}).get("selected", {})
    questions = [
        ("1. Are XML/WSI annotations complete?", "BLOCKED / UNVERIFIED: the audit records empty XML files but does not establish them as verified negatives; expert confirmation is required."),
        ("2. Is the split and leakage control auditable?", "Split V2 is used; Test remains excluded from all pilot selection and threshold calibration."),
        ("3. Which tile scale is best?", f"Evidence is in `tile_scale_ablation.csv`; current pilot winner: `{selected.get('manifest_prefix', 'NOT_SELECTED')}`."),
        ("4. Which sampling policy is best?", "Evidence is in `sampling_ablation_results.csv`; no policy is promoted without a completed Val summary."),
        ("5. Which augmentation policy is best?", "Evidence is in `augmentation_ablation_results.csv`; geometric and mild color policies are recorded separately."),
        ("6. Does hard-example mining improve recall?", "Train-only diagnosis is the source for Hard-example weights; the result is accepted only if its Val summary exists."),
        ("7. Where do missed TLS instances fail?", "The per-instance diagnosis separates anchor/RPN capacity, RoI proposal, regression, score/classification, and mask failure modes."),
        ("8. Is the score threshold selected without Test?", f"`{threshold_note}`; any final threshold must come from the selected configuration's Val sweep."),
        ("9. Is FROC available?", "Only rows produced by `compute_wsi_froc.py` are quantitative; until then it remains pending. WSI completeness still limits interpretation."),
        ("10. Is full WSI inference independent of annotations?", "The grid inference path does not read annotation coordinates and records tissue filtering, global coordinates, and deduplication."),
        ("11. Does global deduplication alter counts?", "The WSI JSON records detections before/after deduplication and suppressed count for every WSI."),
        ("12. Is the final configuration reproducible across seeds?", f"`multi_seed_summary.json` currently reports `{seed_summary['status']}` with `{len(seed_rows)}` seed summaries."),
        ("13. Is the final Test/WSI claim definitive?", "No until annotation completeness is confirmed; otherwise the report must retain PROVISIONAL/BLOCKED labels."),
    ]
    (report_root / "research_questions.md").write_text(
        "# DeepTLS Research Questions and Evidence\n\n" + "\n".join(f"## {question}\n\n{answer}\n" for question, answer in questions),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
