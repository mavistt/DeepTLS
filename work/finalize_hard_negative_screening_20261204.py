from __future__ import annotations

import json
from pathlib import Path

import hard_negative_instance_clustering_20261204 as exp


def best_history_row(path: Path) -> dict:
    rows = exp.read_csv(path)
    return max(rows, key=lambda r: float(r.get("selection_f1", -1.0))) if rows else {}


def main() -> None:
    comparison = exp.read_csv(exp.REPORT / "final_comparison.csv")
    fixed = [r for r in comparison if r.get("method") == "hard_nms"]
    by_model = {r["model"]: r for r in fixed}
    by_model_method = {(r["model"], r["method"]): r for r in comparison}
    histories = {
        "CONTROL_seed42": best_history_row(exp.OUT / "training/seed_42/CONTROL/training_history.csv"),
        "HARD_NEGATIVE_seed42": best_history_row(exp.OUT / "training/seed_42/HARD_NEGATIVE/training_history.csv"),
    }
    pool_summary = json.loads((exp.REPORT / "hard_negative_summary.json").read_text(encoding="utf-8"))
    pair_summary = json.loads((exp.REPORT / "pair_affinity_summary.json").read_text(encoding="utf-8"))
    unit_tests = json.loads((exp.REPORT / "unit_test_results.json").read_text(encoding="utf-8"))
    config = {
        "experiment": "TLS Hard Negative Mining + Instance-aware Clustering",
        "date": "2026-12-04",
        "branch": "experiments/hard-negative-instance-clustering-20261204",
        "status": "SCREENING_STOPPED_AFTER_SEED42",
        "stop_reason": "Hard Negative Seed 42 did not improve overall fixed-workpoint F1 or recall over WP50; Seed 43/44 were not started per the stopping rule.",
        "validation": {
            "split": "Split V2",
            "wsi": 57,
            "candidates": 1964,
            "gt": 549,
            "score_threshold": 0.37,
            "box_nms_iou": 0.50,
            "matching": "official center-based one-to-one matching",
        },
        "training": {
            "completed_seeds": [42],
            "not_started_seeds": [43, 44],
            "epochs_control_seed42": 5,
            "epochs_hard_negative_seed42": 2,
            "learning_rate": 5e-5,
            "weight_decay": 1e-4,
            "batch_size": 64,
            "gradient_clip": 10.0,
            "hard_negative_sampling": "50% hard / 25% semi-hard / 25% random, WSI-balanced",
            "hard_negative_pool": {
                "eligible_rows": pool_summary.get("eligible_rows"),
                "quarantine_rows": pool_summary.get("quarantine_rows"),
                "hard_rows": pool_summary.get("hard_rows"),
                "semi_hard_rows": pool_summary.get("semi_hard_rows"),
                "random_rows": pool_summary.get("random_rows"),
            },
        },
        "frozen_inputs": ["FCOS E4", "H-Optimus features", "coordinates", "candidate manifests", "WP50 checkpoints"],
        "test_used": False,
        "polygon_metrics": "NOT_COMPUTED_STOPPED_SCREENING",
        "checkpoint_outputs": {
            "control_seed42": str(exp.OUT / "training/seed_42/CONTROL"),
            "hard_negative_seed42": str(exp.OUT / "training/seed_42/HARD_NEGATIVE"),
        },
    }
    exp.save_json(exp.REPORT / "experiment_config.json", config)
    summary = {
        "status": "SCREENING_STOPPED_AFTER_SEED42",
        "reason": "Hard Negative Seed 42 did not improve overall fixed-workpoint F1/recall over WP50; remaining seeds were intentionally not started.",
        "validation": {"wsi": 57, "candidates": 1964, "gt": 549},
        "completed_seeds": [42],
        "not_started_seeds": [43, 44],
        "fixed_hard_nms": by_model,
        "postprocess_ablation": {
            "WP50_bag_aware_clustering": by_model_method[("WP50", "bag_aware_clustering")],
            "HARD_NEGATIVE_bag_aware_clustering": by_model_method[("HARD_NEGATIVE", "bag_aware_clustering")],
        },
        "history_best": histories,
        "hard_pool": pool_summary,
        "pair_affinity": pair_summary,
        "unit_tests": unit_tests,
        "test_used": False,
        "feature_or_fcos_changed": False,
        "polygon_iou_metrics": "NOT_COMPUTED_STOPPED_SCREENING",
        "experiment_config": config,
    }
    exp.save_json(exp.REPORT / "offline_screening_summary.json", summary)
    seed_summary_path = exp.REPORT / "seed_summary.csv"
    exp.write_csv(seed_summary_path, [
        {"model": "WP50", "seed": "ensemble", **by_model["WP50"]},
        {"model": "CONTROL_CONTINUATION", "seed": 42, **by_model["CONTROL_CONTINUATION"], "best_epoch": histories["CONTROL_seed42"].get("epoch", "")},
        {"model": "HARD_NEGATIVE", "seed": 42, **by_model["HARD_NEGATIVE"], "best_epoch": histories["HARD_NEGATIVE_seed42"].get("epoch", "")},
    ])
    seed_summary_path.write_text(seed_summary_path.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8")
    wp = by_model["WP50"]
    hard = by_model["HARD_NEGATIVE"]
    wp_cluster = by_model_method[("WP50", "bag_aware_clustering")]
    hard_cluster = by_model_method[("HARD_NEGATIVE", "bag_aware_clustering")]
    report = [
        "# Hard Negative Mining + Instance-aware Clustering — Seed-42 Screening",
        "",
        "## Decision",
        "",
        "The experiment was intentionally stopped after Seed 42. Seed 43/44 were not started because the matched Hard Negative arm did not improve the overall fixed-workpoint detection objective over WP50.",
        "",
        "## Fixed Validation workpoint (0.37 + Box NMS 0.50)",
        "",
        "| Model | Recall | Precision | F1 | FP/WSI | Count MAE |",
        "|---|---:|---:|---:|---:|---:|",
        f"| WP50 ensemble | {float(wp['recall_center']):.4f} | {float(wp['precision_center']):.4f} | {float(wp['f1_center']):.4f} | {float(wp['fp_per_wsi_center']):.2f} | {float(wp['total_count_mae']):.2f} |",
        f"| Control continuation, Seed 42 | {float(by_model['CONTROL_CONTINUATION']['recall_center']):.4f} | {float(by_model['CONTROL_CONTINUATION']['precision_center']):.4f} | {float(by_model['CONTROL_CONTINUATION']['f1_center']):.4f} | {float(by_model['CONTROL_CONTINUATION']['fp_per_wsi_center']):.2f} | {float(by_model['CONTROL_CONTINUATION']['total_count_mae']):.2f} |",
        f"| Hard Negative, Seed 42 | {float(hard['recall_center']):.4f} | {float(hard['precision_center']):.4f} | {float(hard['f1_center']):.4f} | {float(hard['fp_per_wsi_center']):.2f} | {float(hard['total_count_mae']):.2f} |",
        "",
        "Hard Negative reduced FP/WSI and Count MAE at this fixed threshold, but also reduced center recall enough that overall F1 remained below WP50. This is a trade-off signal, not a validated replacement.",
        "",
        "## Spatial post-processing ablation",
        "",
        "The same frozen WP50 predictions were also evaluated with Bag-aware clustering. It improves precision, F1 and counting error, but does not preserve the recall-first objective:",
        "",
        "| Frozen predictions / method | Recall | Precision | F1 | FP/WSI | Count MAE |",
        "|---|---:|---:|---:|---:|---:|",
        f"| WP50 + hard NMS (baseline) | {float(wp['recall_center']):.4f} | {float(wp['precision_center']):.4f} | {float(wp['f1_center']):.4f} | {float(wp['fp_per_wsi_center']):.2f} | {float(wp['total_count_mae']):.2f} |",
        f"| WP50 + Bag-aware clustering | {float(wp_cluster['recall_center']):.4f} | {float(wp_cluster['precision_center']):.4f} | {float(wp_cluster['f1_center']):.4f} | {float(wp_cluster['fp_per_wsi_center']):.2f} | {float(wp_cluster['total_count_mae']):.2f} |",
        f"| Hard Negative + Bag-aware clustering | {float(hard_cluster['recall_center']):.4f} | {float(hard_cluster['precision_center']):.4f} | {float(hard_cluster['f1_center']):.4f} | {float(hard_cluster['fp_per_wsi_center']):.2f} | {float(hard_cluster['total_count_mae']):.2f} |",
        "",
        "WP50 + Bag-aware clustering is therefore retained as an optional precision/counting-oriented analysis point, not adopted as the recall-first mainline. No further threshold or clustering search was started.",
        "",
        "## Additional evidence",
        "",
        f"- Train-only hard-negative pool and quarantine completed; see `hard_negative_summary.json` ({pool_summary.get('eligible_rows', 'n/a')} eligible rows; {pool_summary.get('quarantine_rows', 'n/a')} quarantined).",
        f"- Pair-affinity model was fit on Train WSI only; complete-link clustering and unit tests: `{unit_tests.get('status', 'UNKNOWN')}`.",
        "- FCOS, H-Optimus features, candidate manifests and historical checkpoints were frozen.",
        "- Validation FP/FN were not used for training; Test was not read.",
        "- Only Seed 42 completed for the new arms; no claim of multi-seed stability is made, and no additional training was started after the screening decision.",
        "- Polygon-IoU matching and polygon-based AP were not computed in this stopped screening run; Center, Box-IoU and Box AP are available in `final_comparison.csv`.",
        "",
        "## Recommendation",
        "",
        "Do not promote Hard Negative mining to the main pipeline on the current 57-WSI validation set. Keep WP50 hard-NMS as the recall-first mainline. Preserve Bag-aware clustering as an optional precision/counting-oriented workpoint only if a later project decision accepts the recall loss; revisit both directions after additional WSI are annotated.",
        "",
        "## Artifacts",
        "",
        "- `final_comparison.csv`, `matching_metrics.csv`, `per_wsi_metrics.csv`, `clustering_predictions.csv`",
        "- `offline_screening_summary.json`, `seed_summary.csv`",
        "- `hard_negative_manifest.csv`, `pair_affinity_model.json`, `unit_test_results.json`",
    ]
    (exp.REPORT / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "fixed_hard_nms": by_model}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
