from __future__ import annotations

import json
from pathlib import Path

import hard_negative_instance_clustering_20261204 as exp


def coerce_prediction_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        item = dict(row)
        if "box" in item and isinstance(item["box"], str):
            item["box"] = exp.ast.literal_eval(item["box"])
        if "center" in item and isinstance(item["center"], str):
            item["center"] = exp.parse_center(item["center"])
        for key in ("candidate_id", "bag_size"):
            if key in item and str(item[key]).strip():
                item[key] = int(float(item[key]))
        for key in ("p_tls", "native_score", "seed_std"):
            if key in item and str(item[key]).strip():
                item[key] = float(item[key])
        out.append(item)
    return out


def best_history_row(path: Path) -> dict:
    rows = exp.read_csv(path)
    if not rows:
        return {}
    return max(rows, key=lambda r: float(r.get("selection_f1", -1.0)))


def light_metrics(rows: list[dict], slides: dict[str, dict], method: str, pair_model: dict, threshold: float = exp.FIXED_THRESHOLD) -> tuple[dict, list[dict], list[dict]]:
    fixed = exp.postprocess(rows, method, threshold, pair_model)
    all_rows = exp.postprocess(rows, method, 0.0, pair_model)
    center = exp.center_match(fixed, slides)
    box50 = exp.iou_match(fixed, slides, "box", 0.50)
    box75 = exp.iou_match(fixed, slides, "box", 0.75)
    aps = [exp.detection_ap(all_rows, slides, "box", t) for t in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)]
    result = {
        "method": method,
        "threshold": threshold,
        "n_fixed_predictions": len(fixed),
        "n_all_predictions_after_postprocess": len(all_rows),
        **{k: v for k, v in center.items() if k != "per"},
        "precision_box_iou50": box50["precision"],
        "recall_box_iou50": box50["recall"],
        "f1_box_iou50": box50["f1"],
        "precision_box_iou75": box75["precision"],
        "recall_box_iou75": box75["recall"],
        "f1_box_iou75": box75["f1"],
        "ap50_box": aps[0],
        "ap75_box": aps[5],
        "map50_95_box": sum(aps) / len(aps),
        "polygon_iou_metrics": "NOT_COMPUTED_STOPPED_SCREENING",
    }
    per = [{"method": method, **p} for p in center["per"]]
    cluster_rows = []
    if method == "bag_aware_clustering":
        for r in fixed:
            cluster_rows.append({
                "slide_id": r["slide_id"],
                "candidate_id": r["candidate_id"],
                "p_tls": r["p_tls"],
                "cluster_id": r.get("cluster_id", ""),
                "cluster_size": r.get("cluster_size", 1),
                "cluster_cohesion": r.get("cluster_cohesion", 1.0),
                "is_representative": r.get("is_representative", 1),
                "representative_reason": r.get("representative_reason", ""),
            })
    return result, per, cluster_rows


def light_evaluate(wp_rows: list[dict], hard_rows: list[dict], control_rows: list[dict], slides: dict[str, dict], pair_model: dict, records: list[dict]) -> dict:
    models = {"WP50": wp_rows, "CONTROL_CONTINUATION": control_rows, "HARD_NEGATIVE": hard_rows}
    comparison, per_rows, cluster_rows = [], [], []
    for name, rows in models.items():
        for method in ("hard_nms", "soft_nms", "bag_aware_clustering"):
            metric, per, clusters = light_metrics(rows, slides, method, pair_model)
            comparison.append({"model": name, **metric})
            per_rows.extend({"model": name, **r} for r in per)
            if method == "bag_aware_clustering":
                cluster_rows.extend({"model": name, **r} for r in clusters)
    exp.write_csv(exp.REPORT / "final_comparison.csv", comparison)
    exp.write_csv(exp.REPORT / "matching_metrics.csv", comparison)
    exp.write_csv(exp.REPORT / "per_wsi_metrics.csv", per_rows)
    exp.write_csv(exp.REPORT / "clustering_predictions.csv", cluster_rows)
    exp.save_json(exp.REPORT / "evaluation_provenance.json", {
        "validation_candidates": len(records),
        "validation_wsi": len(slides),
        "validation_gt": sum(len(s.get("gt", [])) for s in slides.values()),
        "fixed_threshold": exp.FIXED_THRESHOLD,
        "box_nms_iou": exp.BOX_NMS_IOU,
        "pair_affinity_threshold": exp.PAIR_AFFINITY_THRESHOLD,
        "test_used": False,
        "polygon_iou_metrics": "NOT_COMPUTED_STOPPED_SCREENING",
    })
    eligible = [r for r in comparison if r["recall_center"] >= 0.70]
    recommended = max(eligible or comparison, key=lambda r: (r["f1_center"], -r["fp_per_wsi_center"], r["recall_center"]))
    return {"comparison": comparison, "recommended": recommended}


def main() -> None:
    exp.REPORT.mkdir(parents=True, exist_ok=True)
    exp.torch.set_num_threads(6)
    exp.torch.set_num_interop_threads(1)

    val_slides = exp.base.load_slides("val")
    val_records = exp.load_val_records(val_slides)
    wp_rows = exp.load_wp50_ensemble(val_records)
    control_rows = coerce_prediction_rows(exp.read_csv(exp.OUT / "training/seed_42/CONTROL/validation_predictions.csv"))
    hard_rows = coerce_prediction_rows(exp.read_csv(exp.OUT / "training/seed_42/HARD_NEGATIVE/validation_predictions.csv"))
    pair_model = json.loads((exp.REPORT / "pair_affinity_model.json").read_text(encoding="utf-8"))

    evaluation = light_evaluate(wp_rows, hard_rows, control_rows, val_slides, pair_model, val_records)
    comparison = evaluation["comparison"]
    fixed = [r for r in comparison if r["postprocess"] == "hard_nms"]
    by_model = {r["model"]: r for r in fixed}

    histories = {
        "CONTROL_seed42": best_history_row(exp.OUT / "training/seed_42/CONTROL/training_history.csv"),
        "HARD_NEGATIVE_seed42": best_history_row(exp.OUT / "training/seed_42/HARD_NEGATIVE/training_history.csv"),
    }
    pool_summary = json.loads((exp.REPORT / "hard_negative_summary.json").read_text(encoding="utf-8"))
    pair_summary = json.loads((exp.REPORT / "pair_affinity_summary.json").read_text(encoding="utf-8"))
    unit_tests = json.loads((exp.REPORT / "unit_test_results.json").read_text(encoding="utf-8"))
    summary = {
        "status": "SCREENING_STOPPED_AFTER_SEED42",
        "reason": "Hard Negative Seed 42 did not improve overall fixed-workpoint F1/recall over WP50; remaining seeds were intentionally not started.",
        "validation": {"wsi": len(val_slides), "candidates": len(val_records), "gt": sum(len(s.get("gt", [])) for s in val_slides.values())},
        "completed_seeds": [42],
        "not_started_seeds": [43, 44],
        "fixed_hard_nms": by_model,
        "history_best": histories,
        "hard_pool": pool_summary,
        "pair_affinity": pair_summary,
        "unit_tests": unit_tests,
        "test_used": False,
        "feature_or_fcos_changed": False,
    }
    exp.save_json(exp.REPORT / "offline_screening_summary.json", summary)
    exp.write_csv(exp.REPORT / "seed_summary.csv", [
        {"model": "WP50", "seed": "ensemble", **by_model["WP50"]},
        {"model": "CONTROL_CONTINUATION", "seed": 42, **by_model["CONTROL_CONTINUATION"], "best_epoch": histories["CONTROL_seed42"].get("epoch", "")},
        {"model": "HARD_NEGATIVE", "seed": 42, **by_model["HARD_NEGATIVE"], "best_epoch": histories["HARD_NEGATIVE_seed42"].get("epoch", "")},
    ])

    wp = by_model["WP50"]
    hard = by_model["HARD_NEGATIVE"]
    report = [
        "# Hard Negative Mining + Instance-aware Clustering — Seed-42 Screening",
        "",
        "## Decision",
        "",
        "The experiment was intentionally stopped after Seed 42. Seed 43/44 were not started because the first matched Hard Negative arm did not improve the overall fixed-workpoint detection objective over WP50.",
        "",
        "## Fixed Validation workpoint (0.37 + Box NMS 0.50)",
        "",
        "| Model | Recall | Precision | F1 | FP/WSI | Count MAE |",
        "|---|---:|---:|---:|---:|---:|",
        f"| WP50 ensemble | {wp['recall_center']:.4f} | {wp['precision_center']:.4f} | {wp['f1_center']:.4f} | {wp['fp_per_wsi_center']:.2f} | {wp['total_count_mae']:.2f} |",
        f"| Control continuation, Seed 42 | {by_model['CONTROL_CONTINUATION']['recall_center']:.4f} | {by_model['CONTROL_CONTINUATION']['precision_center']:.4f} | {by_model['CONTROL_CONTINUATION']['f1_center']:.4f} | {by_model['CONTROL_CONTINUATION']['fp_per_wsi_center']:.2f} | {by_model['CONTROL_CONTINUATION']['total_count_mae']:.2f} |",
        f"| Hard Negative, Seed 42 | {hard['recall_center']:.4f} | {hard['precision_center']:.4f} | {hard['f1_center']:.4f} | {hard['fp_per_wsi_center']:.2f} | {hard['total_count_mae']:.2f} |",
        "",
        "Hard Negative reduced FP/WSI and Count MAE at this fixed threshold, but also reduced center recall enough that overall F1 remained below WP50. This is a trade-off signal, not a validated replacement.",
        "",
        "## Additional evidence",
        "",
        f"- Train-only hard-negative pool and quarantine completed; see `hard_negative_summary.json` ({pool_summary.get('eligible_count', 'n/a')} eligible rows).",
        f"- Pair-affinity model was fit on Train WSI only; complete-link clustering and unit tests: `{unit_tests.get('status', 'UNKNOWN')}`.",
        "- FCOS, H-Optimus features, candidate manifests and historical checkpoints were frozen.",
        "- Validation FP/FN were not used for training; Test was not read.",
        "- Only Seed 42 completed for the new arms; no claim of multi-seed stability is made.",
        "- Polygon-IoU matching and polygon-based AP were not computed in this stopped screening run; the comparison table contains Center and Box-IoU metrics plus Box AP.",
        "",
        "## Recommendation",
        "",
        "Do not promote Hard Negative mining or Bag-aware clustering to the main pipeline on the current 57-WSI validation set. Preserve the artifacts as a screening result and revisit after additional WSI are annotated; if revisited, use the same matched Control/Hard design and evaluate the recall-preserving workpoint before optimizing FP.",
        "",
        "## Artifacts",
        "",
        "- `final_comparison.csv`, `matching_metrics.csv`, `per_wsi_metrics.csv`, `clustering_predictions.csv`",
        "- `offline_screening_summary.json`, `seed_summary.csv`",
        "- `hard_negative_manifest.csv`, `pair_affinity_model.json`, `unit_test_results.json`",
    ]
    (exp.REPORT / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
