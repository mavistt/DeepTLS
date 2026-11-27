#!/usr/bin/env python3
"""Trace RPN/RoI/final failures for the latest single-class checkpoint on Val.

This is an evidence-producing diagnostic, not a model-selection shortcut.  It
uses the frozen original Val tile pool, disables the RoI score cutoff during
the trace, preserves original Primary/Secondary metadata, and writes one row
per GT instance.  Stage flags can co-occur.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import DeepTLSTileDataset
from train_single_tls import box_iou_one_to_many, make_model, mask_iou, one_to_one_matches
from diagnose_localization import Trace, max_iou_per_gt, postprocess_at, raw_topk_boxes, rpn_capacity_boxes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--manifest-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output-prefix", default="")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--visual-limit", type=int, default=48)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    args = parser.parse_args()
    import torch
    from torchvision.ops.boxes import box_iou

    args.deeptls_root = args.deeptls_root.resolve()
    args.old_root = args.old_root.resolve()
    args.cache_dir = (args.cache_dir or (args.deeptls_root / "data/cache/rgb_s1024_v2")).resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    input_size = int(checkpoint.get("input_size", 512))
    data_root = args.deeptls_root / "data/manifests/deeptls"
    dataset = DeepTLSTileDataset(
        manifest_path=data_root / f"{args.manifest_prefix}_manifest.csv",
        target_map_path=data_root / f"{args.manifest_prefix}_target_map.csv",
        old_root=args.old_root,
        split=args.split,
        task_mode="single_tls",
        rgb_cache_dir=args.cache_dir,
    )
    if args.max_tiles is not None:
        dataset.rows = dataset.rows[: max(0, int(args.max_tiles))]
    missing = [row["tile_id"] for row in dataset.rows if not (args.cache_dir / f"{row['tile_id']}.png").exists()]
    if missing:
        raise RuntimeError(f"cache missing {len(missing)} validation tiles")

    model = make_model(None, input_size)
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device)
    model.eval()
    model.roi_heads.score_thresh = float(args.score_threshold)
    model.roi_heads.detections_per_img = 100

    rows: list[dict[str, Any]] = []
    rpn_summary: dict[str, dict[str, list[float]]] = {"raw_topk": {}, "post_nms_topk": {}}
    visual_dir = args.deeptls_root / "reports/deeptls/single_tls_diagnostics"
    visual_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with torch.no_grad():
        for tile_index in range(len(dataset)):
            image, target, meta = dataset[tile_index]
            trace = Trace(model)
            prediction = model([image.to(args.device)])[0]
            values = trace.values
            trace.close()
            gt_boxes = target["boxes"].numpy()
            gt_labels = target["labels"].numpy()
            transformed_size = values["rpn_image_shapes"][0]
            scale_x = transformed_size[1] / image.shape[-1]
            scale_y = transformed_size[0] / image.shape[-2]
            gt_transformed = gt_boxes.copy()
            gt_transformed[:, [0, 2]] *= scale_x
            gt_transformed[:, [1, 3]] *= scale_y
            anchors = values["anchors"][0].detach().cpu().numpy()
            anchor_max = max_iou_per_gt(gt_transformed, anchors)
            raw_values: dict[int, np.ndarray] = {}
            post_values: dict[int, np.ndarray] = {}
            for capacity in (20, 100, 300, 1000):
                raw_boxes, _ = raw_topk_boxes(trace, capacity)
                post_boxes, _ = rpn_capacity_boxes(model, trace, capacity)
                raw_values[capacity] = max_iou_per_gt(gt_transformed, raw_boxes)
                post_values[capacity] = max_iou_per_gt(gt_transformed, post_boxes)
                rpn_summary["raw_topk"].setdefault(str(capacity), []).extend(raw_values[capacity].tolist())
                rpn_summary["post_nms_topk"].setdefault(str(capacity), []).extend(post_values[capacity].tolist())

            roi_proposals = values["roi_proposals"][0].detach().cpu().numpy()
            roi_input_max = max_iou_per_gt(gt_transformed, roi_proposals)
            logits = values["roi_class_logits"]
            regression = values["roi_box_regression"]
            proposals_tensor = values["roi_proposals"]
            decoded = model.roi_heads.box_coder.decode(regression, proposals_tensor)
            decoded = decoded.reshape(decoded.shape[0], -1, 4)[:, 1:, :].detach().cpu().numpy()
            probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
            reg_max: list[float] = []
            reg_choice: list[tuple[int, int, float]] = []
            for gt_box in gt_transformed:
                per_class = np.asarray([box_iou(torch.tensor(gt_box[None, :]), torch.tensor(decoded[:, class_id, :])).numpy().max(initial=0.0) for class_id in range(decoded.shape[1])])
                class_id = int(per_class.argmax())
                candidate_ious = box_iou(torch.tensor(gt_box[None, :]), torch.tensor(decoded[:, class_id, :])).numpy()[0]
                candidate = int(candidate_ious.argmax())
                reg_max.append(float(per_class.max()))
                reg_choice.append((candidate, class_id, float(candidate_ious[candidate])))

            final = {key: value.detach().cpu().numpy() for key, value in prediction.items()}
            final_matches = one_to_one_matches(gt_boxes, final["boxes"], gt_labels, final["labels"], False)
            masks = (final.get("masks", np.zeros((0, 1, input_size, input_size)))[:, 0] >= 0.5)
            for gt_index, gt_box in enumerate(gt_boxes):
                match = final_matches.get(gt_index)
                final_iou = float(match[1]) if match else 0.0
                pred_index = int(match[0]) if match else -1
                final_score = float(final["scores"][pred_index]) if pred_index >= 0 else 0.0
                final_mask_iou = mask_iou(target["masks"][gt_index].numpy().astype(bool), masks[pred_index]) if pred_index >= 0 else 0.0
                reg_candidate, reg_class, reg_class_iou = reg_choice[gt_index]
                reg_prob = probabilities[reg_candidate] if reg_candidate < len(probabilities) else np.zeros((2,))
                xmin, ymin, xmax, ymax = [float(value) for value in gt_box]
                tile_size = float(meta["tile_size_level0"])
                boundary_distance = min(xmin, ymin, tile_size - xmax, tile_size - ymax)
                visible_shortest = min(xmax - xmin, ymax - ymin)
                resized_shortest = visible_shortest * min(scale_x, scale_y)
                size_bin = "small" if resized_shortest < 64 else "medium" if resized_shortest < 128 else "large"
                rows.append({
                    "tile_id": meta["tile_id"],
                    "wsi_id": meta["wsi_id"],
                    "instance_id": meta["instance_ids"][gt_index],
                    "source_class_id": int(meta["source_class_ids"][gt_index]) - 1,
                    "original_shortest_side_px": visible_shortest,
                    "resized_shortest_side_px": resized_shortest,
                    "size_bin": size_bin,
                    "tile_boundary_distance_px": boundary_distance,
                    "tile_center_distance_px": float(np.hypot((xmin + xmax) / 2 - tile_size / 2, (ymin + ymax) / 2 - tile_size / 2)),
                    "anchor_max_iou": float(anchor_max[gt_index]),
                    "raw_rpn_max_iou_at20": float(raw_values[20][gt_index]),
                    "raw_rpn_max_iou_at100": float(raw_values[100][gt_index]),
                    "raw_rpn_max_iou_at300": float(raw_values[300][gt_index]),
                    "raw_rpn_max_iou_at1000": float(raw_values[1000][gt_index]),
                    "post_nms_rpn_max_iou_at20": float(post_values[20][gt_index]),
                    "post_nms_rpn_max_iou_at100": float(post_values[100][gt_index]),
                    "post_nms_rpn_max_iou_at300": float(post_values[300][gt_index]),
                    "post_nms_rpn_max_iou_at1000": float(post_values[1000][gt_index]),
                    "roi_input_max_iou": float(roi_input_max[gt_index]),
                    "roi_regressed_max_iou": float(reg_max[gt_index]),
                    "roi_regressed_class_id": int(reg_class + 1),
                    "roi_regressed_class_prob_background": float(reg_prob[0]) if len(reg_prob) > 0 else 0.0,
                    "roi_regressed_class_prob_tls": float(reg_prob[1]) if len(reg_prob) > 1 else 0.0,
                    "roi_regressed_best_iou": reg_class_iou,
                    "final_box_iou": final_iou,
                    "final_score": final_score,
                    "final_mask_iou": float(final_mask_iou),
                    "final_prediction_count": int(len(final["boxes"])),
                    "rpn_actual_top20_failure": bool(post_values[20][gt_index] < 0.5),
                    "rpn_capacity_failure_at1000": bool(post_values[1000][gt_index] < 0.5),
                    "roi_input_failure": bool(roi_input_max[gt_index] < 0.5),
                    "roi_regression_failure": bool(roi_input_max[gt_index] >= 0.5 and reg_max[gt_index] < 0.5),
                    "classification_or_score_failure": bool(reg_max[gt_index] >= 0.5 and final_iou < 0.5),
                    "mask_only_failure": bool(final_iou >= 0.5 and final_mask_iou < 0.5),
                })
            if tile_index < args.visual_limit:
                from diagnose_localization import render_tile

                render_tile(image, gt_boxes, gt_labels, final, visual_dir / f"{meta['tile_id']}.png", meta["tile_id"])
            if tile_index == 0 or (tile_index + 1) % 50 == 0:
                print(json.dumps({"evaluation_tile": tile_index + 1, "tiles": len(dataset)}), flush=True)

    report_root = args.deeptls_root / "reports/deeptls"
    output_prefix = f"{args.output_prefix}_" if args.output_prefix else ""
    output_csv = report_root / f"{output_prefix}per_instance_error_diagnosis.csv"
    write_csv(output_csv, rows)
    rpn_out: dict[str, Any] = {}
    for stage, values_by_capacity in rpn_summary.items():
        rpn_out[stage] = {}
        for capacity, values in values_by_capacity.items():
            values_array = np.asarray(values, dtype=np.float64)
            rpn_out[stage][capacity] = {
                "instance_count": int(len(values_array)),
                "recall_iou_0_3": float((values_array >= 0.3).mean()),
                "recall_iou_0_5": float((values_array >= 0.5).mean()),
                "recall_iou_0_75": float((values_array >= 0.75).mean()),
                "mean_max_iou": float(values_array.mean()) if len(values_array) else 0.0,
            }
    rpn_path = report_root / f"{output_prefix}single_tls_rpn_proposal_recall.json"
    rpn_path.write_text(json.dumps(rpn_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage_keys = ["rpn_actual_top20_failure", "rpn_capacity_failure_at1000", "roi_input_failure", "roi_regression_failure", "classification_or_score_failure", "mask_only_failure"]
    summary = {
        "status": "PASS_WITH_LIMITATION",
        "checkpoint": str(args.checkpoint),
        "manifest_prefix": args.manifest_prefix,
        "split": args.split,
        "output_prefix": args.output_prefix,
        "tile_count": len(dataset),
        "instance_count": len(rows),
        "score_threshold": args.score_threshold,
        "input_size": input_size,
        "elapsed_seconds": time.perf_counter() - started,
        "stage_failure_counts": {key: sum(bool(row[key]) for row in rows) for key in stage_keys},
        "box_recall_iou_0_5": sum(row["final_box_iou"] >= 0.5 for row in rows) / len(rows) if rows else 0.0,
        "mask_recall_iou_0_5": sum(row["final_mask_iou"] >= 0.5 for row in rows) / len(rows) if rows else 0.0,
        "by_source_class": {
            str(source_id): {
                "count": sum(row["source_class_id"] == source_id for row in rows),
                "box_recall_iou_0_5": sum(row["source_class_id"] == source_id and row["final_box_iou"] >= 0.5 for row in rows) / max(1, sum(row["source_class_id"] == source_id for row in rows)),
            }
            for source_id in (0, 1)
        },
        "by_size_bin": {
            size: {
                "count": sum(row["size_bin"] == size for row in rows),
                "box_recall_iou_0_5": sum(row["size_bin"] == size and row["final_box_iou"] >= 0.5 for row in rows) / max(1, sum(row["size_bin"] == size for row in rows)),
            }
            for size in ("small", "medium", "large")
        },
        "per_instance_csv": str(output_csv),
        "visual_directory": str(visual_dir),
        "limitations": [
            "Val pool is the audited annotation-bearing tile pool; unlabeled WSI regions are not treated as verified negatives.",
            "Stage flags are non-exclusive diagnostic observations.",
            "Formal WSI-level recall/counting remains restricted by annotation completeness.",
        ],
    }
    summary_path = report_root / f"{output_prefix}single_tls_error_diagnosis.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Single-class TLS per-instance error diagnosis",
        "",
        f"- Status: **{summary['status']}**",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Val tiles / GT instances: `{len(dataset)}` / `{len(rows)}`",
        f"- Box Recall@0.5: `{summary['box_recall_iou_0_5']:.4f}`; Mask Recall@0.5: `{summary['mask_recall_iou_0_5']:.4f}`",
        "",
        "## Non-exclusive failure flags",
        "",
        "```json",
        json.dumps(summary["stage_failure_counts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "These are stage-associated observations, not mutually exclusive causal labels.",
        "",
        "## Artifacts",
        "",
        f"- Per-instance CSV: `{output_csv}`",
        f"- RPN recall: `{report_root / 'single_tls_rpn_proposal_recall.json'}`",
        f"- Visuals: `{visual_dir}`",
        "",
        "Formal WSI-level interpretation remains limited by annotation completeness.",
    ]
    (report_root / f"{output_prefix}error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "tile_count": len(dataset), "instance_count": len(rows), "box_recall_iou_0_5": summary["box_recall_iou_0_5"], "mask_recall_iou_0_5": summary["mask_recall_iou_0_5"], "stage_failure_counts": summary["stage_failure_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
