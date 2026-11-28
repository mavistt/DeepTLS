from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass
class SlideMetric:
    slide_id: str
    gt_primary: int
    pred_primary: int
    gt_secondary: int
    pred_secondary: int
    joint_exact: int
    primary_abs_error: int
    secondary_abs_error: int
    center_tp: int
    center_fp: int
    center_fn: int


def _centers(boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 2))
    return torch.stack(((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2), dim=1)


def center_match_counts(gt_boxes: torch.Tensor, gt_labels: torch.Tensor, pred_boxes: torch.Tensor,
                        pred_labels: torch.Tensor, pred_scores: torch.Tensor, tolerance_px: float) -> tuple[int, int, int]:
    """Greedy class-aware center matching. Useful for tiny XML marker boxes."""
    tp = fp = fn = 0
    for cls in (0, 1):
        g = _centers(gt_boxes[gt_labels == cls]).cpu()
        mask = pred_labels == cls
        p = _centers(pred_boxes[mask]).cpu()
        scores = pred_scores[mask].cpu()
        order = torch.argsort(scores, descending=True)
        p = p[order]
        used = torch.zeros(len(g), dtype=torch.bool)
        for pc in p:
            if len(g) == 0:
                fp += 1
                continue
            d = torch.linalg.norm(g - pc[None, :], dim=1)
            d[used] = float('inf')
            j = int(torch.argmin(d))
            if float(d[j]) <= tolerance_px:
                used[j] = True
                tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    return tp, fp, fn


def box_iou_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-8)


def iou_match_counts(gt_boxes: torch.Tensor, gt_labels: torch.Tensor, pred_boxes: torch.Tensor,
                     pred_labels: torch.Tensor, pred_scores: torch.Tensor, iou_threshold: float = 0.5) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for cls in (0, 1):
        g = gt_boxes[gt_labels == cls].cpu()
        m = pred_labels == cls
        p, s = pred_boxes[m].cpu(), pred_scores[m].cpu()
        order = torch.argsort(s, descending=True)
        p = p[order]
        used = torch.zeros(len(g), dtype=torch.bool)
        for pb in p:
            if len(g) == 0:
                fp += 1
                continue
            ious = box_iou_matrix(pb[None, :], g)[0]
            ious[used] = -1
            j = int(torch.argmax(ious))
            if float(ious[j]) >= iou_threshold:
                used[j] = True
                tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    return tp, fp, fn


def slide_metric(slide_id: str, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                 pred_boxes: torch.Tensor, pred_labels: torch.Tensor, pred_scores: torch.Tensor,
                 tolerance_px: float) -> SlideMetric:
    gp = int((gt_labels == 0).sum()); gs = int((gt_labels == 1).sum())
    pp = int((pred_labels == 0).sum()); ps = int((pred_labels == 1).sum())
    tp, fp, fn = center_match_counts(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, tolerance_px)
    return SlideMetric(slide_id, gp, pp, gs, ps, int(gp == pp and gs == ps), abs(gp-pp), abs(gs-ps), tp, fp, fn)


def aggregate_slide_metrics(metrics: list[SlideMetric]) -> dict:
    if not metrics:
        return {}
    n = len(metrics)
    tp = sum(m.center_tp for m in metrics); fp = sum(m.center_fp for m in metrics); fn = sum(m.center_fn for m in metrics)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        'n_slides': n,
        'joint_count_exact_accuracy': sum(m.joint_exact for m in metrics) / n,
        'primary_count_mae': sum(m.primary_abs_error for m in metrics) / n,
        'secondary_count_mae': sum(m.secondary_abs_error for m in metrics) / n,
        'mean_count_mae': (sum(m.primary_abs_error + m.secondary_abs_error for m in metrics) / (2*n)),
        'center_precision': precision,
        'center_recall': recall,
        'center_f1': f1,
        'center_tp': tp, 'center_fp': fp, 'center_fn': fn,
    }
