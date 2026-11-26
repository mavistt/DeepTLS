"""Geometry and duplicate suppression utilities for WSI inference."""

from __future__ import annotations

from typing import Iterable

import torch
from torchvision.ops import nms


def map_tile_boxes_to_wsi(
    boxes: torch.Tensor,
    *,
    origin_x: int | float,
    origin_y: int | float,
    tile_size_level0: int,
    model_input_size: int,
) -> torch.Tensor:
    """Map boxes from a square model input back to level-0 WSI coordinates."""

    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError(f"boxes must have shape [N,4], got {tuple(boxes.shape)}")
    scale = float(tile_size_level0) / float(model_input_size)
    offsets = boxes.new_tensor([float(origin_x), float(origin_y), float(origin_x), float(origin_y)])
    return boxes * scale + offsets


def class_aware_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> torch.Tensor:
    """Run NMS independently per TLS class and return score-sorted indices."""

    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [N,4]")
    if not (len(boxes) == len(scores) == len(labels)):
        raise ValueError("boxes, scores and labels must have equal length")
    kept: list[torch.Tensor] = []
    for label in torch.unique(labels, sorted=True):
        class_indices = torch.nonzero(labels == label, as_tuple=False).flatten()
        if len(class_indices):
            kept.append(class_indices[nms(boxes[class_indices], scores[class_indices], iou_threshold)])
    if not kept:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    result = torch.cat(kept)
    # Stable tie-break by original index after descending score.
    ordered = sorted(result.tolist(), key=lambda index: (-float(scores[index]), int(index)))
    if max_detections is not None:
        ordered = ordered[: max(0, int(max_detections))]
    return torch.tensor(ordered, dtype=torch.long, device=boxes.device)


def merge_tile_predictions(
    predictions: Iterable[dict[str, object]],
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.05,
    max_detections: int | None = None,
) -> dict[str, torch.Tensor]:
    """Map and merge tile detections before WSI-level counting."""

    mapped_boxes: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for prediction in predictions:
        box = prediction["boxes"]
        score = prediction["scores"]
        label = prediction["labels"]
        if not isinstance(box, torch.Tensor) or not isinstance(score, torch.Tensor) or not isinstance(label, torch.Tensor):
            raise TypeError("prediction boxes/scores/labels must be torch tensors")
        keep = score >= float(score_threshold)
        if not bool(keep.any()):
            continue
        mapped_boxes.append(
            map_tile_boxes_to_wsi(
                box[keep],
                origin_x=prediction["origin_x"],
                origin_y=prediction["origin_y"],
                tile_size_level0=int(prediction["tile_size_level0"]),
                model_input_size=int(prediction["model_input_size"]),
            )
        )
        scores.append(score[keep])
        labels.append(label[keep])
    if not mapped_boxes:
        return {
            "boxes": torch.empty((0, 4), dtype=torch.float32),
            "scores": torch.empty((0,), dtype=torch.float32),
            "labels": torch.empty((0,), dtype=torch.int64),
        }
    all_boxes = torch.cat(mapped_boxes)
    all_scores = torch.cat(scores)
    all_labels = torch.cat(labels)
    keep = class_aware_nms(
        all_boxes,
        all_scores,
        all_labels,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )
    return {"boxes": all_boxes[keep], "scores": all_scores[keep], "labels": all_labels[keep]}

