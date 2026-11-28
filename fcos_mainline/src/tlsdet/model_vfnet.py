from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
from torch import Tensor, nn
from torchvision.ops import batched_nms, sigmoid_focal_loss

from .model import FeatureGridFCOS, GridSpec, prepare_training_boxes


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class VFNetLiteHead(nn.Module):
    """Native PyTorch VFNet-style quality-aware proposal head."""

    def __init__(self, channels: int, num_classes: int, num_convs: int = 4):
        super().__init__()
        blocks: list[nn.Module] = []
        for _ in range(num_convs):
            blocks.extend([
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                _group_norm(channels),
                nn.ReLU(inplace=True),
            ])
        self.tower = nn.Sequential(*blocks)
        self.cls_logits = nn.Conv2d(channels, num_classes, 3, padding=1)
        self.bbox_reg = nn.Conv2d(channels, 4, 3, padding=1)
        self.quality_logits = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.constant_(self.cls_logits.bias, -4.595)

    def forward(self, feature: Tensor) -> dict[str, Tensor]:
        x = self.tower(feature)
        return {
            "cls_logits": self.cls_logits(x),
            "bbox_regression": self.bbox_reg(x),
            "quality_logits": self.quality_logits(x),
        }


class FeatureGridVFNetFCOS(nn.Module):
    """Feature-grid detector following the VFNet/FCOS proposal framework.

    A shared feature-grid projector/FPN feeds a torchvision FCOS branch and a
    lightweight quality-aware VFNet-style branch. The two proposal sets are
    merged with class-aware NMS. Candidate MIL remains a refinement stage.
    """

    def __init__(
        self,
        input_dim: int,
        grid_dim: int = 64,
        hidden_dim: int = 64,
        fpn_strides: tuple[int, ...] = (1, 2, 4, 8),
        head_convs: int = 4,
        num_classes: int = 2,
        score_threshold: float = 0.01,
        nms_threshold: float = 0.30,
        detections_per_image: int = 2000,
        topk_candidates: int = 5000,
        vfnet_loss_weight: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.detections_per_image = detections_per_image
        self.topk_candidates = topk_candidates
        self.vfnet_loss_weight = vfnet_loss_weight
        self.base = FeatureGridFCOS(
            input_dim=input_dim,
            grid_dim=grid_dim,
            hidden_dim=hidden_dim,
            fpn_strides=fpn_strides,
            head_convs=head_convs,
            num_classes=num_classes,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            detections_per_image=detections_per_image,
            topk_candidates=topk_candidates,
        )
        self.vfnet = VFNetLiteHead(hidden_dim, num_classes, head_convs)

    def _grid_image(self, features: Tensor, coords: Tensor, spec: GridSpec) -> Tensor:
        return self.base._grid_image(features, coords, spec)

    def _fcos_forward(self, image: Tensor, target: Optional[dict[str, Tensor]] = None):
        detector = self.base.detector
        images, targets = detector.transform([image], [target] if target is not None else None)
        original_sizes = [tuple(image.shape[-2:])]
        features = detector.backbone(images.tensors)
        if isinstance(features, Tensor):
            features = OrderedDict([("0", features)])
        feature_list = list(features.values())
        head_outputs = detector.head(feature_list)
        anchors = detector.anchor_generator(images, feature_list)
        num_anchors_per_level = [x.shape[2] * x.shape[3] for x in feature_list]
        if detector.training:
            losses = detector.compute_loss(targets, head_outputs, anchors, num_anchors_per_level)
            return feature_list, losses, None, images, original_sizes
        split_head_outputs = {
            k: list(v.split(num_anchors_per_level, dim=1)) for k, v in head_outputs.items()
        }
        split_anchors = [list(a.split(num_anchors_per_level)) for a in anchors]
        detections = detector.postprocess_detections(split_head_outputs, split_anchors, images.image_sizes)
        detections = detector.transform.postprocess(detections, images.image_sizes, original_sizes)
        return feature_list, {}, detections[0], images, original_sizes

    @staticmethod
    def _assign_targets(boxes: Tensor, labels: Tensor, height: int, width: int):
        device = boxes.device
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device, dtype=boxes.dtype) + 0.5,
            torch.arange(width, device=device, dtype=boxes.dtype) + 0.5,
            indexing="ij",
        )
        points = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1)
        n = len(points)
        cls = torch.full((n,), -1, dtype=torch.long, device=device)
        reg = torch.zeros((n, 4), dtype=boxes.dtype, device=device)
        quality = torch.zeros((n,), dtype=boxes.dtype, device=device)
        if len(boxes) == 0:
            return cls, reg, quality
        left = points[:, None, 0] - boxes[None, :, 0]
        top = points[:, None, 1] - boxes[None, :, 1]
        right = boxes[None, :, 2] - points[:, None, 0]
        bottom = boxes[None, :, 3] - points[:, None, 1]
        distances = torch.stack((left, top, right, bottom), dim=-1)
        inside = distances.min(dim=-1).values >= 0
        areas = ((boxes[:, 2] - boxes[:, 0]).clamp_min(1e-3)
                 * (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-3))
        area_matrix = areas[None, :].expand(n, -1).clone()
        area_matrix[~inside] = torch.inf
        min_area, assignment = area_matrix.min(dim=1)
        positive = torch.isfinite(min_area)
        if positive.any():
            selected = distances[positive, assignment[positive]]
            cls[positive] = labels[assignment[positive]]
            reg[positive] = selected
            lr = selected[:, [0, 2]]
            tb = selected[:, [1, 3]]
            quality[positive] = torch.sqrt(
                (lr.min(dim=1).values / lr.max(dim=1).values.clamp_min(1e-6))
                * (tb.min(dim=1).values / tb.max(dim=1).values.clamp_min(1e-6))
            )
        return cls, reg, quality

    def _vfnet_loss(self, features: list[Tensor], boxes: Tensor, labels: Tensor) -> dict[str, Tensor]:
        out = self.vfnet(features[0])
        _, _, h, w = out["cls_logits"].shape
        cls_target, reg_target, quality_target = self._assign_targets(boxes, labels, h, w)
        cls_logits = out["cls_logits"].permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        reg_pred = out["bbox_regression"].permute(0, 2, 3, 1).reshape(-1, 4).relu()
        quality_pred = out["quality_logits"].permute(0, 2, 3, 1).reshape(-1)
        foreground = cls_target >= 0
        target_onehot = torch.zeros_like(cls_logits)
        if foreground.any():
            target_onehot[foreground, cls_target[foreground]] = 1.0
        loss_cls = sigmoid_focal_loss(cls_logits, target_onehot, reduction="sum") / max(1, int(foreground.sum()))
        if foreground.any():
            loss_box = nn.functional.smooth_l1_loss(reg_pred[foreground], reg_target[foreground], reduction="sum") / int(foreground.sum())
            loss_quality = nn.functional.binary_cross_entropy_with_logits(quality_pred[foreground], quality_target[foreground], reduction="sum") / int(foreground.sum())
        else:
            loss_box = reg_pred.sum() * 0.0
            loss_quality = quality_pred.sum() * 0.0
        return {
            "vfnet_classification": loss_cls,
            "vfnet_bbox_regression": loss_box,
            "vfnet_quality": loss_quality,
        }

    @staticmethod
    def _decode_vfnet(out: dict[str, Tensor], score_threshold: float, topk: int, nms_threshold: float, detections_per_image: int):
        cls = out["cls_logits"].sigmoid()[0]
        quality = out["quality_logits"].sigmoid()[0, 0]
        reg = out["bbox_regression"].relu()[0]
        h, w = quality.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(h, device=reg.device, dtype=reg.dtype) + 0.5,
            torch.arange(w, device=reg.device, dtype=reg.dtype) + 0.5,
            indexing="ij",
        )
        centers = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        distances = reg.permute(1, 2, 0).reshape(-1, 4)
        boxes = torch.stack((centers[:, 0] - distances[:, 0], centers[:, 1] - distances[:, 1],
                             centers[:, 0] + distances[:, 2], centers[:, 1] + distances[:, 3]), dim=1)
        boxes = boxes[:, None, :].expand(-1, cls.shape[0], -1).reshape(-1, 4)
        scores = (cls.permute(1, 2, 0) * quality[..., None]).reshape(-1)
        labels = torch.arange(cls.shape[0], device=cls.device).view(1, 1, -1).expand(h, w, -1).reshape(-1)
        keep = scores >= score_threshold
        if not keep.any():
            return {"boxes": boxes.new_zeros((0, 4)), "scores": scores.new_zeros((0,)), "labels": labels.new_zeros((0,), dtype=torch.long)}
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if len(scores) > topk:
            order = scores.topk(topk).indices
            boxes, scores, labels = boxes[order], scores[order], labels[order]
        keep = batched_nms(boxes, scores, labels, nms_threshold)[:detections_per_image]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    @staticmethod
    def _merge(a: dict[str, Tensor], b: dict[str, Tensor], nms_threshold: float, detections_per_image: int):
        boxes = torch.cat((a["boxes"], b["boxes"]), dim=0)
        scores = torch.cat((a["scores"], b["scores"]), dim=0)
        labels = torch.cat((a["labels"], b["labels"]), dim=0)
        if not len(boxes):
            return {"boxes": boxes, "scores": scores, "labels": labels}
        keep = batched_nms(boxes, scores, labels, nms_threshold)[:detections_per_image]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    def forward_train(self, features: Tensor, coords: Tensor, spec: GridSpec, boxes_level0: Tensor, labels: Tensor, min_target_cells: float = 0.0):
        image = self._grid_image(features, coords, spec)
        grid_boxes = prepare_training_boxes(
            boxes_level0.to(image.device, dtype=torch.float32),
            spec,
            min_target_cells,
        )
        target = {"boxes": grid_boxes, "labels": labels.to(image.device, dtype=torch.long)}
        fpn_features, fcos_losses, _, _, _ = self._fcos_forward(image, target)
        vf_losses = self._vfnet_loss(fpn_features, grid_boxes, target["labels"])
        losses = dict(fcos_losses)
        for key, value in vf_losses.items():
            losses[key] = value * self.vfnet_loss_weight
        return losses

    def forward(self, features: Tensor, coords: Tensor, spec: GridSpec, boxes_level0: Tensor, labels: Tensor, min_target_cells: float = 0.0):
        return self.forward_train(features, coords, spec, boxes_level0, labels, min_target_cells)

    @torch.no_grad()
    def predict(self, features: Tensor, coords: Tensor, spec: GridSpec, score_threshold: float = 0.0):
        image = self._grid_image(features, coords, spec)
        fpn_features, _, fcos, _, _ = self._fcos_forward(image, None)
        vf = self._decode_vfnet(self.vfnet(fpn_features[0]), max(score_threshold, self.score_threshold), self.topk_candidates, self.nms_threshold, self.detections_per_image)
        fcos_scaled = {"boxes": fcos["boxes"] * float(spec.stride), "scores": fcos["scores"], "labels": fcos["labels"]}
        vf_scaled = {"boxes": vf["boxes"] * float(spec.stride), "scores": vf["scores"], "labels": vf["labels"]}
        return self._merge(fcos_scaled, vf_scaled, self.nms_threshold, self.detections_per_image)
