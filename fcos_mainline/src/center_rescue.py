from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> int:
    """CenterNet/CornerNet radius construction for a 2-D box."""
    h, w = float(height), float(width)
    a1 = 1.0; b1 = h + w; c1 = w * h * (1.0 - min_overlap) / (1.0 + min_overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))) / 2.0
    a2 = 4.0; b2 = 2.0 * (h + w); c2 = (1.0 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))) / 2.0
    a3 = 4.0 * min_overlap; b3 = -2.0 * min_overlap * (h + w); c3 = (min_overlap - 1.0) * w * h
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))) / (2.0 * a3)
    return max(0, int(math.floor(min(r1, r2, r3))))


def draw_umich_gaussian(heatmap: torch.Tensor, center_y: int, center_x: int, radius: int, value: float = 1.0) -> None:
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    y = torch.arange(diameter, device=heatmap.device, dtype=heatmap.dtype) - radius
    x = torch.arange(diameter, device=heatmap.device, dtype=heatmap.dtype) - radius
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    gaussian = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)) * float(value)
    height, width = heatmap.shape[-2:]
    left, right = min(center_x, radius), min(width - center_x, radius + 1)
    top, bottom = min(center_y, radius), min(height - center_y, radius + 1)
    if left <= 0 or right <= 0 or top <= 0 or bottom <= 0:
        return
    patch = heatmap[center_y - top:center_y + bottom, center_x - left:center_x + right]
    heatmap[center_y - top:center_y + bottom, center_x - left:center_x + right] = torch.maximum(
        patch, gaussian[radius - top:radius + bottom, radius - left:radius + right]
    )


def center_focal_loss(logits: torch.Tensor, target: torch.Tensor, active: torch.Tensor, positive_weight: torch.Tensor | None = None) -> torch.Tensor:
    """CenterNet modified focal loss, masking cells without observed Feature."""
    pred = logits.sigmoid().clamp(1e-4, 1.0 - 1e-4)
    pos = target.eq(1.0)
    neg = target.lt(1.0)
    neg_weight = (1.0 - target).pow(4)
    pos_loss = torch.log(pred) * (1.0 - pred).pow(2) * pos
    neg_loss = torch.log(1.0 - pred) * pred.pow(2) * neg_weight * neg
    if positive_weight is not None:
        pos_loss = pos_loss * positive_weight
        neg_loss = neg_loss * (1.0 + (positive_weight - 1.0) * target)
    mask = active.to(dtype=logits.dtype)
    num_pos = pos.to(dtype=logits.dtype).sum().detach().clamp_min(1.0)
    return -(pos_loss * mask + neg_loss * mask).sum() / num_pos


@dataclass
class CenterTargets:
    heatmap: torch.Tensor
    offset: torch.Tensor
    wh: torch.Tensor
    reg_mask: torch.Tensor
    active: torch.Tensor
    per_gt_index: list[tuple[int, int, int]]
    per_gt_valid: list[bool]
    collision_count: int


def build_center_targets(boxes_level0: torch.Tensor, valid_flat: torch.Tensor, stride: float, height: int, width: int,
                         hard_weights: torch.Tensor | None = None, min_overlap: float = 0.7) -> CenterTargets:
    device = boxes_level0.device
    heatmap = boxes_level0.new_zeros((1, height, width))
    offset = boxes_level0.new_zeros((2, height, width))
    wh = boxes_level0.new_zeros((2, height, width))
    reg_mask = boxes_level0.new_zeros((1, height, width))
    active = valid_flat.reshape(height, width).to(dtype=boxes_level0.dtype)
    positive_weight = boxes_level0.new_ones((1, height, width))
    indices: list[tuple[int, int, int]] = []
    valid_flags: list[bool] = []
    collisions = 0
    for gt_id, box in enumerate(boxes_level0):
        center = (box[:2] + box[2:]) / (2.0 * float(stride))
        cx, cy = float(center[0]), float(center[1])
        ix, iy = int(math.floor(cx)), int(math.floor(cy))
        if ix < 0 or iy < 0 or ix >= width or iy >= height:
            indices.append((gt_id, iy, ix)); valid_flags.append(False); continue
        flat = iy * width + ix
        if not bool(valid_flat[flat]):
            indices.append((gt_id, iy, ix)); valid_flags.append(False); continue
        if bool(reg_mask[0, iy, ix]):
            collisions += 1
            indices.append((gt_id, iy, ix)); valid_flags.append(False); continue
        bw = max(float((box[2] - box[0]) / float(stride)), 1e-3)
        bh = max(float((box[3] - box[1]) / float(stride)), 1e-3)
        radius = gaussian_radius(math.ceil(bh), math.ceil(bw), min_overlap)
        draw_umich_gaussian(heatmap[0], iy, ix, radius)
        offset[:, iy, ix] = torch.stack((center[0] - ix, center[1] - iy))
        wh[:, iy, ix] = torch.stack((box[2] - box[0], box[3] - box[1])) / float(stride)
        reg_mask[0, iy, ix] = 1.0
        if hard_weights is not None:
            positive_weight[0, iy, ix] = hard_weights[gt_id]
        indices.append((gt_id, iy, ix)); valid_flags.append(True)
    return CenterTargets(heatmap, offset, wh, reg_mask, active, indices, valid_flags, collisions)


class CenterRescueHead(nn.Module):
    """CenterNet-style heatmap, offset and width/height head for one FPN level."""
    def __init__(self, input_channels: int, hidden_channels: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels), nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels), nn.ReLU(inplace=True),
        )
        self.heatmap = nn.Conv2d(hidden_channels, 1, 1)
        self.offset = nn.Conv2d(hidden_channels, 2, 1)
        self.wh = nn.Conv2d(hidden_channels, 2, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.wh.bias)

    def forward(self, feature_map: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.shared(feature_map)
        return {'heatmap': self.heatmap(hidden), 'offset': self.offset(hidden), 'wh': self.wh(hidden)}


def center_losses(outputs: dict[str, torch.Tensor], targets: CenterTargets, hard_weights: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    pred_hm = outputs['heatmap'][0, 0]
    hm_weight = None
    if hard_weights is not None:
        hm_weight = pred_hm.new_ones(pred_hm.shape)
        for _, y, x in targets.per_gt_index:
            if 0 <= y < pred_hm.shape[0] and 0 <= x < pred_hm.shape[1]:
                hm_weight[y, x] = hard_weights[_]
    hm = center_focal_loss(pred_hm, targets.heatmap, targets.active, hm_weight)
    mask = targets.reg_mask.bool()[0]
    if mask.any():
        pred_offset = outputs['offset'][0].permute(1, 2, 0)[mask]
        pred_wh = outputs['wh'][0].permute(1, 2, 0)[mask]
        true_offset = targets.offset.permute(1, 2, 0)[mask]
        true_wh = targets.wh.permute(1, 2, 0)[mask]
        off_loss = F.l1_loss(pred_offset, true_offset, reduction='none').sum(dim=1).mean()
        wh_loss = F.l1_loss(pred_wh, true_wh, reduction='none').sum(dim=1).mean()
    else:
        off_loss = outputs['offset'].sum() * 0.0
        wh_loss = outputs['wh'].sum() * 0.0
    return {'heatmap': hm, 'offset': off_loss, 'wh': wh_loss, 'total': hm + off_loss + 0.1 * wh_loss}
