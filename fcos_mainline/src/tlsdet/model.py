from __future__ import annotations
import math
from collections import OrderedDict
from dataclasses import dataclass
import torch
from torch import nn
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import FeaturePyramidNetwork


@dataclass(frozen=True)
class GridSpec:
    stride: float
    width: int
    height: int


def make_grid_spec(coords: torch.Tensor, stride: float, level_dim: tuple[int, int] | None) -> GridSpec:
    if stride <= 0 or coords.numel() == 0:
        raise ValueError('stride must be > 0 and coords must be non-empty')
    if level_dim is None:
        width_px = float(coords[:, 0].max()) + stride
        height_px = float(coords[:, 1].max()) + stride
    else:
        width_px, height_px = level_dim
    return GridSpec(stride, math.ceil(width_px / stride), math.ceil(height_px / stride))


def coords_to_grid_indices(coords: torch.Tensor, spec: GridSpec) -> torch.Tensor:
    columns = torch.floor(coords[:, 0].float() / spec.stride).long()
    rows = torch.floor(coords[:, 1].float() / spec.stride).long()
    return torch.stack((rows.clamp(0, spec.height - 1), columns.clamp(0, spec.width - 1)), dim=1)


def _scatter_features(projected: torch.Tensor, indices: torch.Tensor, spec: GridSpec) -> tuple[torch.Tensor, torch.Tensor]:
    flat = indices[:, 0] * spec.width + indices[:, 1]
    grid = projected.new_zeros((spec.height * spec.width, projected.shape[1]))
    counts = projected.new_zeros((spec.height * spec.width, 1))
    grid.index_add_(0, flat, projected)
    counts.index_add_(0, flat, torch.ones_like(flat, dtype=projected.dtype).unsqueeze(1))
    grid = (grid / counts.clamp_min(1.0)).view(spec.height, spec.width, projected.shape[1]).permute(2, 0, 1).contiguous()
    mask = (counts > 0).to(projected.dtype).view(spec.height, spec.width).unsqueeze(0)
    return grid, mask


class FeatureGridProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim), nn.GELU())

    def forward(self, features: torch.Tensor, indices: torch.Tensor, spec: GridSpec) -> torch.Tensor:
        grid, mask = _scatter_features(self.projection(features), indices, spec)
        return torch.cat((grid, mask), dim=0).unsqueeze(0)


class _NoResizeTransform(GeneralizedRCNNTransform):
    def resize(self, image, target=None):
        return image, target


def _norm(channels: int) -> nn.GroupNorm:
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def prepare_training_boxes(boxes: torch.Tensor, spec: GridSpec, min_target_cells: float) -> torch.Tensor:
    """Prepare point-like TLS annotations for dense FCOS target assignment.

    Some training XMLs contain very small point boxes. If the raw box does not
    contain a feature-grid point, torchvision FCOS receives no positive target.
    We keep the original box sizes when they are large, but for small boxes use
    a minimum target centered on the nearest grid point. This changes only the
    training target geometry; evaluation still uses the original annotations.
    """
    out = boxes.to(dtype=torch.float32).clone()
    if not out.numel():
        return out
    out[:, 0::2].clamp_(0, spec.width * spec.stride)
    out[:, 1::2].clamp_(0, spec.height * spec.stride)
    if min_target_cells <= 0:
        return out / float(spec.stride)
    centers = (out[:, :2] + out[:, 2:]) / (2.0 * float(spec.stride))
    # FCOS points are cell centers: (integer + 0.5).
    grid_centers = torch.floor(centers) + 0.5
    wh = (out[:, 2:] - out[:, :2]) / float(spec.stride)
    min_wh = torch.as_tensor(float(min_target_cells), dtype=out.dtype, device=out.device)
    wh = torch.maximum(wh, min_wh)
    center_grid = grid_centers
    grid_boxes = torch.cat((center_grid - wh / 2.0, center_grid + wh / 2.0), dim=1)
    grid_boxes[:, 0::2].clamp_(0, spec.width)
    grid_boxes[:, 1::2].clamp_(0, spec.height)
    return grid_boxes


class FeatureGridFPN(nn.Module):
    """FPN that keeps a stride-1 level, important for small TLS markers."""
    def __init__(self, input_channels: int, hidden_dim: int, strides: tuple[int, ...]):
        super().__init__()
        self.out_channels = hidden_dim
        if not strides or strides[0] != 1:
            raise ValueError('fpn_strides must start with 1')
        stages = []
        # First level preserves feature-grid resolution.
        stages.append(nn.Sequential(
            nn.Conv2d(input_channels, hidden_dim, 3, padding=1, bias=False), _norm(hidden_dim), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False), _norm(hidden_dim), nn.GELU(),
        ))
        for _ in strides[1:]:
            stages.append(nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1, bias=False), _norm(hidden_dim), nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False), _norm(hidden_dim), nn.GELU(),
            ))
        self.stages = nn.ModuleList(stages)
        self.fpn = FeaturePyramidNetwork([hidden_dim] * len(stages), hidden_dim)

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        bottom_up: OrderedDict[str, torch.Tensor] = OrderedDict()
        encoded = x
        for i, stage in enumerate(self.stages):
            encoded = stage(encoded)
            bottom_up[str(i)] = encoded
        return self.fpn(bottom_up)


class FeatureGridFCOS(nn.Module):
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
        center_sampling_radius: float = 1.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.projector = FeatureGridProjector(input_dim, grid_dim)
        backbone = FeatureGridFPN(grid_dim + 1, hidden_dim, fpn_strides)
        anchors = AnchorGenerator(
            # torchvision rounds base anchors; size=1 degenerates to zero width.
            sizes=tuple((max(2, int(2 * s)),) for s in fpn_strides),
            aspect_ratios=((1.0,),) * len(fpn_strides),
        )
        head = FCOSHead(hidden_dim, num_anchors=1, num_classes=num_classes, num_convs=head_convs)
        self.detector = FCOS(
            backbone,
            num_classes=num_classes,
            anchor_generator=anchors,
            head=head,
            image_mean=[0.0] * (grid_dim + 1),
            image_std=[1.0] * (grid_dim + 1),
            score_thresh=score_threshold,
            nms_thresh=nms_threshold,
            detections_per_img=detections_per_image,
            topk_candidates=topk_candidates,
            center_sampling_radius=float(center_sampling_radius),
        )
        self.detector.transform = _NoResizeTransform(
            min_size=1,
            max_size=100000,
            image_mean=[0.0] * (grid_dim + 1),
            image_std=[1.0] * (grid_dim + 1),
            size_divisible=max(fpn_strides),
        )

    def _grid_image(self, features: torch.Tensor, coords: torch.Tensor, spec: GridSpec) -> torch.Tensor:
        indices = coords_to_grid_indices(coords, spec).to(features.device)
        return self.projector(features, indices, spec).squeeze(0)

    def forward_train(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        spec: GridSpec,
        boxes_level0: torch.Tensor,
        labels: torch.Tensor,
        min_target_cells: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        image = self._grid_image(features, coords, spec)
        boxes = prepare_training_boxes(
            boxes_level0.to(image.device, dtype=torch.float32),
            spec,
            min_target_cells,
        )
        target = {'boxes': boxes, 'labels': labels.to(image.device, dtype=torch.long)}
        return self.detector([image], [target])

    def forward(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        spec: GridSpec,
        boxes_level0: torch.Tensor,
        labels: torch.Tensor,
        min_target_cells: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        # Keep the same callable interface as the VFNet wrapper so the shared
        # trainer can switch between the standard FCOS and VFNet-style models.
        return self.forward_train(features, coords, spec, boxes_level0, labels, min_target_cells)

    @torch.no_grad()
    def predict(self, features: torch.Tensor, coords: torch.Tensor, spec: GridSpec, score_threshold: float = 0.0) -> dict[str, torch.Tensor]:
        image = self._grid_image(features, coords, spec)
        out = self.detector([image])[0]
        boxes = out['boxes'].float() * float(spec.stride)
        scores = out['scores'].float()
        labels = out['labels'].long()
        keep = scores >= float(score_threshold)
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if boxes.numel():
            boxes[:, 0::2].clamp_(0, spec.width * spec.stride)
            boxes[:, 1::2].clamp_(0, spec.height * spec.stride)
        return {'boxes': boxes, 'scores': scores, 'labels': labels}


@dataclass(frozen=True)
class CandidateMILOutput:
    """输出每个候选区域的 Primary/Secondary logits。"""

    class_logits: torch.Tensor


class _GatedAttentionPool(nn.Module):
    """Ilse-style gated attention pooling used on one candidate's patch bag."""

    def __init__(self, hidden_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.value = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.score(self.value(hidden) * self.gate(hidden)).squeeze(-1)


class TLSCandidateMIL(nn.Module):
    """候选框级 MIL 分类器。

    The detector proposes spatial candidates first. For each candidate, all patch
    features whose centers lie inside the box form one ragged bag. This module
    pools each bag with gated attention and predicts Primary/Secondary, with an
    optional Background class for rejecting false-positive detector proposals.
    deliberately separate from the detector so detector and MIL errors can be
    inspected independently.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if num_classes not in (2, 3):
            raise ValueError('TLSCandidateMIL expects 2 foreground classes or 3 classes with Background')
        self.num_classes = num_classes
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention = _GatedAttentionPool(hidden_dim, attention_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def _pool(hidden: torch.Tensor, logits: torch.Tensor, bag_ids: torch.Tensor, num_bags: int) -> torch.Tensor:
        if hidden.ndim != 2 or logits.ndim != 1 or bag_ids.ndim != 1:
            raise ValueError('MIL inputs must be [N,D], [N], [N]')
        if len(hidden) == 0 or len(hidden) != len(logits) or len(hidden) != len(bag_ids):
            raise ValueError('MIL inputs must be non-empty and row-aligned')
        bag_max = torch.full((num_bags,), -torch.inf, dtype=logits.dtype, device=logits.device)
        bag_max.scatter_reduce_(0, bag_ids, logits, reduce='amax', include_self=True)
        weights = torch.exp(logits - bag_max[bag_ids])
        denom = torch.zeros(num_bags, dtype=weights.dtype, device=weights.device)
        denom.index_add_(0, bag_ids, weights)
        weights = weights / denom[bag_ids].clamp_min(torch.finfo(weights.dtype).tiny)
        pooled = torch.zeros((num_bags, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
        pooled.index_add_(0, bag_ids, weights.to(hidden.dtype).unsqueeze(-1) * hidden)
        return pooled

    def forward_ragged(self, features: torch.Tensor, bag_ids: torch.Tensor, num_bags: int) -> CandidateMILOutput:
        if num_bags < 1:
            raise ValueError('num_bags must be positive')
        hidden = self.encoder(features)
        pooled = self._pool(hidden, self.attention(hidden), bag_ids.long(), num_bags)
        return CandidateMILOutput(self.classifier(pooled))

    def forward(self, bags: list[torch.Tensor]) -> CandidateMILOutput:
        nonempty = [bag for bag in bags if len(bag)]
        if len(nonempty) != len(bags) or not bags:
            raise ValueError('all MIL candidate bags must be non-empty')
        features = torch.cat(bags, dim=0)
        sizes = torch.tensor([len(bag) for bag in bags], device=features.device, dtype=torch.long)
        bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=features.device), sizes)
        return self.forward_ragged(features, bag_ids, len(bags))
