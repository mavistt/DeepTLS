"""Small, geometry-safe augmentations for the DeepTLS detector."""

from __future__ import annotations

import torch


def _recompute_boxes_from_masks(masks: torch.Tensor) -> torch.Tensor:
    boxes = []
    for mask in masks:
        ys, xs = torch.where(mask > 0)
        if len(xs) == 0:
            boxes.append(torch.zeros(4, dtype=torch.float32, device=masks.device))
        else:
            boxes.append(torch.stack((xs.min().float(), ys.min().float(), xs.max().float() + 1.0, ys.max().float() + 1.0)))
    return torch.stack(boxes) if boxes else torch.zeros((0, 4), dtype=torch.float32, device=masks.device)


def apply_light_augmentation(image: torch.Tensor, target: dict, generator: torch.Generator) -> tuple[torch.Tensor, dict]:
    """Apply synchronized flips and mild color jitter to one tile.

    The target mask is transformed first and boxes are recomputed from the
    transformed mask, avoiding hand-coded corner cases at image boundaries.
    The operation is intentionally limited to transformations that preserve
    TLS morphology and does not create synthetic negatives.
    """

    image = image.clone()
    target = {key: value.clone() if hasattr(value, "clone") else value for key, value in target.items()}
    masks = target["masks"]
    height, width = image.shape[-2:]
    if torch.rand((), generator=generator).item() < 0.5:
        image = torch.flip(image, dims=(-1,))
        masks = torch.flip(masks, dims=(-1,))
    if torch.rand((), generator=generator).item() < 0.5:
        image = torch.flip(image, dims=(-2,))
        masks = torch.flip(masks, dims=(-2,))

    brightness = 0.9 + 0.2 * torch.rand((), generator=generator).item()
    contrast = 0.9 + 0.2 * torch.rand((), generator=generator).item()
    image = ((image - 0.5) * contrast + 0.5) * brightness
    image = image.clamp(0.0, 1.0)
    target["masks"] = masks
    target["boxes"] = _recompute_boxes_from_masks(masks)
    target["area"] = (target["boxes"][:, 2] - target["boxes"][:, 0]) * (target["boxes"][:, 3] - target["boxes"][:, 1])
    assert image.shape[-2:] == (height, width)
    return image, target


class LightAugmentedDataset:
    """Lazy wrapper that augments training samples while preserving metadata."""

    def __init__(self, base, seed: int = 20261127):
        self.base = base
        self.seed = int(seed)
        self.rows = base.rows

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, target, meta = self.base[index]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + int(index))
        image, target = apply_light_augmentation(image, target, generator)
        return image, target, meta
