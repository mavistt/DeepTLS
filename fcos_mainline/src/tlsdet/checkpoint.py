from __future__ import annotations

from pathlib import Path

import torch

from .model import FeatureGridFCOS
from .model_vfnet import FeatureGridVFNetFCOS


def build_model(model_cfg: dict, input_dim: int):
    arch = str(model_cfg.get("architecture", model_cfg.get("name", "feature_grid_vfnet_fcos"))).lower()
    cls = FeatureGridVFNetFCOS if arch in {"feature_grid_vfnet_fcos", "vfnet_fcos", "vfnet+fcos"} else FeatureGridFCOS
    kwargs = dict(
        input_dim=input_dim,
        grid_dim=int(model_cfg["grid_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        fpn_strides=tuple(model_cfg["fpn_strides"]),
        head_convs=int(model_cfg["head_convs"]),
        num_classes=int(model_cfg.get("num_classes", 2)),
        score_threshold=float(model_cfg["score_threshold"]),
        nms_threshold=float(model_cfg["nms_threshold"]),
        detections_per_image=int(model_cfg["detections_per_image"]),
        topk_candidates=int(model_cfg["topk_candidates"]),
        center_sampling_radius=float(model_cfg.get("center_sampling_radius", 1.5)),
    )
    if cls is FeatureGridVFNetFCOS:
        kwargs["vfnet_loss_weight"] = float(model_cfg.get("vfnet_loss_weight", 0.5))
    return cls(**kwargs)


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, cfg: dict, input_dim: int, best_metric: float | None = None, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    payload = {
        "model": state,
        "optimizer": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "input_dim": input_dim,
        "model_cfg": cfg["model"],
        "best_metric": best_metric,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_model(payload["model_cfg"], int(payload["input_dim"])).to(device)
    model.load_state_dict(payload["model"])
    return model, payload
