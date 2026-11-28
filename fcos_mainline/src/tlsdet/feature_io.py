from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import h5py
import numpy as np
import torch


@dataclass(frozen=True)
class PatchData:
    features: torch.Tensor  # [N,D]
    coords: torch.Tensor    # [N,2], level-0 upper-left x,y
    patch_size_level0: float
    level_dim: tuple[int, int] | None

    @property
    def centers(self) -> torch.Tensor:
        return self.coords.to(torch.float32) + self.patch_size_level0 / 2.0


def _extract_features(payload: Any, path: Path) -> torch.Tensor:
    if isinstance(payload, torch.Tensor):
        features = payload
    elif isinstance(payload, dict):
        features = next(
            (payload.get(k) for k in ('features', 'feature', 'embeddings') if isinstance(payload.get(k), torch.Tensor)),
            None,
        )
        if features is None:
            raise ValueError(f'No Tensor feature field in {path}')
    else:
        raise TypeError(f'Unsupported feature payload {type(payload)!r}: {path}')
    if features.ndim == 3 and features.shape[0] == 1:
        features = features.squeeze(0)
    if features.ndim != 2:
        raise ValueError(f'Features must be [N,D], got {tuple(features.shape)}: {path}')
    if not torch.isfinite(features).all():
        raise ValueError(f'Features contain NaN/Inf: {path}')
    return features.to(torch.float32)


def load_patch_data(feature_path: str | Path, coords_path: str | Path) -> PatchData:
    feature_path, coords_path = Path(feature_path), Path(coords_path)
    payload = torch.load(feature_path, map_location='cpu', weights_only=True)
    features = _extract_features(payload, feature_path)
    with h5py.File(coords_path, 'r') as handle:
        if 'coords' not in handle:
            raise KeyError(f'H5 has no coords dataset: {coords_path}')
        ds = handle['coords']
        coords = torch.from_numpy(np.asarray(ds, dtype=np.int64))
        patch_size = float(ds.attrs.get('patch_size', 256))
        downsample = float(np.asarray(ds.attrs.get('downsample', (1.0, 1.0))).reshape(-1)[0])
        level_dim_raw = ds.attrs.get('level_dim')
        level_dim = None
        if level_dim_raw is not None:
            vals = np.asarray(level_dim_raw).reshape(-1)
            if len(vals) >= 2:
                level_dim = (int(vals[0]), int(vals[1]))
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f'coords must be [N,2], got {tuple(coords.shape)}: {coords_path}')
    if len(coords) != len(features):
        raise ValueError(f'Feature/coords row mismatch: {len(features)} vs {len(coords)}')
    if len(coords) == 0:
        raise ValueError(f'Empty slide features: {feature_path}')
    return PatchData(features, coords, patch_size * downsample, level_dim)
