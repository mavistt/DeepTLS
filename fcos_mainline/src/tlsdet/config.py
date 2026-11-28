from __future__ import annotations
from pathlib import Path
import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    root = path.resolve().parents[1]
    cfg['_project_root'] = str(root)
    return cfg


def resolve_project_path(cfg: dict, value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return Path(cfg['_project_root']) / p
