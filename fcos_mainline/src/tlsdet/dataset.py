from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import torch
from torch.utils.data import Dataset
from .annotations import load_slide_annotations
from .feature_io import load_patch_data


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    case_id: str
    category: str
    n_primary: int
    n_secondary: int
    annotation_dir: Path
    density_bin: str = "unknown"
    annotation_regime: str = "unknown"


def read_manifest(csv_path: str | Path, project_root: str | Path) -> list[SlideRecord]:
    project_root = Path(project_root)
    rows: list[SlideRecord] = []
    with Path(csv_path).open('r', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            ann = Path(row['annotation_dir'])
            if not ann.is_absolute():
                ann = project_root / ann
            rows.append(SlideRecord(
                slide_id=row['slide_id'], case_id=row.get('case_id', row['slide_id']),
                category=row.get('category', ''), n_primary=int(row.get('n_primary', 0)),
                n_secondary=int(row.get('n_secondary', 0)), annotation_dir=ann,
                density_bin=row.get('density_bin', 'unknown'),
                annotation_regime=row.get('annotation_regime', 'unknown'),
            ))
    return rows


class FeatureSlideDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, project_root: str | Path, prepath_output_dir: str | Path,
                 features_subdir: str, coords_subdir: str, target_mode: str = 'boxes',
                 center_box_cells: float = 1.0):
        self.project_root = Path(project_root)
        self.records = read_manifest(manifest_csv, project_root)
        out = Path(prepath_output_dir)
        self.feature_root = out / features_subdir
        self.coords_root = out / coords_subdir
        if target_mode not in {'boxes', 'center'}:
            raise ValueError(f'unsupported target_mode={target_mode!r}')
        self.target_mode = target_mode
        self.center_box_cells = float(center_box_cells)

    def __len__(self):
        return len(self.records)

    def paths_for(self, rec: SlideRecord) -> tuple[Path, Path]:
        return self.feature_root / f'{rec.slide_id}.pt', self.coords_root / f'{rec.slide_id}.h5'

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        feature_path, coords_path = self.paths_for(rec)
        patch_data = load_patch_data(feature_path, coords_path)
        ann = load_slide_annotations(rec.annotation_dir)
        boxes = ann.boxes
        labels = ann.labels
        if self.target_mode == 'center' and len(boxes):
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
            half = 0.5 * self.center_box_cells * float(patch_data.patch_size_level0)
            boxes = torch.cat((centers - half, centers + half), dim=1)
        return {
            'record': rec,
            'patch_data': patch_data,
            'boxes': boxes,
            'labels': labels,
            'target_mode': self.target_mode,
        }


def missing_feature_files(dataset: FeatureSlideDataset) -> list[tuple[str, Path, Path]]:
    missing = []
    for rec in dataset.records:
        fp, cp = dataset.paths_for(rec)
        if not fp.exists() or not cp.exists():
            missing.append((rec.slide_id, fp, cp))
    return missing
