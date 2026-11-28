from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import torch

CLASS_NAMES = ['Primary TLS', 'Secondary TLS']
CLASS_TO_ID = {'Primary TLS': 0, 'Secondary TLS': 1}
ID_TO_CLASS = {0: 'Primary TLS', 1: 'Secondary TLS'}


@dataclass(frozen=True)
class SlideAnnotations:
    boxes: torch.Tensor   # [M,4] level-0 xyxy
    labels: torch.Tensor  # [M], 0=Primary, 1=Secondary


def _parse_single_xml(path: Path, class_id: int) -> tuple[list[list[float]], list[int]]:
    if not path.exists():
        return [], []
    tree = ET.parse(path)
    boxes: list[list[float]] = []
    labels: list[int] = []
    # IMPORTANT: in this dataset one <object> can contain many <bndbox> elements.
    # Each <bndbox> is one TLS instance; do NOT collapse all bndboxes into one large box.
    for bnd in tree.findall('.//bndbox'):
        points: list[tuple[float, float]] = []
        for point in bnd.findall('./point'):
            try:
                x = float(point.findtext('x'))
                y = float(point.findtext('y'))
            except (TypeError, ValueError):
                continue
            points.append((x, y))
        if len(points) < 2:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        box = [min(xs), min(ys), max(xs), max(ys)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        boxes.append(box)
        labels.append(class_id)
    return boxes, labels


def load_slide_annotations(annotation_dir: str | Path) -> SlideAnnotations:
    annotation_dir = Path(annotation_dir)
    boxes: list[list[float]] = []
    labels: list[int] = []
    for class_name, class_id in CLASS_TO_ID.items():
        b, l = _parse_single_xml(annotation_dir / f'{class_name}.xml', class_id)
        boxes.extend(b)
        labels.extend(l)
    box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    return SlideAnnotations(box_tensor, label_tensor)


def infer_case_id(slide_id: str) -> str:
    match = re.search(r'(PA\d+|null-\d+|^\d+)', slide_id, flags=re.I)
    return match.group(1) if match else slide_id


def expand_boxes_min_size(boxes: torch.Tensor, min_size: float) -> torch.Tensor:
    if boxes.numel() == 0 or min_size <= 0:
        return boxes.clone()
    b = boxes.clone().to(torch.float32)
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    w = (b[:, 2] - b[:, 0]).clamp_min(min_size)
    h = (b[:, 3] - b[:, 1]).clamp_min(min_size)
    b[:, 0] = cx - w / 2
    b[:, 2] = cx + w / 2
    b[:, 1] = cy - h / 2
    b[:, 3] = cy + h / 2
    return b
