from __future__ import annotations
from pathlib import Path
import json
import torch
from tqdm import tqdm
from .dataset import FeatureSlideDataset
from .model import make_grid_spec
from .metrics import slide_metric, aggregate_slide_metrics


@torch.no_grad()
def collect_predictions(model, dataset: FeatureSlideDataset, device: torch.device, internal_threshold: float = 0.01):
    model.eval()
    outputs=[]
    for i in tqdm(range(len(dataset)), desc='infer'):
        sample=dataset[i]
        pd=sample['patch_data']
        spec=make_grid_spec(pd.coords,pd.patch_size_level0,pd.level_dim)
        features=pd.features.to(device,non_blocking=True)
        coords=pd.coords.to(device,non_blocking=True)
        pred=model.predict(features,coords,spec,score_threshold=internal_threshold)
        outputs.append({
            'slide_id':sample['record'].slide_id,
            'boxes':pred['boxes'].cpu(), 'scores':pred['scores'].cpu(), 'labels':pred['labels'].cpu(),
            'gt_boxes':sample['boxes'].cpu(), 'gt_labels':sample['labels'].cpu(),
            'patch_size_level0':float(pd.patch_size_level0),
        })
        del features,coords,pred
        if device.type=='cuda': torch.cuda.empty_cache()
    return outputs


def score_collected(outputs, threshold: float, tolerance_cells: float):
    ms=[]
    for o in outputs:
        keep=o['scores']>=threshold
        tol=tolerance_cells*o['patch_size_level0']
        ms.append(slide_metric(o['slide_id'],o['gt_boxes'],o['gt_labels'],o['boxes'][keep],o['labels'][keep],o['scores'][keep],tol))
    return aggregate_slide_metrics(ms),ms


def save_prediction_json(outputs, path: str | Path, threshold: float):
    payload=[]
    for o in outputs:
        keep=o['scores']>=threshold
        boxes=o['boxes'][keep];labels=o['labels'][keep];scores=o['scores'][keep]
        payload.append({
            'slide_id':o['slide_id'],
            'primary_count':int((labels==0).sum()), 'secondary_count':int((labels==1).sum()),
            'detections':[{'box':[float(v) for v in b.tolist()],'label':int(l),'score':float(s)} for b,l,s in zip(boxes,labels,scores)]
        })
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
