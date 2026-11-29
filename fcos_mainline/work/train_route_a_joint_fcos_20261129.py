from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    fields=[]; seen=set()
    for r in rows:
        for k in r:
            if k not in seen: fields.append(k); seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def transform(sample, kind):
    pd = sample['patch_data']; coords = pd.coords.clone(); boxes = sample['boxes'].clone()
    width, height = map(float, pd.level_dim)
    patch = float(pd.patch_size_level0)
    if kind == 'h':
        coords[:, 0] = width - patch - coords[:, 0]
        x1, x2 = boxes[:, 0].clone(), boxes[:, 2].clone(); boxes[:, 0] = width - x2; boxes[:, 2] = width - x1
    elif kind == 'v':
        coords[:, 1] = height - patch - coords[:, 1]
        y1, y2 = boxes[:, 1].clone(), boxes[:, 3].clone(); boxes[:, 1] = height - y2; boxes[:, 3] = height - y1
    elif kind == 'r90':
        old_x, old_y = coords[:, 0].clone(), coords[:, 1].clone()
        coords[:, 0], coords[:, 1] = old_y, width - patch - old_x
        x1, y1, x2, y2 = boxes[:, 0].clone(), boxes[:, 1].clone(), boxes[:, 2].clone(), boxes[:, 3].clone()
        boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3] = y1, width-x2, y2, width-x1
        width, height = height, width
    out = dict(sample); out['patch_data'] = pd; out['coords_aug'] = coords; out['boxes'] = boxes; out['level_dim_aug'] = (width, height)
    return out


def slide_match(gt, boxes, scores, tolerance, budget):
    order = torch.argsort(scores, descending=True)[:budget]; pred = boxes[order]
    centers = (gt[:, :2] + gt[:, 2:]) / 2 if len(gt) else gt.new_zeros((0,2))
    used=set(); tp=0
    for b in pred:
        if not len(centers): continue
        d=torch.linalg.norm(centers-(b[:2]+b[2:])[None,:]/2, dim=1)
        vals=[(float(d[i]),i) for i in range(len(gt)) if i not in used]
        if vals:
            best,j=min(vals)
            if best <= tolerance: used.add(j); tp += 1
    return tp, int(len(pred)-tp), int(len(gt)-tp)


@torch.inference_mode()
def evaluate(model, ds, device):
    model.eval(); rows=[]
    for i in range(len(ds)):
        s=merged_sample(ds[i]); pd=s['patch_data']; spec=make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
        pred=model.predict(pd.features.to(device), pd.coords.to(device), spec, score_threshold=0.0)
        boxes, scores=pred['boxes'].detach().cpu(), pred['scores'].detach().cpu(); gt=s['boxes'].cpu();
        row={'slide_id':s['record'].slide_id, 'gt':len(gt), 'patch_size':float(pd.patch_size_level0)}
        for budget in (25,50,100):
            tp,fp,fn=slide_match(gt,boxes,scores,2*float(pd.patch_size_level0),budget)
            row.update({f'tp_{budget}':tp,f'fp_{budget}':fp,f'fn_{budget}':fn})
        rows.append(row)
    out=[]
    for budget in (25,50,100):
        gt=sum(r['gt'] for r in rows); tp=sum(r[f'tp_{budget}'] for r in rows); fp=sum(r[f'fp_{budget}'] for r in rows); fn=sum(r[f'fn_{budget}'] for r in rows)
        p=tp/max(tp+fp,1); rec=tp/max(gt,1); out.append({'budget':budget,'gt':gt,'tp':tp,'fp':fp,'fn':fn,'center_recall':rec,'precision':p,'f1':2*p*rec/max(p+rec,1e-12),'fp_per_wsi':fp/max(len(rows),1),'candidate_per_wsi':budget})
    return out, rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:6'); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--patience',type=int,default=3); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device(args.device if torch.cuda.is_available() else 'cpu')
    train_ds=build_dataset(V2/'manifests/train.csv',ROOT); val_ds=build_dataset(V2/'manifests/val.csv',ROOT)
    base=torch.load(E11,map_location='cpu',weights_only=False); model=SingleClassTLSFCOS(int(base.get('config',{}).get('input_dim',1536))).to(device); model.load_state_dict(base['model'],strict=True)
    groups=[]; low=[]; high=[]
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        (low if any(x in n.lower() for x in ('projection','project','adapter')) else high).append(p)
    opt=torch.optim.AdamW([{'params':high,'lr':3e-5},{'params':low,'lr':3e-6}],weight_decay=1e-4)
    OUT.mkdir(parents=True,exist_ok=False); (OUT/'checkpoints').mkdir(); (OUT/'logs').mkdir()
    hard_path=MAINLINE/'reports/experiments/FCOS_Hard_TLS_Localization_V1_20261129/hard_wsi_sampling.csv'; hard={}
    if hard_path.is_file():
        for r in csv.DictReader(hard_path.open()): hard[r['slide_id']]=float(r.get('sampling_weight',1.0))
    prov={'experiment':'Route_A_joint_fcos_20261129','init_checkpoint':str(E11),'init_sha256':sha256(E11),'train_wsi':len(train_ds),'val_wsi':len(val_ds),'epochs':args.epochs,'patience':args.patience,'lr_head_fpn':3e-5,'lr_projection':3e-6,'weight_decay':1e-4,'augmentation':['horizontal_flip','vertical_flip','rotation_90'],'loss':'historical official FCOS assignment/Focal/GIoU/Centerness via SingleClassTLSFCOS','hard_positive':'existing Train hard-WSI weights applied to total slide loss; model API has no per-GT loss output, so no synthetic WSI duplication was used','feature_extraction':'reused H-Optimus features; frozen outside model','selection':'Validation Center Recall at budget 100, tie-break precision; Test untouched','runtime':{'torch':torch.__version__,'device':str(device)}}
    (OUT/'provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')
    history=[]; best=(-1,-1); stale=0
    for epoch in range(args.epochs+1):
        if epoch>0:
            model.train(); order=list(range(len(train_ds))); random.Random(args.seed+epoch).shuffle(order); total=0.; t0=time.time()
            for idx in order:
                raw=merged_sample(train_ds[idx]); kind=random.choice(['none','h','v','r90']); s=raw if kind=='none' else transform(raw,kind); pd=s['patch_data']; coords=s.get('coords_aug',pd.coords); level=s.get('level_dim_aug',pd.level_dim); spec=make_grid_spec(coords,pd.patch_size_level0,level)
                opt.zero_grad(set_to_none=True); losses=model(pd.features.to(device),coords.to(device),spec,s['boxes'],s['labels']); weight=float(hard.get(raw['record'].slide_id,1.0)); loss=sum(losses.values())*weight
                if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss epoch={epoch} slide={raw["record"].slide_id}')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); total+=float(loss.detach())
            train={'epoch':epoch,'train_loss_weighted_mean':total/len(train_ds),'seconds':time.time()-t0}
        else: train={'epoch':0,'train_loss_weighted_mean':None,'seconds':0.0}
        metrics, slide_rows=evaluate(model,val_ds,device); row={**train,'val':metrics}; history.append(row); (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8'); write_csv(OUT/'val_budget_metrics.csv',[{'epoch':epoch,**m} for m in metrics])
        chosen=[m for m in metrics if m['budget']==100][0]; key=(float(chosen['center_recall']),float(chosen['precision']))
        torch.save({'model':model.state_dict(),'epoch':epoch,'config':prov,'val_metrics':metrics},OUT/'checkpoints/last.pt')
        if key>best: best=key; stale=0; torch.save({'model':model.state_dict(),'epoch':epoch,'config':prov,'val_metrics':metrics},OUT/'checkpoints/best.pt')
        else: stale+=1
        print(json.dumps({'epoch':epoch,'metrics':metrics,'best':best,'stale':stale},ensure_ascii=False),flush=True)
        if epoch>0 and stale>=args.patience: break
    prov['best_key']=best; prov['best_epoch']=max(range(len(history)),key=lambda i:(history[i]['val'][2]['center_recall'],history[i]['val'][2]['precision']))
    (OUT/'provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')


if __name__=='__main__': main()
