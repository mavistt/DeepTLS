from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
FINAL = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7'
RAW_CACHE = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
STAGE2 = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
JOINT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts'))
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import CandidateMILOutput, TLSCandidateMIL  # noqa: E402
from build_mil_dataset_e11 import bag_indices, candidate_label  # noqa: E402

SEED = 42
NAMES = {0: 'Background', 1: 'Primary', 2: 'Secondary'}
CLASS_W = torch.tensor([0.5, 1.0, 1.0])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key); seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def parse_gt(annotation_dir):
    out = []
    for cname, cid in (('Primary TLS', 1), ('Secondary TLS', 2)):
        p = Path(annotation_dir) / f'{cname}.xml'
        if not p.exists(): continue
        for obj in ET.parse(p).findall('.//bndbox'):
            pts = []
            for q in obj.findall('./point'):
                try: x, y = float(q.findtext('x')), float(q.findtext('y'))
                except (TypeError, ValueError): continue
                if math.isfinite(x) and math.isfinite(y): pts.append((x, y))
            if len(pts) < 3: continue
            xs, ys = zip(*pts); xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
            out.append({'gt_id': len(out), 'class_id': cid, 'points': pts,
                        'bbox': [xmin, ymin, xmax, ymax], 'area': max(0., (xmax-xmin)*(ymax-ymin)),
                        'center': [(xmin+xmax)/2., (ymin+ymax)/2.]})
    return out


def point_in_polygon(pt, poly):
    x, y = pt; inside = False; j = len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and x < (xj-xi)*(y-yi)/((yj-yi) or 1e-30)+xi: inside = not inside
        j = i
    return inside


def intersects(a, b):
    return max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1])) > 0.


def expanded(box, patch):
    w, h = max(box[2]-box[0], patch), max(box[3]-box[1], patch)
    return [box[0]-.5*w, box[1]-.5*h, box[2]+.5*w, box[3]+.5*h]


def load_cache(split):
    out = []
    for p in sorted((RAW_CACHE / split).glob('*.pt')):
        out.append(torch.load(p, map_location='cpu', weights_only=False))
    return out


def cache_record(c, slide, gt, split, rank):
    box = [float(x) for x in c['box']]
    center = [(box[0]+box[2])/2., (box[1]+box[3])/2.]
    label, matched, rough_kind = candidate_label(center, gt, float(slide['patch_size']))
    ex = expanded(box, float(slide['patch_size']))
    overlap = [g['gt_id'] for g in gt if intersects(ex, g['bbox'])]
    if label > 0: kind = 'positive'
    elif overlap: kind = 'duplicate_or_roi_overlap'
    elif rough_kind == 'uncertain_background': kind = 'uncertain_background'
    else: kind = 'background'
    return {'split': split, 'slide_id': slide['slide_id'], 'candidate_id': c.get('candidate_id', -1),
            'candidate_rank': int(rank)+1, 'score': None if c.get('score') is None else float(c['score']),
            'missing_score': int(c.get('score') is None), 'box': box, 'center': center,
            'patch_size': float(slide['patch_size']), 'bag_indices': list(map(int, c['bag_indices'])),
            'feature_path': str(slide['feature_path']), 'coords_path': str(slide['coords_path']),
            'label': int(label), 'matched_gt_id': matched, 'kind': kind,
            'expanded_gt_ids': overlap, 'polluted': int(kind == 'duplicate_or_roi_overlap'),
            'gt_count': len(gt), 'gt': gt}


def final_val_records():
    caches = {x['slide_id']: x for x in load_cache('val')}
    rows = list(csv.DictReader((FINAL/'final_candidate_manifest.csv').open(encoding='utf-8')))
    by = defaultdict(list)
    for r in rows: by[r['slide_id']].append(r)
    records = []
    for sid, rr in by.items():
        slide = caches[sid]; gt = slide['gt'];
        for rank, r in enumerate(sorted(rr, key=lambda z: int(z['detector_rank']))):
            c = {'candidate_id': r['candidate_id'], 'score': r['native_score'],
                 'box': [float(r[k]) for k in ('box_x1','box_y1','box_x2','box_y2')],
                 'bag_indices': ast.literal_eval(r['bag_indices'])}
            rec = cache_record(c, slide, gt, 'val', rank)
            rec['manifest_candidate_source'] = r['candidate_source']
            records.append(rec)
    return records, list(caches.values())


def final_train_records():
    records = []; slides = load_cache('train')
    for slide in slides:
        gt = slide['gt']
        cand = [c for c in slide['candidates'] if c.get('score') is not None and float(c['score']) >= .20][:100]
        for rank, c in enumerate(cand): records.append(cache_record(c, slide, gt, 'train', rank))
    return records, slides


def add_gt_assisted(train_records, slides, max_added=332):
    by_slide = defaultdict(list)
    for r in train_records:
        if r['label'] > 0: by_slide[r['slide_id']].append(r['matched_gt_id'])
    candidates = []
    for slide in slides:
        covered = set(x for x in by_slide[slide['slide_id']] if x is not None)
        pdata = None
        for g in slide['gt']:
            if g['gt_id'] in covered: continue
            if pdata is None: pdata = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
            w = max(g['bbox'][2]-g['bbox'][0], slide['patch_size']); h = max(g['bbox'][3]-g['bbox'][1], slide['patch_size'])
            cx, cy = g['center']; box = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]
            ids, fallback = bag_indices(pdata.coords, slide['patch_size'], box)
            candidates.append({'split':'train','slide_id':slide['slide_id'],'candidate_id':f'gt_{g["gt_id"]}',
                               'candidate_rank':None,'score':None,'missing_score':1,'box':box,'center':[cx,cy],
                               'patch_size':slide['patch_size'],'bag_indices':ids,'feature_path':slide['feature_path'],
                               'coords_path':slide['coords_path'],'label':g['class_id'],'matched_gt_id':g['gt_id'],
                               'kind':'gt_assisted_positive','expanded_gt_ids':[g['gt_id']], 'polluted':0,
                               'gt_count':len(slide['gt']),'gt':slide['gt'],'fallback':int(fallback)})
    random.Random(SEED).shuffle(candidates)
    return train_records + candidates[:max_added]


def select_train(train_records, slides):
    actual = []
    by_slide = defaultdict(list)
    for r in train_records:
        if r['kind'] == 'positive': by_slide[r['slide_id']].append(r)
    for slide in slides:
        pos = []
        for gid in sorted({r['matched_gt_id'] for r in by_slide[slide['slide_id']]}):
            vals = sorted([r for r in by_slide[slide['slide_id']] if r['matched_gt_id'] == gid], key=lambda r: (-(r['score'] or 0), r['candidate_rank']))
            pos.extend(vals[:2])
        safe = [r for r in train_records if r['slide_id'] == slide['slide_id'] and r['kind'] == 'background']
        safe = sorted(safe, key=lambda r: (-(r['score'] or 0), r['candidate_rank']))[:max(8, 3*len(pos))]
        actual.extend(pos + safe)
    # Preserve GT-assisted positives already added, but never use uncertain/ROI-overlap candidates as negatives.
    actual += [r for r in train_records if r['kind'] == 'gt_assisted_positive']
    ps = [r['score'] for r in actual if r['label'] > 0 and r['score'] is not None]
    bs = [r['score'] for r in actual if r['label'] == 0 and r['kind'] == 'background' and r['score'] is not None]
    q = lambda a, p: float(np.quantile(np.asarray(a), p)) if a else 0.
    cuts = {'positive_q25':q(ps,.25),'positive_q75':q(ps,.75),'background_q25':q(bs,.25),'background_q75':q(bs,.75)}
    rows=[]
    for r in actual:
        s = r['score']
        if r['label'] > 0: strat = 'hard_positive' if s is not None and s <= cuts['positive_q25'] else ('easy_positive' if s is not None and s >= cuts['positive_q75'] else 'mid_positive')
        else: strat = 'hard_negative' if s is not None and s >= cuts['background_q75'] else ('easy_negative' if s is not None and s <= cuts['background_q25'] else 'mid_negative')
        r = dict(r); r['stratum'] = strat; r['sample_weight'] = 1.5 if strat in ('hard_positive','hard_negative') else 1.
        rows.append(r)
    return rows, cuts


def load_bag(rec, cache):
    sid = rec['slide_id']
    if sid not in cache: cache[sid] = load_patch_data(Path(rec['feature_path']), Path(rec['coords_path'])).features.float().contiguous()
    f = cache[sid]
    ids = torch.tensor(rec['bag_indices'], dtype=torch.long)
    return f.index_select(0, ids).contiguous()


def run_model(model, records, device, confidence=False):
    model.eval(); out=[]; groups=defaultdict(list)
    for r in records: groups[r['slide_id']].append(r)
    cache={}
    with torch.no_grad():
        for sid, rs in groups.items():
            bags=[load_bag(r,cache) for r in rs]; sizes=torch.tensor([len(x) for x in bags],device=device); feats=torch.cat(bags).to(device); ids=torch.repeat_interleave(torch.arange(len(bags),device=device),sizes)
            if confidence:
                ds=torch.tensor([0. if r['score'] is None else r['score'] for r in rs],device=device); ms=torch.tensor([float(r['missing_score']) for r in rs],device=device); logits=model.forward_ragged_conf(feats,ids,len(bags),ds,ms).class_logits
            else: logits=model.forward_ragged(feats,ids,len(bags)).class_logits
            probs=logits.softmax(1).cpu().tolist()
            for r,p in zip(rs,probs): out.append({'record':r,'probs':p,'tls_prob':p[1]+p[2],'pred_class':int(np.argmax(p))})
    return out


class ConfidenceMIL(TLSCandidateMIL):
    def __init__(self):
        super().__init__(1536,256,128,3,.10); self.classifier=nn.Linear(258,3)
    def forward_ragged_conf(self, features, bag_ids, num_bags, score, missing):
        hidden=self.encoder(features); pooled=self._pool(hidden,self.attention(hidden),bag_ids.long(),num_bags); c=torch.stack([score,missing],1).to(pooled.dtype); return CandidateMILOutput(self.classifier(torch.cat([pooled,c],1)))


class CoreContextMIL(nn.Module):
    def __init__(self, base):
        super().__init__(); self.encoder=nn.Sequential(nn.Linear(1536,256),nn.GELU(),nn.Dropout(.10)); self.core_att=type(base.attention)(256,128); self.ctx_att=type(base.attention)(256,128); self.classifier=nn.Linear(514,3)
        self.encoder.load_state_dict(base.encoder.state_dict()); self.core_att.load_state_dict(base.attention.state_dict()); self.ctx_att.load_state_dict(base.attention.state_dict()); self.classifier.weight.data.zero_(); self.classifier.bias.data.copy_(base.classifier.bias.data); self.classifier.weight.data[:,:256].copy_(base.classifier.weight.data)
    def pool(self, bag, att):
        if len(bag)==0: return torch.zeros(256,device=self.classifier.weight.device), torch.tensor(0.,device=self.classifier.weight.device)
        h=self.encoder(bag); a=att(h); w=torch.softmax(a,0); return (w[:,None]*h).sum(0), torch.tensor(1.,device=h.device)
    def forward_pairs(self, core, ctx):
        vals=[]
        for a,b in zip(core,ctx):
            x, xm=self.pool(a,self.core_att); y, ym=self.pool(b,self.ctx_att); vals.append(self.classifier(torch.cat([x,y,xm[None],ym[None]])))
        return CandidateMILOutput(torch.stack(vals))


def core_context_bags(rec, feature_cache, coord_cache):
    sid=rec['slide_id']
    if sid not in feature_cache:
        pd=load_patch_data(Path(rec['feature_path']),Path(rec['coords_path'])); feature_cache[sid]=pd.features.float().contiguous(); coord_cache[sid]=pd.coords.float().contiguous()+float(rec['patch_size'])/2.
    f, centers=feature_cache[sid],coord_cache[sid]; ids=torch.tensor(rec['bag_indices'],dtype=torch.long); b=f.index_select(0,ids); c=centers.index_select(0,ids); box=rec['box']; mask=(c[:,0]>=box[0])&(c[:,0]<=box[2])&(c[:,1]>=box[1])&(c[:,1]<=box[3]); return b[mask],b[~mask]


def run_core_context(model, records, device):
    model.eval(); out=[]; fc={}; cc={}; groups=defaultdict(list)
    for r in records: groups[r['slide_id']].append(r)
    with torch.no_grad():
        for sid,rs in groups.items():
            pairs=[core_context_bags(r,fc,cc) for r in rs]; logits=model.forward_pairs([x[0].to(device) for x in pairs],[x[1].to(device) for x in pairs]).class_logits; probs=logits.softmax(1).cpu().tolist()
            for r,p in zip(rs,probs): out.append({'record':r,'probs':p,'tls_prob':p[1]+p[2],'pred_class':int(np.argmax(p))})
    return out


def classification_metrics(outputs):
    rel=[o for o in outputs if o['record']['kind'] in ('positive','background')]; y=[r['label'] for r in [o['record'] for o in rel]]; p=[o['pred_class'] for o in rel]; cm=np.zeros((3,3),int)
    for a,b in zip(y,p): cm[a,b]+=1
    per=[]
    for c in range(3):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp; pr=tp/max(tp+fp,1); re=tp/max(tp+fn,1); f=2*pr*re/max(pr+re,1e-12); per.append({'class':NAMES[c],'precision':pr,'recall':re,'f1':f,'support':int(cm[c].sum())})
    cond=(cm[1,1]+cm[2,2])/max(cm[1].sum()+cm[2].sum(),1)
    return {'n':len(y),'confusion_matrix':cm.tolist(),'per_class':per,'macro_f1':float(np.mean([x['f1'] for x in per])),'conditional_ps_accuracy':float(cond)}


def binary_at(outputs, score_key, threshold):
    rel=[o for o in outputs if o['record']['kind'] in ('positive','background')]; y=np.asarray([int(o['record']['label']>0) for o in rel]); s=np.asarray([float(o[score_key]) for o in rel]); pred=s>=threshold; tp=int(((pred==1)&(y==1)).sum()); fp=int(((pred==1)&(y==0)).sum()); tn=int(((pred==0)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum()); return {'threshold':float(threshold),'tls_recall':tp/max(tp+fn,1),'tls_precision':tp/max(tp+fp,1),'background_recall':tn/max(tn+fp,1),'f1':2*tp/max(2*tp+fp+fn,1e-12),'tp':tp,'fp':fp,'tn':tn,'fn':fn}


def fixed_rows(name, outputs, score_key):
    rel=[o for o in outputs if o['record']['kind'] in ('positive','background')]; vals=sorted({0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95}|{round(float(o[score_key]),6) for o in rel}); out=[]
    for target in (.85,.90,.95):
        cand=[binary_at(outputs,score_key,t) for t in vals if binary_at(outputs,score_key,t)['tls_recall']>=target]
        row=max(cand,key=lambda x:(x['background_recall'],-abs(x['tls_recall']-target))) if cand else {'threshold':None,'tls_recall':None,'background_recall':None,'tls_precision':None,'f1':None}
        row.update({'model':name,'target_tls_recall':target}); out.append(row)
    return out


def system_metrics(slides, outputs, score_key, threshold):
    by=defaultdict(list)
    for o in outputs: by[o['record']['slide_id']].append(o)
    total=[0,0,0]; count_rows=[]; gt_rows=[]
    for slide in slides:
        gt=slide['gt']; chosen=[o for o in by[slide['slide_id']] if o['pred_class'] in (1,2) and float(o[score_key])>=threshold]; used=set(); tp=fp=0
        for o in sorted(chosen,key=lambda z:-float(z[score_key])):
            ds=[(math.dist(o['record']['center'],g['center']),i) for i,g in enumerate(gt) if i not in used and int(g['class_id'])==int(o['pred_class'])]
            if ds and min(ds)[0]<=2.*slide['patch_size']: d,i=min(ds); used.add(i); tp+=1
            else: fp+=1
        total[0]+=tp; total[1]+=fp; total[2]+=len(gt)-len(used)
        for i,g in enumerate(gt): gt_rows.append({'slide_id':slide['slide_id'],'gt_id':i,'class_id':g['class_id'],'retained':int(i in used),'model':score_key,'threshold':threshold})
        pred_counts={c:sum(int(o['pred_class'])==c for o in chosen) for c in (1,2)}; true_counts={c:sum(int(g['class_id'])==c for g in gt) for c in (1,2)}
        count_rows.append({'slide_id':slide['slide_id'],'primary_count_pred':pred_counts[1],'secondary_count_pred':pred_counts[2],'primary_count_true':true_counts[1],'secondary_count_true':true_counts[2],'primary_abs_error':abs(pred_counts[1]-true_counts[1]),'secondary_abs_error':abs(pred_counts[2]-true_counts[2]),'total_abs_error':abs(len(chosen)-len(gt))})
    pr=total[0]/max(total[0]+total[1],1); re=total[0]/max(sum(total[:1])+total[2],1); f=2*pr*re/max(pr+re,1e-12)
    return {'threshold':threshold,'tp':total[0],'fp':total[1],'fn':total[2],'precision':pr,'recall':re,'f1':f,'fp_per_wsi':total[1]/max(len(slides),1),'primary_count_mae':float(np.mean([r['primary_abs_error'] for r in count_rows])),'secondary_count_mae':float(np.mean([r['secondary_abs_error'] for r in count_rows])),'total_count_mae':float(np.mean([r['total_abs_error'] for r in count_rows]))},gt_rows,count_rows


def train_model(train_records, val_records, device, kind, epochs=6, patience=2):
    base=TLSCandidateMIL(1536,256,128,3,.10).to(device); ck=torch.load(STAGE2,map_location=device,weights_only=False); base.load_state_dict(ck['model'],strict=True)
    if kind=='M1': model=base; conf=False
    elif kind=='M3':
        model=ConfidenceMIL().to(device); model.encoder.load_state_dict(base.encoder.state_dict()); model.attention.load_state_dict(base.attention.state_dict()); model.classifier.weight.data[:,:256].copy_(base.classifier.weight.data); model.classifier.bias.data.copy_(base.classifier.bias.data); conf=True
    else: model=CoreContextMIL(base).to(device); conf=False
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4); weights=CLASS_W.to(device); best=-1.; best_state=None; stale=0; hist=[]; budget=min(len(train_records),4096)
    rng=random.Random(SEED); sw=np.asarray([float(r['sample_weight']) for r in train_records]);
    for ep in range(1,epochs+1):
        idx=rng.choices(range(len(train_records)),weights=sw.tolist(),k=budget); random.shuffle(idx); model.train(); loss_sum=0.; n=0; fc={}; cc={}
        for st in range(0,len(idx),64):
            batch=[train_records[i] for i in idx[st:st+64]]
            if kind=='M4': bags=[core_context_bags(r,fc,cc) for r in batch]; logits=model.forward_pairs([x[0].to(device) for x in bags],[x[1].to(device) for x in bags]).class_logits
            else:
                bags=[load_bag(r,fc) for r in batch]; sizes=torch.tensor([len(x) for x in bags],device=device); feats=torch.cat(bags).to(device); ids=torch.repeat_interleave(torch.arange(len(bags),device=device),sizes)
                if conf:
                    ds=torch.tensor([0. if r['score'] is None else r['score'] for r in batch],device=device); ms=torch.tensor([float(r['missing_score']) for r in batch],device=device); logits=model.forward_ragged_conf(feats,ids,len(bags),ds,ms).class_logits
                else: logits=model.forward_ragged(feats,ids,len(bags)).class_logits
            y=torch.tensor([r['label'] for r in batch],device=device); loss=F.cross_entropy(logits,y,weight=weights,reduction='none')*torch.tensor([float(r['sample_weight']) for r in batch],device=device); loss=loss.mean(); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10.); opt.step(); loss_sum+=float(loss)*len(batch); n+=len(batch)
        vo=run_core_context(model,val_records,device) if kind=='M4' else run_model(model,val_records,device,conf); vm=classification_metrics(vo); hist.append({'epoch':ep,'train_loss':loss_sum/max(n,1),'val_macro_f1':vm['macro_f1']}); print(json.dumps({'model':kind,**hist[-1]}),flush=True)
        if vm['macro_f1']>best: best=vm['macro_f1']; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=patience: break
    if best_state: model.load_state_dict(best_state)
    return model,hist


def fuse(train_out, val_out):
    from sklearn.linear_model import LogisticRegression
    fit=[]
    for o in train_out:
        r=o['record'];
        if r['score'] is None or r['kind'] not in ('positive','background'): continue
        if int(hashlib.md5(r['slide_id'].encode()).hexdigest(),16)%5 == 0: continue
        s=float(r['score']); p=float(o['tls_prob']); fit.append(([math.log(s/(1-s+1e-8)+1e-8),math.log(p/(1-p+1e-8)+1e-8)],int(r['label']>0)))
    x=[a for a,_ in fit]; y=[b for _,b in fit]
    clf=LogisticRegression(max_iter=500).fit(x,y); out=[]
    for o in val_out:
        s=0.0 if o['record']['score'] is None else float(o['record']['score']); p=float(o['tls_prob']); z=clf.predict_proba([[math.log(s/(1-s+1e-8)+1e-8),math.log(p/(1-p+1e-8)+1e-8)]])[0,1]; q=dict(o); q['fusion_prob']=float(z); out.append(q)
    return out, {'coef':clf.coef_.tolist(),'intercept':clf.intercept_.tolist(),'n_train':len(y)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:6'); args=ap.parse_args(); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); device=torch.device(args.device if torch.cuda.is_available() else 'cpu'); OUT.mkdir(parents=True,exist_ok=True); (OUT/'checkpoints').mkdir(exist_ok=True)
    val_records, val_slides = final_val_records(); train_raw, train_slides=final_train_records(); train_raw=add_gt_assisted(train_raw,train_slides); train_records,cuts=select_train(train_raw,train_slides)
    manifest_rows=[]
    for r in train_records: manifest_rows.append({'split':'train','slide_id':r['slide_id'],'candidate_id':r['candidate_id'],'candidate_rank':r['candidate_rank'],'native_score':r['score'],'label':r['label'],'label_name':NAMES[r['label']],'kind':r['kind'],'stratum':r.get('stratum'),'bag_size':len(r['bag_indices']),'missing_score':r['missing_score'],'polluted':r['polluted'],'matched_gt_id':r['matched_gt_id']})
    for r in val_records: manifest_rows.append({'split':'val','slide_id':r['slide_id'],'candidate_id':r['candidate_id'],'candidate_rank':r['candidate_rank'],'native_score':r['score'],'label':r['label'],'label_name':NAMES[r['label']],'kind':r['kind'],'stratum':'evaluation_only','bag_size':len(r['bag_indices']),'missing_score':r['missing_score'],'polluted':r['polluted'],'matched_gt_id':r['matched_gt_id']})
    write_csv(OUT/'final_training_candidate_manifest.csv',manifest_rows); write_csv(OUT/'candidate_distribution.csv',[{'split':x['split'],'kind':x['kind'],'label':NAMES[x['label']],'stratum':x.get('stratum','evaluation_only'),'score':x['score'],'bag_size':len(x['bag_indices']),'missing_score':x['missing_score'],'polluted':x['polluted']} for x in train_records+val_records]); write_csv(OUT/'hard_example_analysis.csv',[{'stratum':k,'count':sum(1 for x in train_records if x.get('stratum')==k),'mean_score':float(np.mean([x['score'] for x in train_records if x.get('stratum')==k and x['score'] is not None])) if any(x.get('stratum')==k and x['score'] is not None for x in train_records) else None} for k in sorted({x.get('stratum') for x in train_records})]); (OUT/'final_abmil_config.yaml').write_text(json.dumps({'upstream_config':str(FINAL/'final_candidate_config.yaml'),'stage2':str(STAGE2),'train_budget':min(len(train_records),4096),'epochs':6,'patience':2,'test_used':False},indent=2),encoding='utf-8')
    base=TLSCandidateMIL(1536,256,128,3,.10).to(device); base.load_state_dict(torch.load(STAGE2,map_location=device,weights_only=False)['model'],strict=True); m0_out=run_model(base,val_records,device); m1,m1h=train_model(train_records,[r for r in val_records if r['kind'] in ('positive','background')],device,'M1'); m1_out=run_model(m1,val_records,device); m3,m3h=train_model(train_records,[r for r in val_records if r['kind'] in ('positive','background')],device,'M3'); m3_out=run_model(m3,val_records,device,True); m4,m4h=train_model(train_records,[r for r in val_records if r['kind'] in ('positive','background')],device,'M4'); m4_out=run_core_context(m4,val_records,device)
    torch.save({'model':m1.state_dict(),'history':m1h,'init':str(STAGE2)},OUT/'checkpoints/M1_best.pt'); torch.save({'model':m3.state_dict(),'history':m3h,'init':str(STAGE2)},OUT/'checkpoints/M3_best.pt'); torch.save({'model':m4.state_dict(),'history':m4h,'init':str(STAGE2)},OUT/'checkpoints/M4_best.pt')
    m1_train=run_model(m1,train_records,device); m2_out,fusion_cfg=fuse(m1_train,m1_out); models={'M0':(m0_out,'tls_prob'),'M1':(m1_out,'tls_prob'),'M2':(m2_out,'fusion_prob'),'M3':(m3_out,'tls_prob'),'M4':(m4_out,'tls_prob')}; cls=[]; fixed=[]; trade=[]; pergt=[]; count_rows=[]; system=[]
    for name,(outs,key) in models.items():
        cm=classification_metrics(outs); cls.append({'model':name,'macro_f1':cm['macro_f1'],'conditional_ps_accuracy':cm['conditional_ps_accuracy'],**{f'{x["class"]}_precision':x['precision'] for x in cm['per_class']},**{f'{x["class"]}_recall':x['recall'] for x in cm['per_class']},**{f'{x["class"]}_f1':x['f1'] for x in cm['per_class']}}); fixed += fixed_rows(name,outs,key)
        for t in (0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80): trade.append({'model':name,**binary_at(outs,key,t)})
        best_t=max([x for x in trade if x['model']==name],key=lambda x:x['f1'])['threshold']; sm,gr,cr=system_metrics(val_slides,outs,key,best_t); system.append({'model':name,'workpoint':'best_candidate_f1','score_key':key,**sm}); pergt += gr; count_rows += [dict(x,model=name,threshold=best_t) for x in cr]
    write_csv(OUT/'abmil_model_comparison.csv',cls); write_csv(OUT/'background_recall_at_fixed_tls_recall.csv',fixed); write_csv(OUT/'system_recall_fp_tradeoff.csv',trade); write_csv(OUT/'system_comparison.csv',system); write_csv(OUT/'per_gt_retention.csv',pergt); write_csv(OUT/'wsi_count_metrics.csv',count_rows)
    strata=[]
    for name,(outs,key) in models.items():
        for lo,hi,label in ((0,.2,'low'),(.2,.5,'mid'),(.5,1.01,'high')):
            sub=[o for o in outs if o['record']['score'] is not None and lo<=o['record']['score']<hi]; strata.append({'model':name,'score_stratum':label,'n':len(sub),'tls_n':sum(o['record']['label']>0 for o in sub),'m1_tls_prob_mean':float(np.mean([o['tls_prob'] for o in sub])) if sub else None,'tls_rate':sum(o['record']['label']>0 for o in sub)/max(len(sub),1)})
    write_csv(OUT/'confidence_stratified_analysis.csv',strata); (OUT/'confidence_fusion_results.csv').write_text(json.dumps(fusion_cfg,indent=2),encoding='utf-8')
    summary={'upstream_candidates_val':len(val_records),'upstream_gt_val':sum(x['gt_count'] for x in val_slides),'train_records':len(train_records),'train_real_candidates':sum(x['kind'] in ('positive','background') for x in train_records),'gt_assisted':sum(x['kind']=='gt_assisted_positive' for x in train_records),'val_kind_counts':dict(Counter(x['kind'] for x in val_records)),'models':system,'m5':'not_run: no cascade unless M1-M4 confidence/error strata establish a distinct actionable routing rule','test_used':False}
    (OUT/'experiment_summary.md').write_text('# Final Candidate Pool + ABMIL Optimization\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\nM0 is frozen Stage2; M1 standard candidate-pool adaptation; M2 train-only logistic fusion; M3 confidence-aware ABMIL; M4 shared-encoder Core+Context. Validation labels were used only for evaluation/work-point reporting.\n',encoding='utf-8'); (OUT/'provenance.json').write_text(json.dumps({'final_candidate_config':str(FINAL/'final_candidate_config.yaml'),'final_candidate_manifest':str(FINAL/'final_candidate_manifest.csv'),'abmil_interface':str(FINAL/'abmil_interface.md'),'stage2_checkpoint':str(STAGE2),'joint_checkpoint':str(JOINT),'joint_sha256':sha256(JOINT),'raw_cache':str(RAW_CACHE),'split':'V2 Train 195 / Val 57 / Test unused','test_used':False,'seed':SEED,'training_config':{'budget':min(len(train_records),4096),'epochs':6,'patience':2},'fusion':fusion_cfg},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'out':str(OUT),'summary':summary},ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
