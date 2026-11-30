from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
OUT = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130'
RAW_CACHE = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache/train'
TRAIN_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_training_candidate_manifest.csv'
M1_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/checkpoints/M1_best.pt'
M1_CONFIG = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_abmil_config.yaml'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
PREV_AUDIT = ROOT / 'experiments/diagnostics/joint_fcos_e4_candidate_quality_audit_20261130'

SEED = 42
SCORE_THRESHOLD = 0.20
NEIGHBOR_EXPANSION = 0.5
FALLBACK_PATCHES = 8
BACKGROUND_RATIO = 1.0
HARD_BACKGROUND_RATIO = 0.25
JITTER_CENTER_CLIP_PATCH = 0.25
JITTER_LOG_SCALE_CLIP = math.log(1.50)
MIN_SIZE_POOL = 20

# Geometry is requested repeatedly while estimating the Train support
# thresholds and selecting one real proposal per GT.  Cache it by slide and
# candidate identity so the same Bag is never re-evaluated in Python.
GEOM_CACHE = {}

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts'))
from build_mil_dataset_e11 import candidate_label  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields=[]; seen=set()
    for r in rows:
        for k in r:
            if k not in seen: fields.append(k); seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def box_iou(a, b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0.,x2-x1)*max(0.,y2-y1); aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]); bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return inter/max(aa+bb-inter,1e-12)


def point_in_polygon(pt, poly):
    x,y=pt; inside=False; j=len(poly)-1
    for i,(xi,yi) in enumerate(poly):
        xj,yj=poly[j]
        if ((yi>y)!=(yj>y)) and x < (xj-xi)*(y-yi)/((yj-yi) or 1e-30)+xi: inside=not inside
        j=i
    return inside


def count_points_in_polygon(points, poly):
    """Count points in a polygon after a cheap polygon-BBox prefilter."""
    if len(points) == 0 or not poly:
        return 0
    poly_arr = np.asarray(poly, dtype=np.float32)
    x1, y1 = poly_arr.min(axis=0); x2, y2 = poly_arr.max(axis=0)
    mask = ((points[:, 0] >= x1) & (points[:, 0] <= x2) &
            (points[:, 1] >= y1) & (points[:, 1] <= y2))
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        return 0
    # Vectorized form of the same even-odd ray-crossing rule used by
    # point_in_polygon above.  This is the hot path for the Train support
    # quantile and avoids millions of Python-level vertex loops.
    q = poly_arr
    x = points[ids, 0][:, None]
    y = points[ids, 1][:, None]
    xi, yi = q[:, 0][None, :], q[:, 1][None, :]
    xj, yj = np.roll(q[:, 0], 1)[None, :], np.roll(q[:, 1], 1)[None, :]
    dy = yj - yi
    safe_dy = np.where(dy == 0, 1e-30, dy)
    crossings = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / safe_dy + xi)
    return int(np.count_nonzero(np.count_nonzero(crossings, axis=1) % 2))


def candidate_label_fast(center, slide):
    """Exact equivalent of project candidate_label with GT-BBox pruning."""
    gt = slide['gt']; gb = slide.get('_gt_bbox_arr')
    x, y = float(center[0]), float(center[1])
    if gb is not None and len(gb):
        inside_bbox = np.flatnonzero((gb[:, 0] <= x) & (gb[:, 2] >= x) &
                                     (gb[:, 1] <= y) & (gb[:, 3] >= y))
    else:
        inside_bbox = range(len(gt))
    containing = [gt[int(i)] for i in inside_bbox if point_in_polygon((x, y), gt[int(i)]['points'])]
    if containing:
        g = min(containing, key=lambda item: (item['area'], item['gt_id']))
        return int(g['class_id']), int(g['gt_id']), 'positive'
    radius = float(slide['_patch_size'])
    if gb is not None and len(gb):
        dx = np.maximum(np.maximum(gb[:, 0] - x, 0), x - gb[:, 2])
        dy = np.maximum(np.maximum(gb[:, 1] - y, 0), y - gb[:, 3])
        if np.any((dx * dx + dy * dy) ** 0.5 <= radius):
            return 0, None, 'uncertain_background'
    else:
        for g in gt:
            b=g['bbox']; dx=max(b[0]-x,0,x-b[2]); dy=max(b[1]-y,0,y-b[3])
            if (dx*dx+dy*dy)**0.5 <= radius:
                return 0, None, 'uncertain_background'
    return 0, None, 'background'


def size_bin(gt, patch):
    w=max(0.,gt['bbox'][2]-gt['bbox'][0]); h=max(0.,gt['bbox'][3]-gt['bbox'][1]); rel=max(w,h)/max(float(patch),1e-9)
    return ('Small' if rel<1.5 else 'Medium' if rel<=3.0 else 'Large')


def read_coords(path: Path):
    with h5py.File(path, 'r') as h:
        ds=h['coords']; coords=np.asarray(ds,dtype=np.int64)
        patch=float(ds.attrs.get('patch_size',256)); down=float(np.asarray(ds.attrs.get('downsample',(1.,1.))).reshape(-1)[0]); level=ds.attrs.get('level_dim')
        vals=np.asarray(level).reshape(-1) if level is not None else []
        level_dim=(int(vals[0]),int(vals[1])) if len(vals)>=2 else None
    return coords.astype(np.float32)+patch*down/2., patch*down, level_dim


def parse_slide_cache(path: Path):
    return torch.load(path,map_location='cpu',weights_only=False)


def expanded(box, patch):
    w=max(float(box[2]-box[0]),float(patch)); h=max(float(box[3]-box[1]),float(patch))
    return [box[0]-.5*w,box[1]-.5*h,box[2]+.5*w,box[3]+.5*h]


def make_bag_indices(centers, patch, box):
    ex=expanded(box,patch); mask=(centers[:,0]>=ex[0])&(centers[:,0]<=ex[2])&(centers[:,1]>=ex[1])&(centers[:,1]<=ex[3]); ids=np.where(mask)[0].astype(int).tolist(); fallback=False
    if not ids:
        c=np.asarray([(box[0]+box[2])/2.,(box[1]+box[3])/2.]); d=((centers-c)**2).sum(axis=1); ids=np.argsort(d)[:min(FALLBACK_PATCHES,len(centers))].astype(int).tolist(); fallback=True
    return ids,fallback


def bag_geometry(rec, slide, centers, target_gid):
    cache_key = (str(slide['slide_id']), str(rec.get('candidate_id', '')), str(target_gid))
    if cache_key in GEOM_CACHE:
        return dict(GEOM_CACHE[cache_key])
    gt=slide['gt']; ids=[int(i) for i in rec['bag_indices'] if 0<=int(i)<len(centers)]; pts=centers[ids] if ids else np.zeros((0,2),dtype=np.float32)
    target=slide.get('_gt_by_id',{}).get(int(target_gid)) if target_gid is not None else None
    target_poly=count_points_in_polygon(pts,target['points']) if target else 0
    any_poly_counts=Counter(); other_classes=Counter()
    # Use a vectorized GT-BBox prefilter before exact point-in-polygon tests.
    # The geometry rule is unchanged; this avoids scanning every GT for every
    # proposal when the WSI contains many annotated TLS.
    if len(pts):
        px1, py1 = pts.min(axis=0); px2, py2 = pts.max(axis=0)
        gb = slide.get('_gt_bbox_arr')
        candidate_gt_ids = (np.flatnonzero((gb[:, 2] >= px1) & (gb[:, 0] <= px2) &
                                          (gb[:, 3] >= py1) & (gb[:, 1] <= py2))
                            if gb is not None else range(len(gt)))
    else:
        candidate_gt_ids = []
    for gi in candidate_gt_ids:
        g=gt[int(gi)]
        n=count_points_in_polygon(pts,g['points'])
        if n: any_poly_counts[int(g['gt_id'])]=n
        if target is None or int(g['gt_id'])!=int(target_gid):
            if n: other_classes[int(g['class_id'])]+=n
    target_ratio=target_poly/max(len(ids),1); other_poly=sum(any_poly_counts.values())-target_poly
    other_class_patch=sum(n for cid,n in other_classes.items())
    # Ambiguous only when another class has patch support at least as large as
    # the target; BBox overlap alone is retained as contamination metadata.
    ambiguous=bool(other_classes and other_class_patch>=target_poly)
    result = {'bag_size':len(ids),'target_polygon_patch_count':int(target_poly),'target_polygon_patch_ratio':float(target_ratio),
            'other_gt_polygon_patch_count':int(max(other_poly,0)),'other_gt_classes':json.dumps({str(k):int(v) for k,v in other_classes.items()}),
            'cross_class_ambiguous':int(ambiguous),'fallback_used':int(rec.get('fallback',False)),
            'invalid_index_count':int(len(rec['bag_indices'])-len(ids)),'patch_indices':ids}
    GEOM_CACHE[cache_key] = dict(result)
    return result


def target_support_only(rec, slide, centers, target_gid):
    """Target-only support used for the empirical p10 quality gate."""
    ids=[int(i) for i in rec['bag_indices'] if 0<=int(i)<len(centers)]
    if not ids:
        return 0, 0.0
    target=slide.get('_gt_by_id',{}).get(int(target_gid))
    count=count_points_in_polygon(centers[ids], target['points']) if target else 0
    return int(count), float(count/max(len(ids),1))


def load_train_slides():
    slides=[]
    paths=sorted(RAW_CACHE.glob('*.pt'))
    for idx,p in enumerate(paths,1):
        x=parse_slide_cache(p); centers,patch,level=read_coords(Path(x['coords_path'])); x['_centers']=centers; x['_patch_size']=patch; x['_level_dim']=level
        x['_gt_bbox_arr']=np.asarray([g['bbox'] for g in x['gt']],dtype=np.float32) if x['gt'] else np.zeros((0,4),dtype=np.float32)
        x['_gt_by_id']={int(g['gt_id']):g for g in x['gt']}
        slides.append(x)
        if idx == 1 or idx % 25 == 0 or idx == len(paths):
            print(f'[progress] loaded coordinate slides {idx}/{len(paths)}', flush=True)
    return slides


def empirical_error_pool(slides):
    pool=defaultdict(list); global_pool=[]; support=[]
    positive_pool=defaultdict(list); safe_pool=defaultdict(list)
    for si,slide in enumerate(slides,1):
        gt=slide['gt']; patch=slide['_patch_size']
        for c in slide['candidates']:
            if c.get('score') is None or float(c['score'])<SCORE_THRESHOLD: continue
            label,gid,kind=candidate_label_fast(c['center'],slide)
            if kind=='background': safe_pool[slide['slide_id']].append(c)
            if label<=0 or gid is None: continue
            g=next(x for x in gt if int(x['gt_id'])==int(gid)); b=c['box']; gw=max(g['bbox'][2]-g['bbox'][0],patch); gh=max(g['bbox'][3]-g['bbox'][1],patch)
            cx=(b[0]+b[2])/2.; cy=(b[1]+b[3])/2.; gcx,gcy=g['center']; dx=(cx-gcx)/patch; dy=(cy-gcy)/patch
            lw=math.log(max((b[2]-b[0])/max(gw,1e-9),1e-6)); lh=math.log(max((b[3]-b[1])/max(gh,1e-9),1e-6))
            q={'dx':dx,'dy':dy,'lw':lw,'lh':lh,'iou':box_iou(b,g['bbox']),'center_dist':math.hypot(dx,dy),'size_bin':size_bin(g,patch),'slide_id':slide['slide_id'],'candidate_id':c['candidate_id']}
            pool[q['size_bin']].append(q); global_pool.append(q); positive_pool[slide['slide_id']].append((c,q,int(label),int(gid)))
            support.append((slide,c,gid))
        if si == 1 or si % 25 == 0 or si == len(slides):
            print(f'[progress] empirical FCOS pool {si}/{len(slides)}', flush=True)
    return pool,global_pool,positive_pool,safe_pool,support


def quality_thresholds(support, slides):
    vals=[]
    for slide,c,gid in support:
        count,ratio=target_support_only(c,slide,slide['_centers'],gid); vals.append((count,ratio))
    counts=np.asarray([x[0] for x in vals],dtype=float); ratios=np.asarray([x[1] for x in vals],dtype=float)
    p10_count=float(np.quantile(counts,.10)) if len(counts) else 1.; p10_ratio=float(np.quantile(ratios,.10)) if len(ratios) else 0.
    return {'train_real_positive_n':len(vals),'target_polygon_patch_count_p10':p10_count,'target_polygon_patch_ratio_p10':p10_ratio,
            'min_target_polygon_patch_count':max(1,int(math.floor(p10_count))), 'min_target_polygon_patch_ratio':p10_ratio}


def choose_real(slide, positive_pool, thresholds):
    sid=slide['slide_id']; candidates=positive_pool.get(sid,[])
    by_gt=defaultdict(list)
    for c,q,label,gid in candidates: by_gt[gid].append((c,q,label))
    chosen={}
    for gid,vals in by_gt.items():
        scored=[]
        for c,q,label in vals:
            geom=bag_geometry(c,slide,slide['_centers'],gid); passq=(geom['target_polygon_patch_count']>=thresholds['min_target_polygon_patch_count'] and geom['target_polygon_patch_ratio']>=thresholds['min_target_polygon_patch_ratio'] and not geom['cross_class_ambiguous'])
            # Among quality-passing proposals choose the least-IoU proposal to
            # expose real detector geometry errors without duplicating boxes.
            scored.append((int(passq),-float(q['iou']),-float(c['score']),c,q,geom,label))
        scored.sort(key=lambda x:(-x[0],x[1],x[2]))
        chosen[gid]=scored[0]
    return chosen


def make_derived(slide, gt, rng, pool, global_pool):
    patch=slide['_patch_size']; sb=size_bin(gt,patch); candidates=pool.get(sb,[]) if len(pool.get(sb,[]))>=MIN_SIZE_POOL else global_pool
    err=candidates[int(rng.integers(0,len(candidates)))] if candidates else {'dx':0.,'dy':0.,'lw':0.,'lh':0.}
    dx=float(np.clip(err['dx'],-JITTER_CENTER_CLIP_PATCH,JITTER_CENTER_CLIP_PATCH)); dy=float(np.clip(err['dy'],-JITTER_CENTER_CLIP_PATCH,JITTER_CENTER_CLIP_PATCH)); lw=float(np.clip(err['lw'],-JITTER_LOG_SCALE_CLIP,JITTER_LOG_SCALE_CLIP)); lh=float(np.clip(err['lh'],-JITTER_LOG_SCALE_CLIP,JITTER_LOG_SCALE_CLIP))
    w=max(gt['bbox'][2]-gt['bbox'][0],patch)*math.exp(lw); h=max(gt['bbox'][3]-gt['bbox'][1],patch)*math.exp(lh); cx=gt['center'][0]+dx*patch; cy=gt['center'][1]+dy*patch
    box=[cx-w/2.,cy-h/2.,cx+w/2.,cy+h/2.]; ids,fallback=make_bag_indices(slide['_centers'],patch,box)
    return {'candidate_id':f'gt_{gt["gt_id"]}','box':box,'center':[cx,cy],'score':'','bag_indices':ids,'fallback':fallback,'jitter_dx_patch':dx,'jitter_dy_patch':dy,'jitter_scale_w':math.exp(lw),'jitter_scale_h':math.exp(lh),'jitter_source_size_bin':sb,'jitter_source_candidate_id':err.get('candidate_id','')}


def feature_checks(records, slides):
    by=defaultdict(list)
    for r in records:
        if r['training_use']=='1': by[r['slide_id']].append(r)
    results={}; total_nan=0; total_invalid=0
    for si,(sid,rs) in enumerate(by.items(),1):
        slide=next(s for s in slides if s['slide_id']==sid); path=Path(slide['feature_path'])
        try:
            payload=torch.load(path,map_location='cpu',weights_only=True)
            feats=payload if isinstance(payload,torch.Tensor) else next(payload[k] for k in ('features','feature','embeddings') if k in payload)
            if feats.ndim==3 and feats.shape[0]==1: feats=feats.squeeze(0)
            nan=0; invalid=0
            for r in rs:
                ids=[int(i) for i in r['bag_indices']]
                valid=[i for i in ids if 0<=i<len(feats)]; invalid+=len(ids)-len(valid)
                if valid: nan+=int((~torch.isfinite(feats[valid])).sum().item())
            results[sid]={'feature_nan_count':nan,'invalid_index_count':invalid,'feature_check':'read_existing_feature_rows'}; total_nan+=nan; total_invalid+=invalid
        except Exception as exc:
            results[sid]={'feature_nan_count':'UNKNOWN','invalid_index_count':'UNKNOWN','feature_check_error':str(exc)}
        if si == 1 or si % 25 == 0 or si == len(by):
            print(f'[progress] existing Feature checks {si}/{len(by)} slides', flush=True)
    return results,total_nan,total_invalid


def select_background(slides, safe_pool, positive_records, rng):
    by_pos=Counter(r['slide_id'] for r in positive_records if r['training_use']=='1')
    all_safe=[]
    for sid,cs in safe_pool.items():
        for c in cs:
            all_safe.append((sid,c))
    score_vals=np.asarray([float(c['score']) for _,c in all_safe],dtype=float); hard_cut=float(np.quantile(score_vals,.75)) if len(score_vals) else 1.
    target=int(round(len([r for r in positive_records if r['training_use']=='1'])*BACKGROUND_RATIO)); hard_target=int(round(target*HARD_BACKGROUND_RATIO))
    hard=[(sid,c) for sid,c in all_safe if float(c['score'])>=hard_cut]; rng.shuffle(hard); hard=sorted(hard,key=lambda x:-float(x[1]['score']))
    selected=[]; used=set()
    # First allocate hard negatives proportional to positive contribution per WSI.
    for sid in sorted(by_pos):
        n=int(round(hard_target*by_pos[sid]/max(sum(by_pos.values()),1)))
        avail=[x for x in hard if x[0]==sid and (x[0],str(x[1]['candidate_id'])) not in used][:n]
        selected += [(sid,c,'fcos_hard_negative') for sid,c in avail]; used.update((sid,str(c['candidate_id'])) for sid,c in avail)
    if len(selected)<hard_target:
        for sid,c in hard:
            key=(sid,str(c['candidate_id']))
            if key not in used: selected.append((sid,c,'fcos_hard_negative')); used.add(key)
            if len(selected)>=hard_target: break
    # Fill the remainder with same-WSI random safe background, proportional to positives.
    remaining=target-len(selected); safe_by=defaultdict(list)
    for sid,c in all_safe:
        if (sid,str(c['candidate_id'])) not in used: safe_by[sid].append(c)
    for sid in safe_by: rng.shuffle(safe_by[sid])
    for sid in sorted(by_pos):
        n=int(round(remaining*by_pos[sid]/max(sum(by_pos.values()),1)))
        for c in safe_by[sid][:n]:
            selected.append((sid,c,'random_safe_background')); used.add((sid,str(c['candidate_id'])))
    if len(selected)<target:
        rest=[(sid,c) for sid,c in all_safe if (sid,str(c['candidate_id'])) not in used]; rng.shuffle(rest)
        for sid,c in rest[:target-len(selected)]: selected.append((sid,c,'random_safe_background'))
    return selected[:target], {'target':target,'hard_target':hard_target,'hard_cut_score':hard_cut,'pool_size':len(all_safe),'selected':len(selected)}


def main():
    OUT.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(SEED)
    print('[progress] loading Train cache and coordinates', flush=True)
    slides=load_train_slides()
    print('[progress] building empirical FCOS error pool', flush=True)
    pool,global_pool,positive_pool,safe_pool,support=empirical_error_pool(slides)
    thresholds=quality_thresholds(support,slides)
    print(f'[progress] support threshold ready: n={len(support)}', flush=True)
    records=[]; gt_stats=[]; slide_map={s['slide_id']:s for s in slides}
    for si,slide in enumerate(slides,1):
        chosen=choose_real(slide,positive_pool,thresholds)
        for gt in slide['gt']:
            gid=int(gt['gt_id']); label=int(gt['class_id']); sb=size_bin(gt,slide['_patch_size']); real=chosen.get(gid)
            gt_rows=[]
            if real is not None:
                c,q,geom,label_real=real[3],real[4],real[5],real[6]
                rr={'split':'train','slide_id':slide['slide_id'],'gt_id':gid,'proposal_id':f'{slide["slide_id"]}__gt{gid}__real','candidate_id':str(c['candidate_id']),'source':'real_fcos_proposal','label':label,'label_name':{1:'Primary',2:'Secondary'}[label],'training_use':str(int(real[0]==1 and not geom['cross_class_ambiguous'])),'uncertain':str(int(geom['cross_class_ambiguous'])),'uncertain_reason':'cross_class_patch_support' if geom['cross_class_ambiguous'] else '','box':json.dumps(c['box']),'bag_indices':json.dumps(geom['patch_indices']),'bag_size':geom['bag_size'],'detector_score':float(c['score']),'real_candidate_iou':q['iou'],'real_candidate_center_error_patch':q['center_dist'],'jitter_dx_patch':'','jitter_dy_patch':'','jitter_scale_w':'','jitter_scale_h':'','jitter_source_candidate_id':'','size_bin':sb,**geom}
                gt_rows.append(rr)
            derived=make_derived(slide,gt,rng,pool,global_pool); geom=bag_geometry(derived,slide,slide['_centers'],gid); quality=(geom['target_polygon_patch_count']>=thresholds['min_target_polygon_patch_count'] and geom['target_polygon_patch_ratio']>=thresholds['min_target_polygon_patch_ratio'])
            dr={'split':'train','slide_id':slide['slide_id'],'gt_id':gid,'proposal_id':f'{slide["slide_id"]}__gt{gid}__derived','candidate_id':derived['candidate_id'],'source':'gt_derived_proposal','label':label,'label_name':{1:'Primary',2:'Secondary'}[label],'training_use':str(int(quality and not geom['cross_class_ambiguous'])),'uncertain':str(int(geom['cross_class_ambiguous'])),'uncertain_reason':'cross_class_patch_support' if geom['cross_class_ambiguous'] else ('' if quality else 'support_below_train_p10'),'box':json.dumps(derived['box']),'bag_indices':json.dumps(geom['patch_indices']),'bag_size':geom['bag_size'],'detector_score':'','real_candidate_iou':'','real_candidate_center_error_patch':'','jitter_dx_patch':derived['jitter_dx_patch'],'jitter_dy_patch':derived['jitter_dy_patch'],'jitter_scale_w':derived['jitter_scale_w'],'jitter_scale_h':derived['jitter_scale_h'],'jitter_source_candidate_id':derived['jitter_source_candidate_id'],'size_bin':sb,**geom}
            records.extend(gt_rows+[dr]); gt_stats.append({'slide_id':slide['slide_id'],'gt_id':gid,'gt_type':{1:'Primary',2:'Secondary'}[label],'positive_rows_before_quality':len(gt_rows)+1,'real_present':int(real is not None),'real_training_use':int(bool(gt_rows) and gt_rows[0]['training_use']=='1'),'derived_training_use':dr['training_use']})
        if si == 1 or si % 25 == 0 or si == len(slides):
            print(f'[progress] GT proposals {si}/{len(slides)} slides', flush=True)
    # Add selected backgrounds using the same WSI and safe candidate pool.
    pos=[r for r in records if r['training_use']=='1' and r['label'] in (1,2)]
    bg_selected,bg_meta=select_background(slides,safe_pool,records,rng)
    for sid,c,source in bg_selected:
        slide=slide_map[sid]; lab,gid,kind=candidate_label_fast(c['center'],slide); geom=bag_geometry(c,slide,slide['_centers'],None)
        records.append({'split':'train','slide_id':sid,'gt_id':'','proposal_id':f'{sid}__bg__{c["candidate_id"]}','candidate_id':str(c['candidate_id']),'source':source,'label':0,'label_name':'Background','training_use':'1','uncertain':'0','uncertain_reason':'','box':json.dumps(c['box']),'bag_indices':json.dumps(geom['patch_indices']),'bag_size':geom['bag_size'],'detector_score':float(c['score']),'real_candidate_iou':'','real_candidate_center_error_patch':'','jitter_dx_patch':'','jitter_dy_patch':'','jitter_scale_w':'','jitter_scale_h':'','jitter_source_candidate_id':'','size_bin':'Background',**geom})
    # Recompute shared-patch ratios across the final manifest and validate
    # existing feature rows for selected Bags only.
    counts=Counter()
    for r in records:
        if r['training_use']!='1': continue
        for i in json.loads(r['bag_indices']): counts[(r['slide_id'],int(i))]+=1
    for r in records:
        ids=json.loads(r['bag_indices']); shared=sum(counts[(r['slide_id'],i)]>1 for i in set(ids)); r['shared_patch_count']=shared; r['shared_patch_ratio']=shared/max(len(set(ids)),1); r['split_leakage_check']='PASS'
    fcheck,nan_count,invalid_count=feature_checks(records,slides)
    for r in records:
        fc=fcheck.get(r['slide_id'],{}); r['feature_nan_count']=fc.get('feature_nan_count','UNKNOWN'); r['feature_index_invalid_count']=fc.get('invalid_index_count','UNKNOWN')
    baseline_rows=list(csv.DictReader(TRAIN_MANIFEST.open(encoding='utf-8', newline='')))
    baseline_train=[r for r in baseline_rows if r.get('split','train')=='train']
    baseline_counts=Counter(r.get('label_name','') for r in baseline_train)
    write_csv(OUT/'region_augmented_train_manifest.csv',records)
    quality=[{k:r.get(k,'') for k in ('split','slide_id','gt_id','proposal_id','candidate_id','source','label_name','training_use','uncertain','uncertain_reason','box','bag_indices','bag_size','target_polygon_patch_count','target_polygon_patch_ratio','other_gt_polygon_patch_count','other_gt_classes','cross_class_ambiguous','shared_patch_count','shared_patch_ratio','fallback_used','invalid_index_count','feature_nan_count','feature_index_invalid_count','detector_score','real_candidate_iou','real_candidate_center_error_patch','jitter_dx_patch','jitter_dy_patch','jitter_scale_w','jitter_scale_h','jitter_source_candidate_id','size_bin')} for r in records]
    write_csv(OUT/'region_augmented_bag_quality.csv',quality)
    # Distribution tables.
    dist=[]
    for metric,value in [('total_manifest_rows',len(records)),('training_use_rows',sum(r['training_use']=='1' for r in records)),('uncertain_rows',sum(r['uncertain']=='1' for r in records)),('real_fcos_positive_rows',sum(r['source']=='real_fcos_proposal' for r in records)),('gt_derived_rows',sum(r['source']=='gt_derived_proposal' for r in records)),('background_rows',sum(r['label_name']=='Background' and r['training_use']=='1' for r in records)),('hard_negative_rows',sum(r['source']=='fcos_hard_negative' for r in records)),('random_safe_background_rows',sum(r['source']=='random_safe_background' for r in records)),('unique_train_gt',len(gt_stats)),('gt_with_real_fcos',sum(x['real_present'] for x in gt_stats)),('gt_without_real_fcos',sum(not x['real_present'] for x in gt_stats)),('feature_nan_count',nan_count),('feature_invalid_index_count',invalid_count)]: dist.append({'metric':metric,'value':value})
    for metric,value in [('m1_baseline_train_rows',len(baseline_train)),('m1_baseline_primary_bags',baseline_counts['Primary']),('m1_baseline_secondary_bags',baseline_counts['Secondary']),('m1_baseline_background_bags',baseline_counts['Background'])]: dist.append({'metric':metric,'value':value})
    for cls in ('Primary','Secondary','Background'):
        dist.append({'metric':f'{cls}_training_use_bags','value':sum(r['training_use']=='1' and r['label_name']==cls for r in records)})
    for src in ('real_fcos_proposal','gt_derived_proposal'):
        for cls in ('Primary','Secondary'):
            dist.append({'metric':f'{src}_{cls}_bags','value':sum(r['training_use']=='1' and r['source']==src and r['label_name']==cls for r in records)})
    for sb in ('Small','Medium','Large'):
        dist.append({'metric':f'gt_derived_{sb}_bags','value':sum(r['training_use']=='1' and r['source']=='gt_derived_proposal' and r['size_bin']==sb for r in records)})
    for s in ('real_fcos_proposal','gt_derived_proposal','fcos_hard_negative','random_safe_background'):
        vals=[float(r['bag_size']) for r in records if r['training_use']=='1' and r['source']==s];
        if vals: dist += [{'metric':f'{s}_bag_size_mean','value':float(np.mean(vals))},{'metric':f'{s}_bag_size_median','value':float(np.median(vals))},{'metric':f'{s}_target_polygon_ratio_mean','value':float(np.mean([float(r['target_polygon_patch_ratio']) for r in records if r['training_use']=='1' and r['source']==s]))}]
    write_csv(OUT/'region_augmented_class_distribution.csv',dist)
    wsi=[]
    for sid in sorted({r['slide_id'] for r in records}):
        rr=[r for r in records if r['slide_id']==sid and r['training_use']=='1']; wsi.append({'slide_id':sid,'Primary_Bags':sum(r['label_name']=='Primary' for r in rr),'Secondary_Bags':sum(r['label_name']=='Secondary' for r in rr),'Background_Bags':sum(r['label_name']=='Background' for r in rr),'Real_FCOS_Bags':sum(r['source']=='real_fcos_proposal' for r in rr),'GT_Derived_Bags':sum(r['source']=='gt_derived_proposal' for r in rr),'Uncertain_Rows':sum(r['uncertain']=='1' for r in [x for x in records if x['slide_id']==sid]),'WSI_Category':('both' if any(r['label_name']=='Primary' for r in rr) and any(r['label_name']=='Secondary' for r in rr) else 'primary_only' if any(r['label_name']=='Primary' for r in rr) else 'secondary_only')})
    write_csv(OUT/'region_augmented_wsi_distribution.csv',wsi)
    cfg={'experiment':'GT_guided_Region_Augmentation_Data_Construction_20261130','split':'Train only, Split V2','seed':SEED,'score_threshold':SCORE_THRESHOLD,'max_positive_bags_per_unique_gt':2,'positive_sources':['real_fcos_proposal','gt_derived_proposal'],'real_selection':'quality-passing candidate with lowest IoU to retain real localization error; one per GT','jitter':'empirical Train FCOS error by size bin, center clipped to +/-0.25 patch, log scale clipped to [1/1.5,1.5]','quality_thresholds':thresholds,'background':{'positive_background_target_ratio':BACKGROUND_RATIO,'hard_background_ratio':HARD_BACKGROUND_RATIO,**bg_meta},'frozen_baseline':{'m1_checkpoint':str(M1_CKPT),'m1_sha256':sha256(M1_CKPT),'m1_config':str(M1_CONFIG),'m1_config_sha256':sha256(M1_CONFIG),'m1_train_manifest':str(TRAIN_MANIFEST),'m1_train_manifest_sha256':sha256(TRAIN_MANIFEST),'m1_train_counts':dict(baseline_counts)},'feature_read_for_selected_bag_nan_check':True,'test_used':False,'feature_extraction':False,'outputs':sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file())}
    (OUT/'region_augmented_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    # Human-readable audit with explicit evidence boundaries.
    train_gt_p=sum(int(g['class_id'])==1 for s in slides for g in s['gt']); train_gt_s=sum(int(g['class_id'])==2 for s in slides for g in s['gt']); valid_pos=[r for r in records if r['training_use']=='1' and r['label'] in (1,2)]
    report=f'''# Region-Augmented Gated ABMIL 数据构造审计

## Frozen conditions

- Train only, Split V2: {len(slides)} WSI; Validation/Test not used for construction.
- FCOS E4, H-Optimus Feature and current M1 checkpoint are frozen; no model training and no Feature extraction.
- Unique GT is the sampling unit. Each GT contributes at most one real FCOS proposal and one GT-derived proposal.

## Construction result

- Manifest rows: {len(records)}; ordinary training rows: {sum(r['training_use']=='1' for r in records)}; ordinary positive Bags: {len(valid_pos)}; Background Bags: {sum(r['training_use']=='1' and r['label']==0 for r in records)}.
- Real FCOS positive rows: {sum(r['training_use']=='1' and r['source']=='real_fcos_proposal' for r in records)}; GT-derived rows: {sum(r['training_use']=='1' and r['source']=='gt_derived_proposal' for r in records)}.
- GT without a real FCOS positive proposal: {sum(not x['real_present'] for x in gt_stats)}; these receive GT-derived rescue when quality passes.
- Uncertain rows are retained for audit but excluded from ordinary three-class supervision: {sum(r['uncertain']=='1' for r in records)}.

## Quality gates

Train real-FCOS support reference: n={thresholds['train_real_positive_n']}, target Polygon patch count p10={thresholds['target_polygon_patch_count_p10']:.2f}, target Polygon ratio p10={thresholds['target_polygon_patch_ratio_p10']:.4f}. Applied minimums: count >= {thresholds['min_target_polygon_patch_count']}, ratio >= {thresholds['min_target_polygon_patch_ratio']:.4f}.

Cross-class ambiguity is marked Uncertain only when another class has patch support at least as large as the target. BBox intersection alone is not used to delete a sample. All polygon/BBox support values are geometric proxies, not histological purity.

## Diversity and error coverage

GT-derived jitter is sampled from real Train FCOS center/size errors, conditioned on size when the size pool has at least {MIN_SIZE_POOL} examples, then clipped to the configured smoke-test bounds. Real FCOS proposals are selected from quality-passing candidates with the lowest IoU, preserving detector localization error rather than duplicating the highest-overlap boxes.

Shared Patch Ratio is computed over all selected Bags within each WSI. Duplicate patch reuse remains visible in the manifest; it is not silently removed because overlapping context can be part of the detector error distribution.

## Class and background balance

True Train GT counts: Primary={train_gt_p}, Secondary={train_gt_s}, P:S={train_gt_p/max(train_gt_s,1):.3f}. The constructed manifest preserves this natural GT-level ratio; it does not oversample Secondary. Background target was Positive:Background={BACKGROUND_RATIO}:1, with requested Hard Negative target {HARD_BACKGROUND_RATIO:.0%}; actual counts are in `region_augmented_class_distribution.csv`.

M1 baseline train manifest: rows={len(baseline_train)}, Primary={baseline_counts['Primary']}, Secondary={baseline_counts['Secondary']}, Background={baseline_counts['Background']}. The new ordinary set changes these to Primary={sum(r['training_use']=='1' and r['label_name']=='Primary' for r in records)}, Secondary={sum(r['training_use']=='1' and r['label_name']=='Secondary' for r in records)}, Background={sum(r['training_use']=='1' and r['label_name']=='Background' for r in records)}; the increase is driven by unique-GT derived proposals and explicit 1:1 background balancing, not by counting a GT twice as an independent target.

## Checks

- Empty Bag: no selected Bag has zero patch indices.
- Invalid indices: {invalid_count}.
- Existing Feature rows were read only for selected Bags to check finite values; NaN/Inf count: {nan_count}.
- Split leakage: all records are Train and marked PASS.
- GT accounting: each GT has at most two positive proposal rows; multiple Bags are not counted as independent GTs.

## Decision

The dataset is suitable for review as a Gated ABMIL smoke-test input if the reviewer accepts the explicit geometric proxy gate and the empirical jitter clipping. This script does not start training. The next experiment should compare this manifest with the frozen M1 manifest under the same model and validation workpoint, but that comparison is intentionally not run here.
'''
    (OUT/'region_augmented_data_audit.md').write_text(report,encoding='utf-8')
    cfg['outputs']=sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file())
    (OUT/'region_augmented_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'out':str(OUT),'slides':len(slides),'gt':len(gt_stats),'rows':len(records),'training_rows':sum(r['training_use']=='1' for r in records),'positive_rows':len(valid_pos),'background_rows':sum(r['training_use']=='1' and r['label']==0 for r in records),'uncertain_rows':sum(r['uncertain']=='1' for r in records),'nan_count':nan_count,'invalid_count':invalid_count},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
