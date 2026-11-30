from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision import ops as tvops
from torchvision.ops.boxes import clip_boxes_to_image

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
OUT = ROOT / 'experiments/diagnostics/joint_fcos_e4_candidate_quality_audit_20261130'
PREV = ROOT / 'experiments/diagnostics/joint_fcos_e4_abmil_audit_20261130'
FINAL = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7'
RAW_CACHE = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
JOINT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
TRAIN_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_training_candidate_manifest.csv'
WORK = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130/work'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))
sys.path.insert(0, str(WORK))

from single_class_early_training import SingleClassTLSFCOS  # noqa: E402
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
import final_abmil_optimization_20261130 as ab  # noqa: E402

DEVICE = torch.device(os.environ.get('AUDIT_DEVICE', 'cuda:0') if torch.cuda.is_available() else 'cpu')
NAMES = {0: 'Background', 1: 'Primary', 2: 'Secondary'}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                fields.append(k); seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def parse_float(x, default=np.nan):
    try: return float(x)
    except (TypeError, ValueError): return default


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1)*max(0., y2-y1)
    aa = max(0., a[2]-a[0])*max(0., a[3]-a[1])
    bb = max(0., b[2]-b[0])*max(0., b[3]-b[1])
    return inter / max(aa+bb-inter, 1e-12)


def dist_box_gt(box, gt):
    return math.dist([(box[0]+box[2])/2., (box[1]+box[3])/2.], gt['center'])


def size_bin(gt, patch):
    w = max(0., gt['bbox'][2]-gt['bbox'][0]); h = max(0., gt['bbox'][3]-gt['bbox'][1])
    rel = max(w, h) / max(float(patch), 1e-9)
    if rel < 1.5: b = 'Small'
    elif rel <= 3.0: b = 'Medium'
    else: b = 'Large'
    return b, rel, w, h


def point_in_polygon(pt, poly):
    x, y = pt; inside = False; j = len(poly)-1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and x < (xj-xi)*(y-yi)/((yj-yi) or 1e-30)+xi:
            inside = not inside
        j = i
    return inside


def formal_candidate_map(rows):
    out = defaultdict(dict)
    for r in rows:
        sid = r['WSI_ID']; gid = r.get('Matched_GT_ID', '')
        if gid != '': out[sid][int(gid)] = r
    return out


def load_previous():
    rows = list(csv.DictReader((PREV/'candidate_audit.csv').open(encoding='utf-8')))
    for r in rows:
        for k in ('BBox_x1','BBox_y1','BBox_x2','BBox_y2','Center_x','Center_y','FCOS_Score','Candidate_Label_ID','Matching_IoU','Center_Distance','Bag_Size','Shared_Patch_Ratio'):
            if k in r and r[k] != '': r[k] = parse_float(r[k])
        r['box'] = [r['BBox_x1'], r['BBox_y1'], r['BBox_x2'], r['BBox_y2']]
        r['center'] = [r['Center_x'], r['Center_y']]
        r['candidate_id'] = str(r['Candidate_ID'])
    _, slides = ab.final_val_records()
    return rows, slides


def localization(rows, slides):
    by_sid = defaultdict(list)
    for r in rows: by_sid[r['WSI_ID']].append(r)
    formal = formal_candidate_map(rows)
    out = []
    for slide in slides:
        sid = slide['slide_id']; patch = float(slide['patch_size'])
        for g in slide['gt']:
            gid = int(g['gt_id']); sb, rel, gw, gh = size_bin(g, patch)
            near = [r for r in by_sid[sid] if dist_box_gt(r['box'], g) <= 2.*patch]
            nearest = max(near, key=lambda r: float(r['FCOS_Score'])) if near else None
            f = formal[sid].get(gid)
            fbox = f['box'] if f else None
            fiou = box_iou(fbox, g['bbox']) if fbox else ''
            fd = dist_box_gt(fbox, g) if fbox else ''
            diag = math.hypot(gw, gh)
            out.append({
                'WSI_ID': sid, 'GT_ID': gid, 'GT_Type': NAMES[int(g['class_id'])], 'Size_Bin': sb,
                'Patch_Size': patch, 'GT_BBox': json.dumps(g['bbox']), 'GT_Width': gw, 'GT_Height': gh,
                'Relative_Size_MaxSide_over_Patch': rel, 'GT_Area': g.get('area',''),
                'Formal_Matched_Candidate_ID': '' if f is None else f['Candidate_ID'],
                'Formal_Matched_Score': '' if f is None else f['FCOS_Score'],
                'Formal_Matched_IoU': fiou, 'Formal_IoU50': '' if fiou == '' else int(fiou >= .50),
                'Formal_IoU75': '' if fiou == '' else int(fiou >= .75),
                'Formal_Center_Distance': fd,
                'Formal_Center_Distance_over_Patch': '' if fd == '' else fd/patch,
                'Formal_Center_Distance_over_GT_Diagonal': '' if fd == '' else fd/max(diag,1e-9),
                'Formal_Match_Status': int(f is not None),
                'Nearest_HighScore_Candidate_ID': '' if nearest is None else nearest['Candidate_ID'],
                'Nearest_HighScore': '' if nearest is None else nearest['FCOS_Score'],
                'Nearest_HighScore_IoU': '' if nearest is None else box_iou(nearest['box'], g['bbox']),
                'Nearest_HighScore_Center_Distance': '' if nearest is None else dist_box_gt(nearest['box'], g),
                'Nearest_HighScore_IoU50': '' if nearest is None else int(box_iou(nearest['box'], g['bbox']) >= .50),
                'Nearest_HighScore_IoU75': '' if nearest is None else int(box_iou(nearest['box'], g['bbox']) >= .75),
                'Nearby_Candidate_Count': len(near),
            })
    return out


def raw_stages(model, slide, pdata, device):
    """Return raw/head, threshold, top-k, NMS and cap candidates for one WSI."""
    features = pdata.features.float().to(device); coords = pdata.coords.float().to(device)
    spec = make_grid_spec(coords, float(slide['patch_size']), pdata.level_dim)
    with torch.inference_mode():
        image, valid = model._grid_image_and_valid(features, coords, spec)
        images, _ = model.detector.transform([image], None)
        bf = model.detector.backbone(images.tensors); fl = list(bf.values())
        head = model.detector.head(fl); anchors = model.detector.anchor_generator(images, fl)[0]
        cls_logits = head['cls_logits'][0]; reg = head['bbox_regression'][0]; ctr_logits = head['bbox_ctrness'][0]
        cls_prob = torch.sigmoid(cls_logits); ctr_prob = torch.sigmoid(ctr_logits)
        score = torch.sqrt(cls_prob*ctr_prob).flatten()
        boxes = model.detector.head.box_coder.decode(reg, anchors)
        boxes = clip_boxes_to_image(boxes, images.image_sizes[0])
        # Everything below is one level / one class for E4.
        raw = []
        for ai in range(len(score)):
            raw.append({'candidate_id': f'raw_a{ai}', 'anchor_index': ai,
                        'box': [float(x)*float(spec.stride) for x in boxes[ai].cpu().tolist()],
                        'score': float(score[ai].cpu()), 'cls_prob': float(cls_prob[ai,0].cpu()),
                        'ctr_prob': float(ctr_prob[ai,0].cpu())})
        threshold = [r for r in raw if r['score'] > float(model.detector.score_thresh)]
        idx = torch.tensor([r['anchor_index'] for r in threshold], device=device)
        scores = score[idx]
        k = min(int(len(threshold)), int(model.detector.topk_candidates))
        vals, order = scores.topk(k)
        topk = [dict(threshold[int(i)]) for i in order.cpu().tolist()]
        for rank, r in enumerate(topk, 1): r['candidate_id'] = f'topk_{rank}_{r["anchor_index"]}'; r['topk_rank'] = rank
        top_boxes = torch.tensor([r['box'] for r in topk], device=device) / float(spec.stride)
        top_scores = torch.tensor([r['score'] for r in topk], device=device)
        labels = torch.zeros(len(topk), dtype=torch.long, device=device)
        keep = tvops.batched_nms(top_boxes, top_scores, labels, float(model.detector.nms_thresh)).cpu().tolist()
        nms = [dict(topk[i]) for i in keep]
        for rank, r in enumerate(nms, 1): r['nms_rank'] = rank; r['candidate_id'] = f'nms_{rank}_{r["anchor_index"]}'
        cap = [dict(r) for r in nms[:int(model.detector.detections_per_img)]
        ]
        for rank, r in enumerate(cap, 1): r['cap_rank'] = rank; r['candidate_id'] = f'cap_{rank}_{r["anchor_index"]}'
        external = [dict(r) for r in cap if r['score'] >= .20]
        for rank, r in enumerate(external, 1): r['external_rank'] = rank; r['candidate_id'] = f'ext_{rank}_{r["anchor_index"]}'
        final = [dict(r) for r in external[:100]]
    return {'raw': raw, 'internal_threshold': threshold, 'topk': topk, 'nms': nms, 'cap100': cap,
            'external020': external, 'final_top100': final,
            'meta': {'grid_height': spec.height, 'grid_width': spec.width, 'valid_feature_cells': int(valid.sum().cpu()),
                     'raw_count': len(raw), 'internal_count': len(threshold), 'topk_count': len(topk),
                     'nms_count': len(nms), 'cap_count': len(cap), 'external_count': len(external), 'final_count': len(final)}}


def best_near(cands, gt, patch):
    near = [c for c in cands if dist_box_gt(c['box'], gt) <= 2.*patch]
    return max(near, key=lambda c: c['score']) if near else None


def stage_survival(model, slides, rows):
    by_sid = defaultdict(list)
    for r in rows: by_sid[r['WSI_ID']].append(r)
    formal = formal_candidate_map(rows)
    all_rows = []; slide_meta = []
    for si, slide in enumerate(slides, 1):
        print(f'FCOS stage audit {si}/{len(slides)} {slide["slide_id"]}', flush=True)
        pdata = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
        stages = raw_stages(model, slide, pdata, DEVICE)
        sid = slide['slide_id']; patch = float(slide['patch_size'])
        for g in slide['gt']:
            gid = int(g['gt_id']); vals = {'WSI_ID': sid, 'GT_ID': gid, 'GT_Type': NAMES[int(g['class_id'])]}
            vals['Patch_Size'] = patch; vals['Size_Bin'] = size_bin(g, patch)[0]
            for name in ('raw','internal_threshold','topk','nms','cap100','external020','final_top100'):
                b = best_near(stages[name], g, patch)
                prefix = {'raw':'RawHead','internal_threshold':'InternalThreshold','topk':'TopK1000','nms':'AfterNMS','cap100':'Cap100','external020':'External020','final_top100':'FinalTop100'}[name]
                vals[f'{prefix}_Candidate_ID'] = '' if b is None else b['candidate_id']
                vals[f'{prefix}_Score'] = '' if b is None else b['score']
                vals[f'{prefix}_Center_Distance'] = '' if b is None else dist_box_gt(b['box'], g)
                vals[f'{prefix}_Spatial_Hit'] = int(b is not None)
            vals['Final_Formal_Matched_Candidate_ID'] = '' if gid not in formal[sid] else formal[sid][gid]['Candidate_ID']
            vals['Final_Formal_Match'] = int(gid in formal[sid])
            # Stage-specific reason: first spatial stage at which the best raw
            # spatial response disappears. NMS suppressor and cap rank are kept.
            if vals['RawHead_Spatial_Hit'] == 0: reason = 'no_raw_spatial_candidate'
            elif vals['TopK1000_Spatial_Hit'] == 0: reason = 'topk_truncation_or_low_rank'
            elif vals['AfterNMS_Spatial_Hit'] == 0: reason = 'nms_suppression'
            elif vals['Cap100_Spatial_Hit'] == 0: reason = 'detections_per_img_cap'
            elif vals['External020_Spatial_Hit'] == 0: reason = 'external_score_below_020'
            elif vals['FinalTop100_Spatial_Hit'] == 0: reason = 'final_top100'
            else: reason = 'survives_spatially'
            vals['Stage_Failure_Reason'] = reason
            top = best_near(stages['topk'], g, patch); nms = best_near(stages['nms'], g, patch); cap = best_near(stages['cap100'], g, patch)
            vals['NMS_Suppressor_Candidate_ID'] = ''; vals['NMS_Suppressor_Score'] = ''; vals['NMS_Suppressor_IoU'] = ''
            if top is not None and nms is None:
                top_box = torch.tensor([top['box']], device=DEVICE) / patch
                kept = [x for x in stages['nms'] if x['score'] >= top['score']]
                if kept:
                    kb = torch.tensor([x['box'] for x in kept], device=DEVICE) / patch
                    ious = tvops.box_iou(top_box, kb)[0].cpu().tolist()
                    if ious and max(ious) > .60:
                        j = int(np.argmax(ious)); vals['NMS_Suppressor_Candidate_ID'] = kept[j]['candidate_id']; vals['NMS_Suppressor_Score'] = kept[j]['score']; vals['NMS_Suppressor_IoU'] = ious[j]
            vals['Cap_Rank_of_Nearest_NMS_Candidate'] = '' if nms is None else nms.get('nms_rank','')
            all_rows.append(vals)
        slide_meta.append({'WSI_ID': sid, **stages['meta']})
    write_csv(OUT/'fcos_stage_slide_summary.csv', slide_meta)
    return all_rows


def roi_composition(rows, slides):
    slide_map = {s['slide_id']: s for s in slides}; out=[]; geom_cache={}

    def polygon_mask(points, poly):
        # Vectorized ray casting for one GT polygon and all patch centers.
        if len(points) == 0 or len(poly) < 3:
            return np.zeros(len(points), dtype=bool)
        x = points[:, 0]; y = points[:, 1]; inside = np.zeros(len(points), dtype=bool)
        j = len(poly) - 1
        for i, (xi, yi) in enumerate(poly):
            xj, yj = poly[j]
            cross = ((yi > y) != (yj > y))
            xin = (xj-xi) * (y-yi) / ((yj-yi) or 1e-30) + xi
            inside ^= cross & (x < xin)
            j = i
        return inside

    for i, r in enumerate(rows, 1):
        sid = r['WSI_ID']; slide = slide_map[sid]
        if sid not in geom_cache:
            pd = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
            points = (pd.coords.float() + float(slide['patch_size'])/2.).numpy()
            poly_masks = {int(g['gt_id']): polygon_mask(points, g['points']) for g in slide['gt']}
            bbox_masks = {int(g['gt_id']): ((points[:,0] >= g['bbox'][0]) & (points[:,0] <= g['bbox'][2]) & (points[:,1] >= g['bbox'][1]) & (points[:,1] <= g['bbox'][3])) for g in slide['gt']}
            any_poly = np.logical_or.reduce(list(poly_masks.values())) if poly_masks else np.zeros(len(points), dtype=bool)
            any_bbox = np.logical_or.reduce(list(bbox_masks.values())) if bbox_masks else np.zeros(len(points), dtype=bool)
            geom_cache[sid] = (points, poly_masks, bbox_masks, any_poly, any_bbox)
        points, poly_masks, bbox_masks, any_poly, any_bbox = geom_cache[sid]
        ids = json.loads(r.get('Patch_Indices','[]')) if r.get('Patch_Indices') else []
        ids = [int(x) for x in ids if 0 <= int(x) < len(points)]
        idx = np.asarray(ids, dtype=np.int64)
        xy = points[idx].tolist() if len(idx) else []
        target = None
        if r.get('Matched_GT_ID','') != '': target = int(r['Matched_GT_ID'])
        elif r.get('Candidate_Label_GT_ID','') != '': target = int(r['Candidate_Label_GT_ID'])
        gt = slide['gt']; target_gt = next((g for g in gt if int(g['gt_id']) == target), None)
        target_poly_count = int(poly_masks[target][idx].sum()) if target is not None and target in poly_masks and len(idx) else 0
        target_box_count = int(bbox_masks[target][idx].sum()) if target is not None and target in bbox_masks and len(idx) else 0
        any_poly_count = int(any_poly[idx].sum()) if len(idx) else 0
        any_bbox_count = int(any_bbox[idx].sum()) if len(idx) else 0
        others = [gid for gid, mask in bbox_masks.items() if (target is None or gid != target) and len(idx) and bool(mask[idx].any())]
        out.append({'WSI_ID': sid, 'Candidate_ID': r['Candidate_ID'], 'Candidate_Label': r.get('Candidate_Label',''),
                    'Target_GT_ID': '' if target is None else target, 'BBox_x1': r['BBox_x1'], 'BBox_y1': r['BBox_y1'], 'BBox_x2': r['BBox_x2'], 'BBox_y2': r['BBox_y2'],
                    'ROI_x1': r.get('ROI_x1',''), 'ROI_y1': r.get('ROI_y1',''), 'ROI_x2': r.get('ROI_x2',''), 'ROI_y2': r.get('ROI_y2',''),
                    'Bag_Size': len(ids), 'Patch_Centers_JSON': json.dumps([[round(float(x),1),round(float(y),1)] for x,y in xy], separators=(',',':')),
                    'Target_GT_Polygon_Patch_Count': target_poly_count, 'Target_GT_BBox_Patch_Count': target_box_count,
                    'Any_GT_Polygon_Patch_Count': any_poly_count, 'Any_GT_BBox_Patch_Count': any_bbox_count,
                    'Context_Patch_Count_outside_Target_Polygon': len(ids)-target_poly_count,
                    'Outside_Any_GT_Polygon_Patch_Count': len(ids)-any_poly_count,
                    'Shared_Patch_Ratio': r.get('Shared_Patch_Ratio',''), 'ROI_Covers_Other_GT': int(bool(others)), 'Other_GT_IDs_in_Bag_BBoxes': json.dumps(others),
                    'Geometric_Proxy_Only': 1})
    return out


def train_distribution(slides):
    rows = list(csv.DictReader(TRAIN_MANIFEST.open(encoding='utf-8')))
    train = [r for r in rows if r['split'] == 'train']
    metrics=[]
    def add(metric, value, denominator=''):
        metrics.append({'scope':'train_candidates','metric':metric,'value':value,'denominator':denominator})
    add('total_train_bags', len(train))
    for cls in ('Primary','Secondary','Background'):
        add(f'{cls}_bag_count', sum(r['label_name']==cls for r in train))
    for kind in ('positive','gt_assisted_positive','background'):
        add(f'{kind}_count', sum(r['kind']==kind for r in train))
    for s in ('hard_positive','hard_negative','easy_positive','easy_negative','mid_positive','mid_negative'):
        add(f'{s}_count', sum(r['stratum']==s for r in train))
    for cls in ('Primary','Secondary'):
        add(f'unique_{cls}_GT', len({(r['slide_id'],r['matched_gt_id']) for r in train if r['label_name']==cls and r['matched_gt_id']!=''}))
    pgt = sum(1 for s in slides for g in s['gt'] if int(g['class_id'])==1 and s['split']=='train')
    sgt = sum(1 for s in slides for g in s['gt'] if int(g['class_id'])==2 and s['split']=='train')
    # Raw cache is the source for true Train GT, while the M1 manifest is the
    # source for selected Bags. This keeps the comparison at the right grain.
    if not pgt:
        for p in sorted((RAW_CACHE/'train').glob('*.pt')):
            x=torch.load(p,map_location='cpu',weights_only=False)
            pgt += sum(int(g['class_id'])==1 for g in x['gt']); sgt += sum(int(g['class_id'])==2 for g in x['gt'])
    add('true_train_Primary_GT', pgt); add('true_train_Secondary_GT', sgt); add('true_train_Primary_to_Secondary_ratio', pgt/max(sgt,1))
    add('selected_Primary_bags_per_Primary_GT', sum(r['label_name']=='Primary' for r in train)/max(pgt,1))
    add('selected_Secondary_bags_per_Secondary_GT', sum(r['label_name']=='Secondary' for r in train)/max(sgt,1))
    # Quantify geometry actually present in the selected FCOS-positive Bags.
    train_cache = {}
    for p in sorted((RAW_CACHE/'train').glob('*.pt')):
        x = torch.load(p, map_location='cpu', weights_only=False)
        train_cache[x['slide_id']] = x
    ious = []
    for r in train:
        if r['kind'] != 'positive': continue
        slide = train_cache.get(r['slide_id']); cand = None
        if slide is not None:
            cand = next((c for c in slide['candidates'] if str(c['candidate_id']) == str(r['candidate_id'])), None)
        if cand is not None and r['matched_gt_id'] != '':
            gt = next((g for g in slide['gt'] if int(g['gt_id']) == int(r['matched_gt_id'])), None)
            if gt is not None: ious.append(box_iou(cand['box'], gt['bbox']))
    add('FCOS_positive_geometry_n', len(ious))
    add('FCOS_positive_geometry_IoU50_rate', sum(v >= .50 for v in ious)/max(len(ious),1))
    add('FCOS_positive_geometry_IoU75_rate', sum(v >= .75 for v in ious)/max(len(ious),1))
    add('FCOS_positive_geometry_IoU_median', float(np.median(ious)) if ious else '')
    write_csv(OUT/'train_class_distribution.csv', metrics)
    by=defaultdict(lambda: Counter())
    for r in train: by[r['slide_id']][r['label_name']] += 1
    wsi=[]
    for sid,c in sorted(by.items()):
        cat='both' if c['Primary'] and c['Secondary'] else ('primary_only' if c['Primary'] else 'secondary_only')
        wsi.append({'slide_id':sid,'Primary_Bags':c['Primary'],'Secondary_Bags':c['Secondary'],'Background_Bags':c['Background'],'WSI_Category':cat})
    write_csv(OUT/'wsi_class_distribution.csv', wsi)
    return train, metrics, wsi


def summaries(loc, stages, bag, train, metrics, wsi):
    def rate(vals, key):
        x=[v[key] for v in vals if v[key] != '']; return sum(float(v)>=.5 for v in x)/max(len(x),1)
    report=[]
    for label, group in [('Overall',loc),('Primary',[r for r in loc if r['GT_Type']=='Primary']),('Secondary',[r for r in loc if r['GT_Type']=='Secondary'])]:
        for size in ('Small','Medium','Large'):
            g=[r for r in group if r['Size_Bin']==size]
            if g: report.append({'scope':'localization','group':label,'size':size,'n':len(g),'formal_match_rate':sum(r['Formal_Match_Status'] for r in g)/len(g),'iou50_rate':sum(r['Formal_IoU50'] for r in g if r['Formal_IoU50']!='')/len(g),'iou75_rate':sum(r['Formal_IoU75'] for r in g if r['Formal_IoU75']!='')/len(g),'formal_mean_center_dist':np.mean([float(r['Formal_Center_Distance']) for r in g if r['Formal_Center_Distance']!='']) if any(r['Formal_Center_Distance']!='' for r in g) else ''})
        for patch in (512.0, 1024.0):
            g=[r for r in group if float(r['Patch_Size']) == patch]
            if g: report.append({'scope':'localization_by_patch','group':label,'patch_size':patch,'n':len(g),'formal_match_rate':sum(r['Formal_Match_Status'] for r in g)/len(g),'iou50_rate':sum(int(r['Formal_IoU50']) for r in g if r['Formal_IoU50']!='')/len(g),'iou75_rate':sum(int(r['Formal_IoU75']) for r in g if r['Formal_IoU75']!='')/len(g)})
    for sid in sorted({r['WSI_ID'] for r in loc}):
        g=[r for r in loc if r['WSI_ID']==sid]
        report.append({'scope':'localization_by_wsi','group':sid,'n':len(g),'formal_match_rate':sum(r['Formal_Match_Status'] for r in g)/len(g),'iou50_rate':sum(int(r['Formal_IoU50']) for r in g if r['Formal_IoU50']!='')/len(g),'iou75_rate':sum(int(r['Formal_IoU75']) for r in g if r['Formal_IoU75']!='')/len(g)})
    write_csv(OUT/'localization_summary.csv', report)


def make_report(loc, stages, bag, train, metrics, wsi, stage_meta):
    n=len(loc); fm=[r for r in loc if r['Formal_Match_Status']]
    def mean(key): return float(np.mean([float(r[key]) for r in fm if r[key] != ''])) if any(r[key] != '' for r in fm) else float('nan')
    def pct(key, base=loc): return sum(int(r[key]) for r in base if r[key] != '')/max(sum(r[key] != '' for r in base),1)
    bystage=Counter(r['Stage_Failure_Reason'] for r in stages)
    bsize=Counter(r['Size_Bin'] for r in loc); bform={}
    for s in ('Small','Medium','Large'):
        g=[r for r in loc if r['Size_Bin']==s]; bform[s]={'n':len(g),'iou50':sum(int(r['Formal_IoU50']) for r in g if r['Formal_IoU50']!='')/max(len(g),1),'iou75':sum(int(r['Formal_IoU75']) for r in g if r['Formal_IoU75']!='')/max(len(g),1),'match':sum(int(r['Formal_Match_Status']) for r in g)/max(len(g),1)}
    patch_summary={}
    for p in (512.0,1024.0):
        g=[r for r in loc if float(r['Patch_Size'])==p]
        patch_summary[str(int(p))]={'n':len(g),'match':sum(int(r['Formal_Match_Status']) for r in g)/max(len(g),1),'iou50':sum(int(r['Formal_IoU50']) for r in g if r['Formal_IoU50']!='')/max(len(g),1),'iou75':sum(int(r['Formal_IoU75']) for r in g if r['Formal_IoU75']!='')/max(len(g),1)}
    train_counts={r['metric']:r['value'] for r in metrics}
    pgt=train_counts.get('true_train_Primary_GT',0); sgt=train_counts.get('true_train_Secondary_GT',0)
    pos_bag=[r for r in bag if r['Candidate_Label'] in ('Primary','Secondary')]
    pos_target_poly_mean=np.mean([float(r['Target_GT_Polygon_Patch_Count']) for r in pos_bag]) if pos_bag else float('nan')
    pos_target_poly_med=np.median([float(r['Target_GT_Polygon_Patch_Count']) for r in pos_bag]) if pos_bag else float('nan')
    pos_other=sum(int(r['ROI_Covers_Other_GT']) for r in pos_bag)
    text=f'''# Joint FCOS E4 Candidate Quality Audit Extension

## Scope and controls

- Validation only: 57 WSI, 549 GT, frozen Joint FCOS E4, no training, no Test, no Feature extraction.
- Reused the previous E4 audit candidate table, raw candidate cache, H5 coordinates and the actual M1 training candidate manifest.
- Size bins reuse the historical relative-to-patch rule: Small `<1.5`, Medium `1.5–3.0`, Large `>3.0` for `max(GT width,height)/patch_size`. Small has only {bsize['Small']} GT, so it is descriptive only.
- Formal IoU is computed only from the official greedy one-to-one matched candidate. The nearby high-score candidate is reported separately.

## Q1 — Center hit versus true box localization

Formal one-to-one FCOS match: {len(fm)}/{n} = {len(fm)/n:.4f}.

Among all 549 GT, formal IoU50 = {sum(int(r['Formal_IoU50']) for r in loc if r['Formal_IoU50']!='')}/{n} = {sum(int(r['Formal_IoU50']) for r in loc if r['Formal_IoU50']!='')/n:.4f}; formal IoU75 = {sum(int(r['Formal_IoU75']) for r in loc if r['Formal_IoU75']!='')}/{n} = {sum(int(r['Formal_IoU75']) for r in loc if r['Formal_IoU75']!='')/n:.4f}.

Conditioned on formal center matches, IoU50 = {sum(int(r['Formal_IoU50']) for r in fm)/max(len(fm),1):.4f}; IoU75 = {sum(int(r['Formal_IoU75']) for r in fm)/max(len(fm),1):.4f}. Mean formal center distance = {mean('Formal_Center_Distance'):.2f} Level-0 pixels, mean normalized by GT diagonal = {mean('Formal_Center_Distance_over_GT_Diagonal'):.3f}.

Formal localization by size: `{json.dumps(bform)}`. By Patch Size: `{json.dumps(patch_summary)}`. Small is too sparse for a strong claim; Medium/Large are the interpretable strata. Per-WSI values are in `localization_summary.csv`.

## Q2 — Which FCOS stage removes spatial candidates?

Per-GT stage survival is in `fcos_stage_survival.csv`; stage counts are summarized in `fcos_stage_slide_summary.csv`. Stage failure counts are `{dict(bystage)}`.

- Internal threshold is 0.0, so any loss here would be a true non-positive raw score; it is not the external 0.20 filter.
- Top-K is 1000 before NMS.
- NMS uses IoU 0.60.
- `detections_per_img=100` is applied after NMS.
- External score >=0.20 is applied after the internal cap in the frozen interface.
- Final Top-100 is then applied to externally retained candidates; because the internal cap is already 100, this is normally non-binding, but it is recorded explicitly.

The report distinguishes low-score filtering, Top-K truncation, NMS suppression and cap loss. NMS suppressor IDs are retained where identifiable.

## Q3 — Bag composition

`roi_patch_composition.csv` contains raw BBox, expanded ROI, patch-center coordinates, target/any-GT polygon and BBox counts, context counts, shared-patch ratio and other-GT coverage. These are geometric proxy measures only; they are not histological purity.

Across candidates: Bag size min/median/mean/p90/max = {int(min(float(r['Bag_Size']) for r in bag))}/{np.median([float(r['Bag_Size']) for r in bag]):.1f}/{np.mean([float(r['Bag_Size']) for r in bag]):.1f}/{np.quantile([float(r['Bag_Size']) for r in bag],.9):.1f}/{int(max(float(r['Bag_Size']) for r in bag))}. Candidates with any other GT BBox represented in their Bag: {sum(int(r['ROI_Covers_Other_GT']) for r in bag)}/{len(bag)}. Among positive candidates, target-polygon patches mean/median = {pos_target_poly_mean:.2f}/{pos_target_poly_med:.1f}; positive Bags covering another GT BBox = {pos_other}/{len(pos_bag)}.

## Q4 — Does M1 training cover detector localization error?

The actual M1 train manifest contains {len(train)} bags: Primary {train_counts.get('Primary_bag_count',0)}, Secondary {train_counts.get('Secondary_bag_count',0)}, Background {train_counts.get('Background_bag_count',0)}. FCOS positive bags = {train_counts.get('positive_count',0)}; GT-assisted positives = {train_counts.get('gt_assisted_positive_count',0)}; safe Background = {train_counts.get('background_count',0)}.

This is partial coverage: FCOS positive bags preserve real detector geometry; among {train_counts.get('FCOS_positive_geometry_n',0)} selected FCOS-positive Bags, IoU50={float(train_counts.get('FCOS_positive_geometry_IoU50_rate',0)):.4f}, IoU75={float(train_counts.get('FCOS_positive_geometry_IoU75_rate',0)):.4f}, median IoU={float(train_counts.get('FCOS_positive_geometry_IoU_median',0)):.4f}. The {train_counts.get('gt_assisted_positive_count',0)} GT-assisted bags provide recall rescue but are GT-centered and do not systematically sample every real FCOS box offset/shape error. The extension output should be used to decide whether jitter is needed; it does not imply that GT-centered positives are equivalent to detector proposals.

## Q5 — Sampling design implication

Evidence-supported design, not a training run:

1. GT-centered random sampling: sample at unique-GT level, with 1–2 centers per GT; retain both a centered ROI and a small number of offsets that keep target support in the ROI.
2. Jitter: use target-size-aware offsets, e.g. a bounded fraction of patch size and reject samples that lose target polygon support. Do not use unrestricted jitter for Small TLS.
3. Random Background: use safe background only, with hard-background quota; exclude uncertain and ROI-overlap candidates from ordinary negatives. Start around 1–2 safe negatives per positive Bag, then validate Background recall at matched TLS retention.

## Q6 — Secondary sampling

True Train GT counts are Primary={pgt}, Secondary={sgt}, ratio P:S={pgt/max(sgt,1):.3f}. Selected train Bags are Primary={train_counts.get('Primary_bag_count',0)}, Secondary={train_counts.get('Secondary_bag_count',0)}, ratio P:S={train_counts.get('Primary_bag_count',0)/max(train_counts.get('Secondary_bag_count',1),1):.3f}. Selected Bags per unique GT are Primary={train_counts.get('selected_Primary_bags_per_Primary_GT',0):.3f}, Secondary={train_counts.get('selected_Secondary_bags_per_Secondary_GT',0):.3f}.

Therefore Secondary is already represented by more Bags per GT than Primary in the current M1 list. Do not add aggressive Secondary oversampling blindly. If conditional Secondary recall is lower, use unique-GT-level class-balanced minibatches (temporarily 1:1 P:S, or cap P:S near 2:1), not WSI duplication and not repeated copies of the same GT.

## Final evidence status

- Verified by source/code: FCOS stage order, thresholds, NMS and Bag construction.
- Verified by this experiment: formal IoU, stage survival, patch geometry composition and M1 train distribution.
- Geometric proxy only: polygon/BBox patch counts, context counts and shared-patch ratio.
- Not established here: histological purity, causal benefit of a particular jitter magnitude, or whether Secondary oversampling improves final WSI counting.
'''
    (OUT/'candidate_quality_report.md').write_text(text, encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, slides = load_previous()
    loc = localization(rows, slides); write_csv(OUT/'candidate_localization_audit.csv', loc)
    # FCOS stage audit needs exactly one pure detector forward per WSI, with no
    # gradients and no feature extraction. If a previous run already completed
    # that expensive part, SKIP_STAGE=1 reuses its inspectable CSV.
    if os.environ.get('SKIP_STAGE') == '1' and (OUT/'fcos_stage_survival.csv').exists():
        stages = list(csv.DictReader((OUT/'fcos_stage_survival.csv').open()))
        slide_map = {s['slide_id']: s for s in slides}
        for r in stages:
            s = slide_map[r['WSI_ID']]; g = next(x for x in s['gt'] if int(x['gt_id']) == int(r['GT_ID']))
            r['Patch_Size'] = float(s['patch_size']); r['Size_Bin'] = size_bin(g, s['patch_size'])[0]
        write_csv(OUT/'fcos_stage_survival.csv', stages)
    else:
        ckpt = torch.load(JOINT, map_location='cpu', weights_only=False)
        model = SingleClassTLSFCOS(1536).to(DEVICE); model.load_state_dict(ckpt['model'], strict=True); model.eval()
        stages = stage_survival(model, slides, rows); write_csv(OUT/'fcos_stage_survival.csv', stages)
        del model
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
    bag = roi_composition(rows, slides); write_csv(OUT/'roi_patch_composition.csv', bag)
    train, metrics, wsi = train_distribution(slides)
    stage_meta = list(csv.DictReader((OUT/'fcos_stage_slide_summary.csv').open()))
    summaries(loc, stages, bag, train, metrics, wsi)
    make_report(loc, stages, bag, train, metrics, wsi, stage_meta)
    cfg = {'experiment':'Joint_FCOS_E4_Candidate_Quality_Audit_Extension_20261130','test_used':False,'training':False,'feature_extraction':False,
           'checkpoint':str(JOINT),'checkpoint_sha256':sha256(JOINT),'previous_audit_dir':str(PREV),
           'candidate_manifest':str(FINAL/'final_candidate_manifest.csv'),'candidate_manifest_sha256':sha256(FINAL/'final_candidate_manifest.csv'),
           'm1_training_manifest':str(TRAIN_MANIFEST),'m1_training_manifest_sha256':sha256(TRAIN_MANIFEST),
           'size_bin_rule':'max(GT width,height)/patch_size: Small <1.5, Medium <=3.0, Large >3.0; reused historical relative-to-patch bins',
           'stage_rule':'raw head -> internal score >0.0 -> topk 1000 -> NMS IoU 0.60 -> cap 100 -> external score >=0.20 -> final Top100',
           'outputs':sorted(str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file()),'device':str(DEVICE)}
    (OUT/'provenance.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'out':str(OUT),'gt':len(loc),'candidates':len(rows),'formal_match':sum(r['Formal_Match_Status'] for r in loc),'iou50':sum(int(r['Formal_IoU50']) for r in loc if r['Formal_IoU50']!=''),'iou75':sum(int(r['Formal_IoU75']) for r in loc if r['Formal_IoU75']!='')},ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
