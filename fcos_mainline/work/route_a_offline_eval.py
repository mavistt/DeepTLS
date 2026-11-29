from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import glob
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
PILOT = ROOT / 'experiments/fcos_adapter_repair_v1/center_based_candidate_pilot_20261129'
RESCUE = ROOT / 'experiments/fcos_adapter_repair_v1/center_rescue_head_hard_positive_pilot_20261129'
REPORT = MAINLINE / 'reports/experiments/Route_A_Recall_First_20261129'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_recall_first_20261129'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(MAINLINE / 'work'))
sys.path.insert(0, str(MAINLINE / 'src'))
sys.path.insert(0, str(MAINLINE / 'scripts'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
from center_rescue import CenterRescueHead  # noqa: E402


MODELS = ('E11_FCOS', 'Epoch6_FCOS')
BUDGETS = (25, 50, 100, 200)
THRESHOLDS = (0.01, 0.05, 0.10, 0.20)
NMS_IOU = 0.60
PRE_TOPK = 300
RESCUE_DEDUP = 1956.4


def write_csv(path: Path, rows: list[dict]) -> None:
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


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x1-x0) * max(0., y1-y0)
    aa = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    bb = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return inter / max(aa + bb - inter, 1e-12)


def iou_vector(boxes, gt):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float32)
    a = np.asarray(boxes, dtype=np.float32)
    b = np.asarray(gt, dtype=np.float32)
    x0 = np.maximum(a[:, 0], b[0]); y0 = np.maximum(a[:, 1], b[1])
    x1 = np.minimum(a[:, 2], b[2]); y1 = np.minimum(a[:, 3], b[3])
    inter = np.maximum(0., x1-x0) * np.maximum(0., y1-y0)
    aa = np.maximum(0., a[:, 2]-a[:, 0]) * np.maximum(0., a[:, 3]-a[:, 1])
    bb = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return inter / np.maximum(aa + bb - inter, 1e-12)


def size_group(gt, patch):
    scale = max(gt['box'][2]-gt['box'][0], gt['box'][3]-gt['box'][1]) / max(patch, 1.)
    return 'small' if scale <= 1.5 else ('medium' if scale <= 3.0 else 'large')


def center(c):
    return c.get('center', [(c['roi_box'][0]+c['roi_box'][2])/2., (c['roi_box'][1]+c['roi_box'][3])/2.])


def match(gt, candidates, tolerance):
    used = set(); matched = {}; tp = 0; dup = 0
    ordered = sorted(candidates, key=lambda z: -float(z['score']))
    if gt and ordered:
        gxy = np.asarray([g['center'] for g in gt], dtype=np.float32)
        cxy = np.asarray([center(c) for c in ordered], dtype=np.float32)
        distmat = np.sqrt(((cxy[:, None, :] - gxy[None, :, :]) ** 2).sum(axis=2))
    else:
        distmat = np.empty((len(ordered), len(gt)), dtype=np.float32)
    for cidx, c in enumerate(ordered):
        avail = [(float(distmat[cidx, i]), i) for i in range(len(gt)) if i not in used]
        d, j = min(avail, default=(float('inf'), -1))
        if j >= 0 and d <= tolerance:
            used.add(j); matched[j] = (c, d); tp += 1
        else:
            if gt and float(distmat[cidx].min()) <= tolerance:
                dup += 1
    return {'tp': tp, 'fp': len(candidates)-tp, 'fn': len(gt)-tp, 'duplicates': dup, 'matched': matched}


def fc_candidates(raw, threshold, budget, mode='nms'):
    valid = raw['valid'].astype(bool)
    ids = np.where(valid & (raw['joint'] >= threshold))[0]
    if len(ids) == 0:
        return []
    ids = ids[np.argsort(-raw['joint'][ids], kind='stable')[:PRE_TOPK]]
    if mode == 'nms':
        keep = nms(torch.as_tensor(raw['boxes'][ids], dtype=torch.float32), torch.as_tensor(raw['joint'][ids], dtype=torch.float32), NMS_IOU).cpu().numpy()
        ids = ids[keep]
    elif mode == 'raw_topk':
        pass
    elif mode == 'soft_nms':
        ids = soft_nms_ids(raw['boxes'], raw['joint'], ids, PRE_TOPK)
    ids = ids[:budget]
    out = []
    for rank, i in enumerate(ids):
        box = raw['boxes'][i].astype(float).tolist()
        out.append({'candidate_id': rank, 'raw_id': int(i), 'score': float(raw['joint'][i]), 'center': [(box[0]+box[2])/2., (box[1]+box[3])/2.], 'roi_box': box, 'source': mode})
    return out


def soft_nms_ids(boxes, scores, ids, limit):
    # A finite validation comparison only; keep the computational budget bounded.
    ids = ids[:300]
    work = [{'i': int(i), 's': float(scores[i])} for i in ids]
    chosen = []
    while work and len(chosen) < limit:
        j = max(range(len(work)), key=lambda k: work[k]['s'])
        best = work.pop(j); chosen.append(best['i'])
        b = boxes[best['i']]
        for x in work:
            ov = iou(b, boxes[x['i']])
            if ov > NMS_IOU:
                x['s'] *= (1.0 - ov)
    return np.asarray(chosen, dtype=np.int64)


def build_slide_records():
    with (PILOT / 'candidate_geometry.json').open() as f:
        geometry = json.load(f)
    records = []
    for si, slide in enumerate(geometry):
        sid = slide['slide_id']
        e11_path = sorted(glob.glob(str(PILOT / 'raw_cache' / f'e11__{si:03d}_*.npz')))[0]
        e6_path = sorted(glob.glob(str(PILOT / 'raw_cache' / f'epoch6__{si:03d}_*.npz')))[0]
        e11 = np.load(e11_path, allow_pickle=True)
        e6 = np.load(e6_path, allow_pickle=True)
        records.append({'slide_id': sid, 'patch_size': float(slide['patch_size']), 'gt': slide['gt'], 'raw': {'E11_FCOS': {k: e11[k] for k in e11.files}, 'Epoch6_FCOS': {k: e6[k] for k in e6.files}}})
    return records


def raw_oracle(records):
    rows = []
    for s in records:
        for model in MODELS:
            raw = s['raw'][model]
            valid = raw['valid'].astype(bool)
            boxes = raw['boxes'][valid]
            centers = np.stack([(boxes[:, 0]+boxes[:, 2])/2., (boxes[:, 1]+boxes[:, 3])/2.], axis=1)
            for g in s['gt']:
                ds = np.sqrt(((centers - np.asarray(g['center']))**2).sum(1)) if len(centers) else np.asarray([np.inf])
                ios = iou_vector(boxes, g['box']) if len(boxes) else np.asarray([0.])
                rows.append({'slide_id': s['slide_id'], 'gt_id': g['gt_id'], 'model': model, 'size_group': size_group(g, s['patch_size']), 'class_id': g['class_id'], 'valid_cells': int(valid.sum()), 'oracle_center_hit': int(ds.min() <= 2*s['patch_size']), 'oracle_iou50': int(ios.max() >= .5), 'oracle_iou75': int(ios.max() >= .75), 'best_center_distance': float(ds.min()), 'best_iou': float(ios.max())})
    return rows


def route_metrics(records, candidate_builder):
    rows = []; per_gt = []
    for s in records:
        for model in MODELS:
            for threshold in THRESHOLDS:
                for budget in BUDGETS:
                    modes = ('nms', 'soft_nms') if threshold == 0.05 else ('nms',)
                    for mode in modes:
                        cand = candidate_builder(s, model, threshold, budget, mode)
                        m = match(s['gt'], cand, 2*s['patch_size'])
                        rows.append({'method': model, 'candidate_mode': mode, 'threshold': threshold, 'budget': budget, 'slide_id': s['slide_id'], 'gt': len(s['gt']), 'candidate_count': len(cand), 'tp': m['tp'], 'fp': m['fp'], 'fn': m['fn'], 'duplicates': m['duplicates']})
                        for i, g in enumerate(s['gt']):
                            hit = int(i in m['matched'])
                            per_gt.append({'slide_id': s['slide_id'], 'gt_id': g['gt_id'], 'method': model, 'candidate_mode': mode, 'threshold': threshold, 'budget': budget, 'class_id': g['class_id'], 'size_group': size_group(g, s['patch_size']), 'center_hit': hit, 'best_distance': float(m['matched'][i][1]) if hit else None})
    summary = []
    for key in sorted({(r['method'], r['candidate_mode'], r['threshold'], r['budget']) for r in rows}):
        subset = [r for r in rows if (r['method'], r['candidate_mode'], r['threshold'], r['budget']) == key]
        n = sum(r['gt'] for r in subset); tp = sum(r['tp'] for r in subset); fp = sum(r['fp'] for r in subset); dup = sum(r['duplicates'] for r in subset)
        p = tp/max(tp+fp, 1); rec = tp/max(n, 1); f1 = 2*p*rec/max(p+rec, 1e-12)
        summary.append({'method': key[0], 'candidate_mode': key[1], 'threshold': key[2], 'budget': key[3], 'gt': n, 'tp': tp, 'fp': fp, 'center_recall': rec, 'precision': p, 'f1': f1, 'fp_per_wsi': fp/57., 'duplicate_candidates': dup, 'candidate_per_wsi': sum(r['candidate_count'] for r in subset)/57.})
    return summary, per_gt


def rescue_forward():
    v2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
    ds = build_dataset(v2 / 'manifests/val.csv', ROOT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from run_center_rescue_pilot_20261129 import feature_forward
    out = {}
    for exp in ('A', 'B'):
        payload = torch.load(RESCUE / exp / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
        base = torch.load(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt', map_location='cpu', weights_only=False)
        model = SingleClassTLSFCOS(int(base.get('config', {}).get('input_dim', 1536))).to(device)
        model.load_state_dict(base['model'], strict=False)
        model.center_head = CenterRescueHead(64, 64).to(device)
        model.load_state_dict(payload['model'], strict=True); model.eval()
        slide_out = []
        for idx in range(len(ds)):
            sample = merged_sample(ds[idx]); pd = sample['patch_data']; spec, valid, fmap = feature_forward(model, sample, device, grad=False)
            with torch.inference_mode(): pred = model.center_head(fmap)
            heat = pred['heatmap'][0, 0].sigmoid(); pooled = torch.nn.functional.max_pool2d(heat[None, None], 3, 1, 1)[0, 0]
            keep = (heat >= pooled) & valid.reshape(heat.shape)
            ys, xs = torch.where(keep); scores = heat[ys, xs] if len(xs) else torch.zeros(0, device=heat.device)
            order = torch.argsort(scores, descending=True)
            cand = []
            for j in order.tolist():
                y, x = int(ys[j]), int(xs[j]); off = pred['offset'][0, :, y, x]; wh = pred['wh'][0, :, y, x].clamp_min(.5)
                c = torch.stack((x + off[0], y + off[1])) * float(pd.patch_size_level0)
                if any(torch.linalg.vector_norm(c - torch.as_tensor(q['center'], device=device)) < RESCUE_DEDUP for q in cand): continue
                whp = wh * float(pd.patch_size_level0); box = torch.cat((c-whp/2, c+whp/2)).detach().cpu().tolist()
                cand.append({'candidate_id': len(cand), 'raw_id': j, 'score': float(scores[j]), 'center': c.detach().cpu().tolist(), 'roi_box': box, 'source': f'CenterRescue_{exp}'})
                if len(cand) >= 300: break
            slide_out.append({'slide_id': sample['record'].slide_id, 'patch_size': float(pd.patch_size_level0), 'gt': [{'gt_id': i, 'class_id': int(1), 'box': [float(x) for x in b], 'center': [(float(b[0])+float(b[2]))/2., (float(b[1])+float(b[3]))/2.]} for i,b in enumerate(sample['boxes'].cpu().tolist())], 'candidates': cand})
            del fmap, pred
        out[exp] = slide_out
    return out


def rescue_metrics(rescue):
    rows = []; per_gt = []
    for exp, slides in rescue.items():
        for budget in BUDGETS:
            per = []
            for s in slides:
                cand = s['candidates'][:budget]; m = match(s['gt'], cand, 2*s['patch_size']); per.append((s,m))
                for i,g in enumerate(s['gt']): per_gt.append({'method': f'CenterRescue_{exp}', 'budget': budget, 'slide_id': s['slide_id'], 'gt_id': g['gt_id'], 'class_id': g['class_id'], 'center_hit': int(i in m['matched'])})
            n=sum(len(s['gt']) for s,m in per); tp=sum(m['tp'] for s,m in per); fp=sum(m['fp'] for s,m in per); p=tp/max(tp+fp,1); r=tp/max(n,1)
            rows.append({'method': f'CenterRescue_{exp}', 'candidate_mode': 'local_max_raw', 'threshold': 'none', 'budget': budget, 'gt': n, 'tp': tp, 'fp': fp, 'center_recall': r, 'precision': p, 'f1': 2*p*r/max(p+r,1e-12), 'fp_per_wsi': fp/57., 'candidate_per_wsi': sum(len(s['candidates'][:budget]) for s,m in per)/57.})
    return rows, per_gt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--center-rescue-forward', action='store_true'); args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    records = build_slide_records(); oracle = raw_oracle(records)
    candidate_cache = {}
    def builder(s, model, threshold, budget, mode):
        key = (s['slide_id'], model, float(threshold), mode)
        if key not in candidate_cache:
            candidate_cache[key] = fc_candidates(s['raw'][model], threshold, max(BUDGETS), mode)
        return candidate_cache[key][:budget]
    summary, per_gt = route_metrics(records, builder)
    rescue_rows=[]; rescue_gt=[]
    if args.center_rescue_forward:
        rescue = rescue_forward(); (OUT/'center_rescue_raw_candidates.json').write_text(json.dumps(rescue), encoding='utf-8')
        rescue_rows, rescue_gt = rescue_metrics(rescue); summary += rescue_rows; per_gt += rescue_gt
    write_csv(REPORT/'raw_oracle_epoch_comparison.csv', oracle)
    write_csv(REPORT/'candidate_recall_vs_budget.csv', summary)
    write_csv(REPORT/'per_gt_route_a_comparison.csv', per_gt)
    # focused comparison: best finite point per method by recall, then precision.
    best=[]
    for method in sorted(set(r['method'] for r in summary)):
        cand=[r for r in summary if r['method']==method]
        best.append(max(cand, key=lambda r:(float(r['center_recall']), float(r['precision']))))
    write_csv(REPORT/'route_a_offline_comparison.csv', best)
    lines=['# Route A — Recall-first FCOS offline evaluation', '', f'- Validation: {len(records)} WSI, {sum(len(s["gt"]) for s in records)} GT.', '- E11/Epoch6 use saved Raw Head Cache; no Feature re-extraction.', '- CenterRescue A/B use one validation forward only when --center-rescue-forward is supplied.', '', '## Best finite operating points', '', '| Method | mode | threshold | budget | Recall | Precision | FP/WSI |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in best: lines.append(f"| {r['method']} | {r['candidate_mode']} | {r['threshold']} | {r['budget']} | {float(r['center_recall']):.4f} | {float(r['precision']):.4f} | {float(r['fp_per_wsi']):.2f} |")
    lines += ['', '## Interpretation', '', '- Recall values are one-to-one Polygon Center Hit at tolerance 2× patch size; they are candidate-generation metrics, not final ABMIL system recall.', '- Raw-cache threshold and budget rows are finite operating points; no Test data or threshold tuning beyond Validation is used.', '- A single best row must not be used alone: inspect `candidate_recall_vs_budget.csv` and per-GT complementarity before training.']
    (REPORT/'route_a_summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    prov={'experiment':'Route_A_Recall_First_20261129','validation_wsi':len(records),'validation_gt':sum(len(s['gt']) for s in records),'budgets':BUDGETS,'thresholds':THRESHOLDS,'nms_iou':NMS_IOU,'pre_topk':PRE_TOPK,'raw_cache':str(PILOT/'raw_cache'),'center_rescue_forward':args.center_rescue_forward,'outputs':['raw_oracle_epoch_comparison.csv','candidate_recall_vs_budget.csv','per_gt_route_a_comparison.csv','route_a_offline_comparison.csv','route_a_summary.md']}
    (REPORT/'provenance.json').write_text(json.dumps(prov, indent=2), encoding='utf-8')
    print(json.dumps({'summary':str(REPORT/'route_a_summary.md'),'rows':len(summary),'center_rescue':args.center_rescue_forward}, ensure_ascii=False))


if __name__ == '__main__': main()
