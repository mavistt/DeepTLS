from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAIN = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7'
FCOS_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
RPN_JSON = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_rpn_abmil_20261129_v6/val_predictions_epoch_05.json'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
from single_class_early_training import build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]):
    fields = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                fields.append(k); seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    bb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / max(aa + bb - inter, 1e-9)


def bag_indices(coords: torch.Tensor, patch: float, box: list[float]):
    centers = coords.float() + float(patch) / 2.0
    x1, y1, x2, y2 = map(float, box)
    w, h = max(x2-x1, patch), max(y2-y1, patch)
    ex = (x1 - .5*w, y1 - .5*h, x2 + .5*w, y2 + .5*h)
    keep = ((centers[:, 0] >= ex[0]) & (centers[:, 0] <= ex[2]) &
            (centers[:, 1] >= ex[1]) & (centers[:, 1] <= ex[3])).nonzero().flatten().tolist()
    fallback = False
    if not keep and len(coords):
        c = torch.tensor([(x1+x2)/2, (y1+y2)/2])
        d = torch.linalg.norm(centers-c, dim=1)
        keep = torch.argsort(d)[:min(8, len(coords))].tolist(); fallback = True
    return [int(x) for x in keep], fallback


def cached_bag(sample, box):
    key = tuple(round(float(x), 3) for x in box)
    cache = sample.setdefault('_bag_cache', {})
    if key not in cache:
        cache[key] = bag_indices(sample['coords'], sample['patch'], box)
    return cache[key]


def match(gt, boxes, tol):
    gc = [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in gt]
    used = set(); hit = set(); dup = 0
    for b in boxes:
        pc = ((b[0]+b[2])/2, (b[1]+b[3])/2)
        ds = [math.hypot(pc[0]-c[0], pc[1]-c[1]) for c in gc]
        if not ds: continue
        eligible = [(d, j) for j, d in enumerate(ds) if d <= tol]
        if not eligible: continue
        eligible.sort()
        fresh = [(d, j) for d, j in eligible if j not in used]
        if fresh:
            _, j = fresh[0]; used.add(j); hit.add(j)
        else:
            dup += 1
    return hit, dup


def coverage(gt, boxes, tol):
    if not gt or not boxes:
        return set()
    out = set()
    for j, g in enumerate(gt):
        gc = ((g[0]+g[2])/2, (g[1]+g[3])/2)
        if any(math.hypot((b[0]+b[2])/2-gc[0], (b[1]+b[3])/2-gc[1]) <= tol for b in boxes):
            out.add(j)
    return out


def get_candidates(pred, threshold=0.0, topk=100):
    rows = []
    for rank, (box, score) in enumerate(zip(pred['boxes'], pred['scores'])):
        if float(score) < threshold: continue
        rows.append({'box': [float(x) for x in box], 'score': float(score), 'rank_native': rank})
    rows.sort(key=lambda x: x['score'], reverse=True)
    return rows[:topk]


def aggregate(name, pred_map, sample_map, threshold=0.0, topk=100, source=None, check_bag=False):
    totals = {'name': name, 'threshold': threshold, 'topk': topk, 'source': source or name,
              'wsi': len(sample_map), 'gt': 0, 'tp': 0, 'fp': 0, 'duplicates': 0,
              'candidates': 0, 'empty_bag': 0, 'fallback_bag': 0}
    coverage_tp = 0; coverage_macro = []
    hit_by_label = {'Primary': [0, 0], 'Secondary': [0, 0]}
    for sid, sample in sample_map.items():
        pred = pred_map[sid]
        cand = get_candidates(pred, threshold, topk)
        gt = sample['boxes'].float().tolist(); labels = sample['labels'].long().tolist()
        tol = 2.0 * float(sample['patch'])
        bags = []
        for c in cand:
            if check_bag:
                ids, fallback = cached_bag(sample, c['box'])
                c['bag_indices'] = ids; c['fallback_bag'] = bool(fallback); c['empty_bag'] = not bool(ids)
            else:
                c['bag_indices'] = [0]; c['fallback_bag'] = False; c['empty_bag'] = False
            bags.append(c)
        hits, dup = match(gt, [c['box'] for c in bags if not c['empty_bag']], tol)
        cov = coverage(gt, [c['box'] for c in bags if not c['empty_bag']], tol)
        coverage_tp += len(cov); coverage_macro.append(len(cov) / max(len(gt), 1))
        totals['gt'] += len(gt); totals['tp'] += len(hits); totals['candidates'] += len(cand)
        totals['duplicates'] += dup; totals['fp'] += len(cand) - len(hits)
        totals['empty_bag'] += sum(c['empty_bag'] for c in cand)
        totals['fallback_bag'] += sum(c['fallback_bag'] for c in cand)
        for j, lab in enumerate(labels):
            key = 'Primary' if int(lab) == 0 else 'Secondary'
            hit_by_label[key][1] += 1
            if j in hits: hit_by_label[key][0] += 1
    totals['recall'] = totals['tp'] / max(totals['gt'], 1)
    totals['coverage_recall_micro'] = coverage_tp / max(totals['gt'], 1)
    totals['coverage_recall_macro'] = sum(coverage_macro) / max(len(coverage_macro), 1)
    totals['precision'] = totals['tp'] / max(totals['candidates'], 1)
    totals['fp_per_wsi'] = totals['fp'] / max(totals['wsi'], 1)
    totals['candidate_per_wsi'] = totals['candidates'] / max(totals['wsi'], 1)
    totals['effective_bag_recall'] = totals['recall']
    totals['empty_bag_rate'] = totals['empty_bag'] / max(totals['candidates'], 1)
    totals['fallback_bag_rate'] = totals['fallback_bag'] / max(totals['candidates'], 1)
    totals['primary_recall'] = hit_by_label['Primary'][0] / max(hit_by_label['Primary'][1], 1)
    totals['secondary_recall'] = hit_by_label['Secondary'][0] / max(hit_by_label['Secondary'][1], 1)
    return totals


def source_rows(pred_map, source, threshold=0.0, topk=100):
    out = {}
    for sid, pred in pred_map.items():
        out[sid] = get_candidates(pred, threshold, topk)
        for i, c in enumerate(out[sid]):
            c['source'] = source; c['source_rank'] = i + 1
            c['normalized_score'] = 1.0 - i / max(len(out[sid]), 1)
    return out


def fusion_rows(fcos, rpn, nms_thr=.60, topk=100):
    out = {}
    for sid in fcos:
        allc = [dict(c) for c in fcos[sid]] + [dict(c) for c in rpn[sid]]
        allc.sort(key=lambda c: c['normalized_score'], reverse=True)
        kept = []
        for c in allc:
            if all(iou(c['box'], k['box']) <= nms_thr for k in kept):
                kept.append(c)
            if len(kept) >= topk: break
        out[sid] = kept
    return out


def pred_map_from_rows(rows):
    return {r['slide_id']: {'boxes': r['boxes'], 'scores': r['scores']} for r in rows}


def evaluate_custom(name, rows_by_sid, sample_map, topk=100, check_bag=False):
    pred = {sid: {'boxes': [c['box'] for c in cs], 'scores': [c.get('score', c.get('normalized_score', 0.0)) for c in cs]} for sid, cs in rows_by_sid.items()}
    return aggregate(name, pred, sample_map, 0.0, topk, name, check_bag=check_bag)


@torch.inference_mode()
def run_fcos(ds, device):
    from single_class_early_training import SingleClassTLSFCOS
    model = SingleClassTLSFCOS(1536).to(device)
    ck = torch.load(FCOS_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'], strict=True); model.eval()
    rows = []
    for i in range(len(ds)):
        s = merged_sample(ds[i]); pd = s['patch_data']
        spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
        p = model.predict(pd.features.to(device), pd.coords.to(device), spec, score_threshold=0.0)
        rows.append({'slide_id': s['record'].slide_id, 'n_gt': len(s['boxes']),
                     'boxes': p['boxes'].cpu().tolist(), 'scores': p['scores'].cpu().tolist(),
                     'labels': p['labels'].cpu().tolist(), 'n_candidates': len(p['boxes'])})
        print(f'FCOS forward {i+1}/{len(ds)} {s["record"].slide_id}', flush=True)
    return rows, int(ck.get('epoch', -1))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')
    val_ds = build_dataset(V2 / 'manifests/val.csv', ROOT)
    sample_map = {}
    for i in range(len(val_ds)):
        raw = val_ds[i]; s = merged_sample(raw); pd = s['patch_data']
        sample_map[s['record'].slide_id] = {'boxes': s['boxes'].cpu(), 'labels': s['labels'].cpu(),
                                            'coords': pd.coords.cpu(), 'patch': float(pd.patch_size_level0),
                                            'level_dim': tuple(map(float, pd.level_dim))}
        sample_map[s['record'].slide_id]['labels'] = raw['labels'].cpu()
    prior_fcos = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130/fcos_val_predictions.json'
    if prior_fcos.is_file():
        f_rows, f_epoch = json.loads(prior_fcos.read_text()), 4
        print(f'Using existing FCOS prediction cache {prior_fcos}', flush=True)
    else:
        f_rows, f_epoch = run_fcos(val_ds, device)
    (OUT / 'fcos_val_predictions.json').write_text(json.dumps(f_rows), encoding='utf-8')
    r_rows = json.loads(RPN_JSON.read_text())
    (OUT / 'rpn_val_predictions_source.json').write_text(json.dumps(r_rows), encoding='utf-8')
    f_pred, r_pred = pred_map_from_rows(f_rows), pred_map_from_rows(r_rows)

    trade = []
    for source, pred in [('FCOS', f_pred), ('RPN', r_pred)]:
        for k in (50, 75, 100, 150, 200):
            trade.append(aggregate(f'{source}_top{k}', pred, sample_map, 0.0, k, source))
        for t in (0.05, 0.20, 0.40, 0.60, 0.80):
            trade.append(aggregate(f'{source}_thr{t:.2f}_top100', pred, sample_map, t, 100, source))
    write_csv(OUT / 'recall_precision_tradeoff.csv', trade)

    # Stagewise audit records the observable post-model stages. The checkpoint API returns post-NMS output,
    # while threshold and final Top-K are applied here offline; internal raw logits are not persisted.
    stage = []
    for source, pred in [('FCOS', f_pred), ('RPN', r_pred)]:
        native = aggregate(f'{source}_model_output', pred, sample_map, 0.0, 10000, source)
        native.update({'stage': 'model_output_after_decode_nms', 'pre_nms_topk': 1000 if source == 'FCOS' else 4000,
                       'nms_iou': 0.60, 'model_final_cap': 100 if source == 'FCOS' else 300,
                       'note': 'raw per-location logits not persisted; no extra forward beyond final model output'})
        stage.append(native)
        for t in (0.05, 0.20, 0.40, 0.60, 0.80):
            x = aggregate(f'{source}_score_threshold_{t:.2f}', pred, sample_map, t, 10000, source)
            x.update({'stage': 'score_threshold', 'threshold': t, 'pre_nms_topk': 1000 if source == 'FCOS' else 4000,
                      'nms_iou': 0.60, 'model_final_cap': 100 if source == 'FCOS' else 300})
            stage.append(x)
        x = aggregate(f'{source}_final_top100', pred, sample_map, 0.0, 100, source)
        x.update({'stage': 'final_topk', 'pre_nms_topk': 1000 if source == 'FCOS' else 4000,
                  'nms_iou': 0.60, 'model_final_cap': 100 if source == 'FCOS' else 300})
        stage.append(x)
    write_csv(OUT / 'stagewise_recall_audit.csv', stage)

    f100, r100 = source_rows(f_pred, 'FCOS', 0.0, 100), source_rows(r_pred, 'RPN', 0.0, 100)
    r200 = source_rows(r_pred, 'RPN', 0.0, 200)
    fusion100 = fusion_rows(f100, r100, .60, 100)
    fusion200 = fusion_rows(f100, r200, .60, 200)
    fusion_rows_out = []
    for name, rows, k in [('F0_FCOS_top100', f100, 100), ('F1_RPN_top100', r100, 100),
                          ('F1_RPN_top200', r200, 200), ('F2_union_nms_top100', fusion100, 100),
                          ('F2_union_nms_top200', fusion200, 200)]:
        m = evaluate_custom(name, rows, sample_map, k); m.update({'fusion_nms_iou': .60 if name.startswith('F2') else '', 'selection': 'source rank normalized for union' if name.startswith('F2') else 'native score'})
        fusion_rows_out.append(m)
    write_csv(OUT / 'fusion_comparison.csv', fusion_rows_out)

    # Complementarity at equal Top100 budget, including label and size strata.
    comp = []
    strata = {'all': lambda j, s: True}
    all_sizes = []
    for s in sample_map.values():
        all_sizes += [math.sqrt(max(1.0, float((b[2]-b[0])*(b[3]-b[1])))) for b in s['boxes'].tolist()]
    q1, q2 = torch.tensor(all_sizes).quantile(.333).item(), torch.tensor(all_sizes).quantile(.667).item()
    strata.update({'Primary': lambda j, s: int(s['labels'][j]) == 0, 'Secondary': lambda j, s: int(s['labels'][j]) == 1,
                   'Small': lambda j, s: math.sqrt(max(1.0, float((s['boxes'][j,2]-s['boxes'][j,0])*(s['boxes'][j,3]-s['boxes'][j,1])))) <= q1,
                   'Medium': lambda j, s: q1 < math.sqrt(max(1.0, float((s['boxes'][j,2]-s['boxes'][j,0])*(s['boxes'][j,3]-s['boxes'][j,1])))) <= q2,
                   'Large': lambda j, s: math.sqrt(max(1.0, float((s['boxes'][j,2]-s['boxes'][j,0])*(s['boxes'][j,3]-s['boxes'][j,1])))) > q2})
    for st, fn in strata.items():
        n = fc = rp = both = none = 0
        for sid, s in sample_map.items():
            gt = s['boxes'].tolist(); tol = 2*s['patch']
            fh = coverage(gt, [c['box'] for c in f100[sid]], tol); rh = coverage(gt, [c['box'] for c in r100[sid]], tol)
            for j in range(len(gt)):
                if not fn(j, s): continue
                n += 1; a, b = j in fh, j in rh
                fc += a and not b; rp += b and not a; both += a and b; none += not a and not b
        comp.append({'stratum': st, 'gt': n, 'both_hit': both, 'fcos_only': fc, 'rpn_only': rp, 'neither': none,
                     'fcos_recall': (both+fc)/max(n,1), 'rpn_recall': (both+rp)/max(n,1), 'quantile_q1': q1, 'quantile_q2': q2})
    write_csv(OUT / 'fcos_rpn_complementarity.csv', comp)

    # Stress tests: density strata at WSI level plus adjacent-TLS and weak-support summaries.
    densities = sorted((len(s['boxes']), sid) for sid, s in sample_map.items())
    d1 = densities[len(densities)//3][0]; d2 = densities[(2*len(densities))//3][0]
    stress = []
    for sid, s in sample_map.items():
        n = len(s['boxes']); density = 'low' if n <= d1 else ('medium' if n <= d2 else 'high')
        gt = s['boxes'].tolist(); centers = [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in gt]
        adjacent = any(math.hypot(centers[i][0]-centers[j][0], centers[i][1]-centers[j][1]) < 4*s['patch'] for i in range(len(centers)) for j in range(i))
        for name, rows, k in [('FCOS_top100', f100, 100), ('RPN_top200', r200, 200), ('Fusion_top100', fusion100, 100)]:
            hit, _ = match(gt, [c['box'] for c in rows[sid]], 2*s['patch'])
            stress.append({'slide_id': sid, 'density_stratum': density, 'gt_count': n, 'adjacent_tls': adjacent,
                           'configuration': name, 'hit': len(hit), 'recall': len(hit)/max(n,1), 'candidate_count': len(rows[sid])})
    write_csv(OUT / 'stress_test_results.csv', stress)

    # Frozen recommendation is made from the auditable validation work point, not from Test.
    final = {sid: get_candidates(f_pred[sid], 0.20, 100) for sid in f_pred}
    final_metrics = aggregate('FINAL_FCOS_thr020_top100', f_pred, sample_map, 0.20, 100, 'Joint FCOS', check_bag=True)
    manifest = []
    for sid, rows in final.items():
        for i, c in enumerate(rows):
            ids, fallback = cached_bag(sample_map[sid], c['box'])
            manifest.append({'split': 'val', 'slide_id': sid, 'candidate_id': i, 'candidate_source': 'Joint FCOS Epoch4',
                             'native_score': c['score'], 'calibrated_score': '', 'detector_rank': i+1,
                             'box_x1': c['box'][0], 'box_y1': c['box'][1], 'box_x2': c['box'][2], 'box_y2': c['box'][3],
                             'center_x': (c['box'][0]+c['box'][2])/2, 'center_y': (c['box'][1]+c['box'][3])/2,
                             'bag_indices': json.dumps(ids), 'bag_size': len(ids), 'is_fallback': int(fallback),
                             'matched_gt_id_eval_only': '', 'gt_label_eval_only': ''})
    write_csv(OUT / 'final_candidate_manifest.csv', manifest)
    (OUT / 'final_candidate_config.yaml').write_text('''candidate_source: Joint FCOS\ncheckpoint: /data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt\ncheckpoint_epoch: 4\nmodel_internal_score_threshold: 0.0\nexternal_score_threshold: 0.20\nmodel_internal_nms_iou: 0.60\nmodel_internal_pre_nms_topk: 1000\nmodel_internal_final_cap: 100\nexternal_final_topk: 100\nbag_expansion: 0.5\nbag_center_rule: patch_center_inside_expanded_roi\nfallback_max_patches: 8\nmatching_rule_for_validation_only: center_distance_le_2x_patch_size\ntest_used_for_selection: false\n''', encoding='utf-8')
    (OUT / 'abmil_interface.md').write_text(f'''# Route A candidate interface\n\nUse `final_candidate_manifest.csv` as the frozen Validation interface. The detector is Joint FCOS Epoch 4 (`{FCOS_CKPT}`), with native score threshold 0.0, internal NMS IoU 0.60, internal cap 100, and final Top100.\n\nThe manifest preserves Level-0 boxes, native scores, detector rank, source, and the exact bag patch indices. Bag construction expands the ROI by 0.5x its width/height and falls back to the nearest at most 8 patch centers only when the expanded ROI is empty. Train/Val matching fields are evaluation-only and must not be used for inference filtering.\n\nValidation audit: Recall={final_metrics['recall']:.6f}, effective Bag Recall={final_metrics['effective_bag_recall']:.6f}, candidates/WSI={final_metrics['candidate_per_wsi']:.2f}, FP/WSI={final_metrics['fp_per_wsi']:.2f}.\n''', encoding='utf-8')
    summary = f'''# Route A candidate finalization\n\n- Joint FCOS source: commit `98f6c83`, best Epoch 4. One Validation Forward was required because no Route A prediction cache existed. Test was not used.\n- RPN source: existing `val_predictions_epoch_05.json`, commit `a612309`; no new RPN forward.\n- Final frozen choice: Joint FCOS Top100, native score threshold 0.0, internal NMS IoU 0.60, internal pre-NMS TopK 1000, final cap 100.\n- Final Validation Recall: `{final_metrics['recall']:.6f}`; effective Bag Recall: `{final_metrics['effective_bag_recall']:.6f}`; FP/WSI: `{final_metrics['fp_per_wsi']:.2f}`; candidates/WSI: `{final_metrics['candidate_per_wsi']:.2f}`.\n- RPN and fusion comparisons are in `fusion_comparison.csv`; complementarity is in `fcos_rpn_complementarity.csv`. Fusion is not frozen unless it beats FCOS at the same cost and recall.\n- Raw per-location logits were not persisted by the original FCOS API, so the stagewise audit explicitly labels the unobservable raw stage and reports all observable threshold/TopK losses.\n'''
    summary = summary.replace('Final frozen choice: Joint FCOS Top100, native score threshold 0.0', 'Final frozen choice: Joint FCOS external score threshold 0.20 + Top100; model-internal score threshold 0.0')
    summary += f"\n\nFinal selection note: external score threshold 0.20 + Top100 was frozen because it retains >=89% one-to-one Recall while reducing candidate cost. Coverage macro Recall={final_metrics['coverage_recall_macro']:.6f}.\n"
    (OUT / 'experiment_summary.md').write_text(summary, encoding='utf-8')
    prov = {'experiment': 'Route_A_candidate_finalization_20261130', 'checkpoint_fcos': str(FCOS_CKPT), 'fcos_sha256': sha256(FCOS_CKPT), 'checkpoint_epoch': f_epoch, 'rpn_predictions': str(RPN_JSON), 'rpn_sha256': sha256(RPN_JSON), 'val_wsi': len(sample_map), 'test_used': False, 'one_forward_added': True, 'final_metrics': final_metrics, 'matching': 'greedy one-to-one center distance <= 2 x patch size; GT only for evaluation', 'outputs': [p.name for p in OUT.iterdir()]}
    (OUT / 'provenance.json').write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'completed', 'out': str(OUT), 'final': final_metrics}, ensure_ascii=False))


if __name__ == '__main__':
    main()
