from __future__ import annotations

import csv
import hashlib
import importlib.util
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
AUDIT = ROOT / 'experiments/diagnostics/joint_fcos_e4_abmil_audit_20261130'
FINAL = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7'
RAW_CACHE = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
JOINT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
STAGE2 = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
ABMIL_OUT = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130'
VENV = ROOT / '.venv'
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
FUSION_COEF = np.asarray([2.2123652449062843, 1.374280703179088], dtype=float)
FUSION_INTERCEPT = -0.0102458085
FUSION_THRESHOLD = 0.80


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def sigmoid(x: float) -> float:
    x = max(-80.0, min(80.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    p = min(max(float(p), 1e-8), 1.0 - 1e-8)
    return math.log(p / (1.0 - p))


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-12)


def center_distance(a: list[float], b: list[float]) -> float:
    return math.dist([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2], b)


def matching(slide_gt: list[dict], candidates: list[dict], patch_size: float):
    """Formal project rule: greedy score order, class-agnostic, dist <= 2x patch."""
    used: set[int] = set()
    assigned: dict[str, int] = {}
    order = sorted(candidates, key=lambda x: (-float(x['score']), str(x['candidate_id'])))
    for c in order:
        vals = []
        for g in slide_gt:
            gid = int(g['gt_id'])
            if gid in used:
                continue
            d = center_distance(c['box'], g['center'])
            if d <= 2.0 * patch_size:
                vals.append((d, gid))
        if vals:
            d, gid = min(vals)
            used.add(gid)
            assigned[str(c['candidate_id'])] = gid
    return assigned


def safe_feature_data(slide: dict):
    return load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))


def raw_fcos_for_slide(model, slide: dict, pdata, device: torch.device) -> dict:
    """Reproduce torchvision FCOS decode + score + topk + NMS, retaining raw terms."""
    features = pdata.features.float().to(device)
    coords = pdata.coords.float().to(device)
    # The formal loader supplies level_dim from H5 metadata. Reusing it is
    # essential: inferring the grid extent from max(coords) changes padding and
    # therefore the FPN receptive field on slides with sparse border patches.
    spec = make_grid_spec(coords, float(slide['patch_size']), pdata.level_dim)
    model.eval()
    with torch.inference_mode():
        image, valid = model._grid_image_and_valid(features, coords, spec)
        images, _ = model.detector.transform([image], None)
        backbone_features = model.detector.backbone(images.tensors)
        feature_list = list(backbone_features.values())
        head = model.detector.head(feature_list)
        anchors = model.detector.anchor_generator(images, feature_list)
        cls_logits = head['cls_logits'][0]
        reg = head['bbox_regression'][0]
        ctr_logits = head['bbox_ctrness'][0]
        # torchvision 0.18 AnchorGenerator returns one concatenated [N,4]
        # tensor per image here (not a per-level nested list).
        anchors_level = anchors[0]
        cls_prob = torch.sigmoid(cls_logits)
        ctr_prob = torch.sigmoid(ctr_logits)
        scores = torch.sqrt(cls_prob * ctr_prob).flatten()
        keep = scores > float(model.detector.score_thresh)
        topk_indices = torch.where(keep)[0]
        pre_topk = int(topk_indices.numel())
        num_topk = min(int(topk_indices.numel()), int(model.detector.topk_candidates))
        scores_kept, local = scores[keep].topk(num_topk)
        topk_indices = topk_indices[local]
        num_classes = int(cls_logits.shape[-1])
        anchor_indices = torch.div(topk_indices, num_classes, rounding_mode='floor')
        labels = topk_indices % num_classes
        boxes = model.detector.head.box_coder.decode(reg[anchor_indices], anchors_level[anchor_indices])
        boxes = clip_boxes_to_image(boxes, images.image_sizes[0])
        nms_keep = tvops.batched_nms(boxes, scores_kept, labels, float(model.detector.nms_thresh))
        nms_count = int(nms_keep.numel())
        nms_keep = nms_keep[: int(model.detector.detections_per_img)]
        result = []
        for j in nms_keep.tolist():
            ai = int(anchor_indices[j])
            result.append({
                'box': [float(x) * float(spec.stride) for x in boxes[j].detach().cpu().tolist()],
                'score': float(scores_kept[j].detach().cpu()),
                'label': int(labels[j].detach().cpu()),
                'cls_prob': float(cls_prob[ai, int(labels[j])].detach().cpu()),
                'ctr_prob': float(ctr_prob[ai, 0].detach().cpu()),
                'cls_logit': float(cls_logits[ai, int(labels[j])].detach().cpu()),
                'ctr_logit': float(ctr_logits[ai, 0].detach().cpu()),
                'anchor_index': ai,
                'valid_cell': bool(valid.reshape(-1)[ai].detach().cpu()),
            })
    return {'rows': result, 'pre_topk_count': pre_topk, 'topk_count': num_topk,
            'nms_count': nms_count, 'grid': model.last_grid_stats, 'spec': spec}


def align_raw(final_rows: list[dict], raw_rows: list[dict], threshold: float = 0.20) -> tuple[list[dict], dict]:
    filtered = [r for r in raw_rows if r['score'] >= threshold][:100]
    diagnostics = {'final_count': len(final_rows), 'raw_filtered_count': len(filtered), 'matched': 0,
                   'max_score_abs_diff': None, 'max_box_abs_diff': None, 'alignment': 'rank_or_greedy'}
    aligned = []
    score_diffs = []
    box_diffs = []
    used = set()
    for i, fr in enumerate(final_rows):
        rr = filtered[i] if i < len(filtered) else None
        if rr is not None:
            sd = abs(float(fr['score']) - rr['score'])
            bd = max(abs(float(fr['box'][k]) - rr['box'][k]) for k in range(4))
            if sd > 1e-4 or bd > 1.0:
                candidates = [(abs(float(fr['score']) - x['score']) + 1e-8 * sum(abs(fr['box'][k] - x['box'][k]) for k in range(4)), j, x)
                              for j, x in enumerate(filtered) if j not in used]
                if candidates:
                    _, j, rr = min(candidates)
                    used.add(j)
                    diagnostics['alignment'] = 'greedy_score_box_fallback'
            else:
                used.add(i)
        aligned.append(rr)
        if rr is not None:
            diagnostics['matched'] += 1
            score_diffs.append(abs(float(fr['score']) - rr['score']))
            box_diffs.append(max(abs(float(fr['box'][k]) - rr['box'][k]) for k in range(4)))
    if score_diffs:
        diagnostics['max_score_abs_diff'] = max(score_diffs)
        diagnostics['max_box_abs_diff'] = max(box_diffs)
    return aligned, diagnostics


def load_model(path: Path, kind: str, device: torch.device):
    if kind == 'M0':
        m = ab.TLSCandidateMIL(1536, 256, 128, 3, .10)
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        m.load_state_dict(ckpt['model'], strict=True)
    elif kind == 'M1':
        m = ab.TLSCandidateMIL(1536, 256, 128, 3, .10)
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        m.load_state_dict(ckpt['model'], strict=True)
    elif kind == 'M3':
        m = ab.ConfidenceMIL()
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        m.load_state_dict(ckpt['model'], strict=True)
    elif kind == 'M4':
        base = ab.TLSCandidateMIL(1536, 256, 128, 3, .10)
        base_ckpt = torch.load(STAGE2, map_location='cpu', weights_only=False)
        base.load_state_dict(base_ckpt['model'], strict=True)
        m = ab.CoreContextMIL(base)
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        m.load_state_dict(ckpt['model'], strict=True)
    else:
        raise ValueError(kind)
    return m.to(device).eval()


def model_outputs(records: list[dict], device: torch.device) -> dict[str, list[dict]]:
    paths = {'M0': STAGE2, 'M1': ABMIL_OUT / 'checkpoints/M1_best.pt',
             'M3': ABMIL_OUT / 'checkpoints/M3_best.pt', 'M4': ABMIL_OUT / 'checkpoints/M4_best.pt'}
    outs = {}
    for kind, path in paths.items():
        print(f'ABMIL {kind}: loading {path}', flush=True)
        m = load_model(path, kind, device)
        if kind == 'M4':
            vals = ab.run_core_context(m, records, device)
        else:
            vals = ab.run_model(m, records, device, confidence=(kind == 'M3'))
        outs[kind] = vals
        del m
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'ABMIL {kind}: {len(vals)} candidate outputs', flush=True)
    return outs


def candidate_key(r: dict) -> tuple[str, str]:
    return str(r['slide_id']), str(r['candidate_id'])


def make_candidate_rows(records: list[dict], raw_by_slide: dict, abmil: dict, slides: list[dict]) -> tuple[list[dict], dict]:
    by_model = {k: {candidate_key(x['record']): x for x in vals} for k, vals in abmil.items()}
    final_rows = defaultdict(list)
    for r in records:
        final_rows[r['slide_id']].append(r)
    all_rows = []
    slide_stats = {}
    feature_cache = {}
    coord_cache = {}
    for sid, rs in final_rows.items():
        slide = next(x for x in slides if x['slide_id'] == sid)
        gt = slide['gt']
        pdata = safe_feature_data(slide)
        feats = pdata.features.float()
        centers = pdata.coords.float() + float(slide['patch_size']) / 2.0
        bag_counts = Counter(i for r in rs for i in r['bag_indices'])
        assigned = matching(gt, rs, float(slide['patch_size']))
        label_gt_counts = Counter(r['matched_gt_id'] for r in rs if r['matched_gt_id'] is not None)
        slide_raw = raw_by_slide.get(sid, {})
        raw_rows = slide_raw.get('aligned', [])
        for pos, r in enumerate(rs):
            box = list(map(float, r['box']))
            center = r['center']
            label, label_gt, rough = ab.candidate_label(center, gt, float(slide['patch_size']))
            ex = ab.expanded(box, float(slide['patch_size']))
            overlap_ids = [int(g['gt_id']) for g in gt if ab.intersects(ex, g['bbox'])]
            if label > 0:
                kind = 'positive'
            elif overlap_ids:
                kind = 'duplicate_or_roi_overlap'
            elif rough == 'uncertain_background':
                kind = 'uncertain_background'
            else:
                kind = 'background'
            ids = [int(i) for i in r['bag_indices']]
            valid_ids = [i for i in ids if 0 <= i < len(feats)]
            nan_count = int(torch.isnan(feats[valid_ids]).sum().item()) if valid_ids else 0
            raw = raw_rows[pos] if pos < len(raw_rows) else None
            out = {
                'WSI_ID': sid, 'Candidate_ID': r['candidate_id'], 'Candidate_Rank': r.get('candidate_rank'),
                'BBox_x1': box[0], 'BBox_y1': box[1], 'BBox_x2': box[2], 'BBox_y2': box[3],
                'Center_x': center[0], 'Center_y': center[1], 'FCOS_Score': float(r['score']),
                'FCOS_Class': 0, 'FCOS_Class_Probability': raw['cls_prob'] if raw else '',
                'Centerness_Probability': raw['ctr_prob'] if raw else '',
                'Joint_Score_Recomputed': raw['score'] if raw else '',
                'Raw_Classification_Logit': raw['cls_logit'] if raw else '',
                'Raw_Centerness_Logit': raw['ctr_logit'] if raw else '',
                'Raw_Valid_Feature_Cell': raw['valid_cell'] if raw else '',
                'Matched_GT_ID': assigned.get(str(r['candidate_id']), ''),
                'Candidate_Label': NAMES.get(label, 'Unknown'), 'Candidate_Label_ID': label,
                'Candidate_Label_GT_ID': '' if label_gt is None else label_gt,
                'Overlap_Category': kind, 'Expanded_ROI_GT_IDs': json.dumps(overlap_ids),
                'One_to_One_Match': int(str(r['candidate_id']) in assigned),
                'Duplicate_Flag': int((label_gt is not None and label_gt_counts[label_gt] > 1) or len(overlap_ids) > 1),
                'Uncertain_Flag': int(kind in ('uncertain_background', 'duplicate_or_roi_overlap')),
                'Matching_IoU': '', 'Center_Distance': '',
                'ROI_x1': ex[0], 'ROI_y1': ex[1], 'ROI_x2': ex[2], 'ROI_y2': ex[3],
                'Bag_Size': len(ids), 'Patch_Indices': json.dumps(ids), 'Empty_Bag': int(len(ids) == 0),
                'Fallback_Used': int(r.get('fallback', False)), 'Unique_Patch_Count': len(set(ids)),
                'Shared_Patch_Count': sum(1 for i in set(ids) if bag_counts[i] > 1),
                'Shared_Patch_Ratio': sum(1 for i in set(ids) if bag_counts[i] > 1) / max(len(set(ids)), 1),
                'Feature_Index_Invalid_Count': len(ids) - len(valid_ids), 'Feature_NaN_Count': nan_count,
            }
            # Distance/IoU are against the official one-to-one match if present;
            # otherwise the nearest GT is retained as a diagnostic only.
            target_id = assigned.get(str(r['candidate_id']))
            if target_id is not None:
                g = next(g for g in gt if int(g['gt_id']) == int(target_id))
                out['Matching_IoU'] = box_iou(box, g['bbox'])
                out['Center_Distance'] = center_distance(box, g['center'])
            if gt:
                nearest = min(gt, key=lambda g: center_distance(box, g['center']))
                out['Nearest_GT_ID'] = int(nearest['gt_id'])
                out['Nearest_GT_IoU'] = box_iou(box, nearest['bbox'])
                out['Nearest_GT_Center_Distance'] = center_distance(box, nearest['center'])
            for model_name in ('M0', 'M1', 'M3', 'M4'):
                oo = by_model[model_name].get(candidate_key(r))
                if oo is None:
                    for key in by_model[model_name]:
                        if key[0] == sid and key[1] == str(r['candidate_id']):
                            oo = by_model[model_name][key]
                            break
                p = oo['probs'] if oo else [float('nan')] * 3
                out[f'{model_name}_P_Background'] = p[0]
                out[f'{model_name}_P_Primary'] = p[1]
                out[f'{model_name}_P_Secondary'] = p[2]
                out[f'{model_name}_P_TLS'] = p[1] + p[2]
                out[f'{model_name}_Predicted_Class'] = NAMES.get(int(np.argmax(p)), 'Unknown')
            p1 = float(out['M1_P_TLS'])
            fusion = sigmoid(float(FUSION_COEF[0]) * logit(float(r['score'])) + float(FUSION_COEF[1]) * logit(p1) + FUSION_INTERCEPT)
            out['M2_Fusion_P_TLS'] = fusion
            out['M2_Retained_at_080'] = int(fusion >= FUSION_THRESHOLD)
            out['M2_Predicted_Class_at_080'] = out['M1_Predicted_Class'] if fusion >= FUSION_THRESHOLD else 'Background'
            all_rows.append(out)
        slide_stats[sid] = {'gt_count': len(gt), 'candidate_count': len(rs), 'official_tp': len(set(assigned.values())),
                            'raw_pre_topk_count': slide_raw.get('pre_topk_count', ''), 'raw_topk_count': slide_raw.get('topk_count', ''),
                            'raw_nms_count': slide_raw.get('nms_count', ''), 'raw_alignment': slide_raw.get('alignment', '')}
        del pdata
    return all_rows, slide_stats


def metrics_from_rows(rows: list[dict]) -> dict:
    rel = [r for r in rows if r['Overlap_Category'] in ('positive', 'background')]
    y = np.asarray([int(r['Candidate_Label_ID'] > 0) for r in rel], dtype=int)
    result = {'n_reliable': len(rel), 'positive': int(y.sum()), 'background': int((y == 0).sum())}
    score_keys = {'FCOS_Score': 'FCOS', 'FCOS_Class_Probability': 'FCOS_class', 'Centerness_Probability': 'FCOS_centerness',
                  'M0_P_TLS': 'M0', 'M1_P_TLS': 'M1', 'M2_Fusion_P_TLS': 'M2', 'M3_P_TLS': 'M3', 'M4_P_TLS': 'M4'}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        for key, name in score_keys.items():
            try:
                vals = np.asarray([float(r[key]) for r in rel], dtype=float)
            except (TypeError, ValueError):
                continue
            if np.isfinite(vals).all():
                result[f'{name}_AUROC'] = float(roc_auc_score(y, vals))
                result[f'{name}_AUPRC'] = float(average_precision_score(y, vals))
    except Exception as exc:
        result['sklearn_error'] = str(exc)
    for name, pred_key in [('M0', 'M0_P_TLS'), ('M1', 'M1_P_TLS'), ('M2', 'M2_Fusion_P_TLS'), ('M3', 'M3_P_TLS'), ('M4', 'M4_P_TLS')]:
        threshold = FUSION_THRESHOLD if name == 'M2' else .5
        pred = np.asarray([float(r[pred_key]) >= threshold for r in rel], dtype=bool)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        result[name] = {'threshold': threshold, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                        'tls_precision': tp / max(tp + fp, 1), 'tls_recall': tp / max(tp + fn, 1),
                        'background_precision': tn / max(tn + fn, 1), 'background_recall': tn / max(tn + fp, 1),
                        'specificity': tn / max(tn + fp, 1),
                        'f1': 2 * tp / max(2 * tp + fp + fn, 1)}
    # Three-class confusion matrices and P/S errors on reliable candidates.
    for name in ('M0', 'M1', 'M3', 'M4'):
        cm = np.zeros((3, 3), dtype=int)
        for r in rel:
            true = int(r['Candidate_Label_ID'])
            pred = {'Background': 0, 'Primary': 1, 'Secondary': 2}.get(r[f'{name}_Predicted_Class'], 0)
            cm[true, pred] += 1
        result[f'{name}_cm'] = cm.tolist()
        pos = [r for r in rel if int(r['Candidate_Label_ID']) in (1, 2)]
        result[f'{name}_conditional_ps_accuracy'] = sum(int(r[f'{name}_Predicted_Class'] == NAMES[int(r['Candidate_Label_ID'])]) for r in pos) / max(len(pos), 1)
    return result


def gt_trace(rows: list[dict], slides: list[dict]) -> list[dict]:
    by_slide = defaultdict(list)
    for r in rows:
        by_slide[r['WSI_ID']].append(r)
    out = []
    thresholds = {'M0': .5, 'M1': .5, 'M2': FUSION_THRESHOLD, 'M3': .5, 'M4': .5}
    for slide in slides:
        sid = slide['slide_id']; rs = by_slide[sid]; gt = slide['gt']; patch = float(slide['patch_size'])
        official = {int(r['Matched_GT_ID']): r for r in rs if r['Matched_GT_ID'] != ''}
        # Reproduce the saved system-level matching rule for the final M2
        # workpoint: retain the fused candidates, sort by fused score, and
        # greedily match to a same-class GT within 2 x patch_size.
        chosen_m2 = [r for r in rs if float(r['M2_Fusion_P_TLS']) >= FUSION_THRESHOLD and r['M2_Predicted_Class_at_080'] in ('Primary', 'Secondary')]
        used_m2: set[int] = set(); system_m2: dict[int, dict] = {}
        for c in sorted(chosen_m2, key=lambda r: -float(r['M2_Fusion_P_TLS'])):
            cls = {'Primary': 1, 'Secondary': 2}[c['M2_Predicted_Class_at_080']]
            vals = [(math.dist([c['Center_x'], c['Center_y']], g['center']), int(g['gt_id']))
                    for g in gt if int(g['class_id']) == cls and int(g['gt_id']) not in used_m2
                    and math.dist([c['Center_x'], c['Center_y']], g['center']) <= 2 * patch]
            if vals:
                _, gid = min(vals); used_m2.add(gid); system_m2[gid] = c
        for g in gt:
            gid = int(g['gt_id'])
            near = [r for r in rs if math.dist([r['Center_x'], r['Center_y']], g['center']) <= 2 * patch]
            near_sorted = sorted(near, key=lambda r: -float(r['FCOS_Score']))
            best = near_sorted[0] if near_sorted else None
            fusion_sorted = sorted(near, key=lambda r: -float(r['M2_Fusion_P_TLS']))
            best_fusion = fusion_sorted[0] if fusion_sorted else None
            matched = official.get(gid)
            chosen = best or matched
            row = {'WSI_ID': sid, 'GT_ID': gid, 'GT_Type': NAMES[int(g['class_id'])], 'GT_Center_x': g['center'][0], 'GT_Center_y': g['center'][1],
                   'GT_BBox': json.dumps(g['bbox']), 'GT_Area': g.get('area', ''), 'Candidate_Count': len(near),
                   'Official_FCOS_Candidate': int(matched is not None), 'Best_Candidate_ID': '' if best is None else best['Candidate_ID'],
                   'Best_FCOS_Score': '' if best is None else best['FCOS_Score'], 'Best_Matching_IoU': '' if best is None else best['Nearest_GT_IoU'],
                   'Best_Center_Distance': '' if best is None else best['Center_Distance'], 'Candidate_Label_of_Best': '' if best is None else best['Candidate_Label'],
                   'Bag_Size_of_Best': '' if best is None else best['Bag_Size'],
                   'Best_Fusion_Candidate_ID': '' if best_fusion is None else best_fusion['Candidate_ID'],
                   'Best_Fusion_P_TLS': '' if best_fusion is None else best_fusion['M2_Fusion_P_TLS'],
                   'Best_Fusion_M1_P_TLS': '' if best_fusion is None else best_fusion['M1_P_TLS'],
                   'Best_Fusion_Predicted_Class': '' if best_fusion is None else best_fusion['M2_Predicted_Class_at_080'],
                   'M2_System_Matched_Candidate_ID': '' if gid not in system_m2 else system_m2[gid]['Candidate_ID'],
                   'M2_System_Retained': int(gid in system_m2)}
            for model in ('M0', 'M1', 'M2', 'M3', 'M4'):
                if chosen is None:
                    row[f'{model}_P_Background'] = row[f'{model}_P_Primary'] = row[f'{model}_P_Secondary'] = row[f'{model}_P_TLS'] = ''
                    row[f'{model}_Retained'] = 0; row[f'{model}_Predicted_Class'] = ''
                else:
                    row[f'{model}_P_Background'] = chosen[f'{model}_P_Background'] if model != 'M2' else 1 - chosen['M2_Fusion_P_TLS']
                    row[f'{model}_P_Primary'] = chosen[f'{model}_P_Primary'] if model != 'M2' else (chosen['M1_P_Primary'] if chosen['M2_Fusion_P_TLS'] >= FUSION_THRESHOLD else 0)
                    row[f'{model}_P_Secondary'] = chosen[f'{model}_P_Secondary'] if model != 'M2' else (chosen['M1_P_Secondary'] if chosen['M2_Fusion_P_TLS'] >= FUSION_THRESHOLD else 0)
                    row[f'{model}_P_TLS'] = chosen[f'{model}_P_TLS'] if model != 'M2' else chosen['M2_Fusion_P_TLS']
                    row[f'{model}_Retained'] = int(float(row[f'{model}_P_TLS']) >= thresholds[model])
                    row[f'{model}_Predicted_Class'] = chosen[f'{model}_Predicted_Class'] if model != 'M2' else chosen['M2_Predicted_Class_at_080']
            if gid in system_m2:
                failure = 'detected'
            elif matched is None:
                failure = 'FCOS_no_candidate'
            elif best_fusion is None or best_fusion['Candidate_Label'] not in ('Primary', 'Secondary'):
                failure = 'candidate_or_bag_label_issue'
            elif float(best_fusion['M1_P_TLS']) < .5:
                failure = 'ABMIL_background'
            elif float(best_fusion['M2_Fusion_P_TLS']) < FUSION_THRESHOLD:
                failure = 'fusion_threshold'
            elif best_fusion['M2_Predicted_Class_at_080'] != NAMES[int(g['class_id'])]:
                failure = 'Primary_Secondary_error'
            else:
                failure = 'other_selection_or_matching'
            row['Final_Detection_Status'] = 'TP' if failure == 'detected' else 'FN'
            row['Failure_Stage'] = failure
            out.append(row)
    return out


def save_confusion(rows: list[dict], summary: dict) -> None:
    cdir = AUDIT / 'confusion_matrices'; cdir.mkdir(parents=True, exist_ok=True)
    for model in ('M0', 'M1', 'M3', 'M4'):
        cm = np.asarray(summary[f'{model}_cm'], dtype=int)
        write_csv(cdir / f'{model}_three_class.csv', [{'true_class': NAMES[i], **{NAMES[j]: int(cm[i, j]) for j in range(3)}} for i in range(3)])
    for model in ('M0', 'M1', 'M2', 'M3', 'M4'):
        m = summary[model]
        write_csv(cdir / f'{model}_binary.csv', [{'metric': k, 'value': v} for k, v in m.items()])


def make_visualizations(rows: list[dict], trace: list[dict], slides: list[dict]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    vdir = AUDIT / 'visualizations'; vdir.mkdir(parents=True, exist_ok=True)
    by_sid = defaultdict(list)
    for r in rows: by_sid[r['WSI_ID']].append(r)
    slide_map = {s['slide_id']: s for s in slides}
    choices = []
    pos = [r for r in rows if r['Overlap_Category'] == 'positive']
    bg = [r for r in rows if r['Overlap_Category'] == 'background']
    if pos: choices.append(('high_score_true_tls', max(pos, key=lambda r: r['FCOS_Score'])))
    if pos: choices.append(('low_score_true_tls', min(pos, key=lambda r: r['FCOS_Score'])))
    if bg: choices.append(('high_score_background', max(bg, key=lambda r: r['FCOS_Score'])))
    fn_abmil = [r for r in pos if float(r['M1_P_TLS']) < .5]
    if fn_abmil: choices.append(('abmil_background_error', min(fn_abmil, key=lambda r: r['M1_P_TLS'])))
    fn_fusion = [r for r in pos if float(r['M1_P_TLS']) >= .5 and float(r['M2_Fusion_P_TLS']) < FUSION_THRESHOLD]
    if fn_fusion: choices.append(('fusion_filtered_tls', min(fn_fusion, key=lambda r: r['M2_Fusion_P_TLS'])))
    ps_err = [r for r in pos if r['M1_Predicted_Class'] not in ('', r['Candidate_Label'])]
    if ps_err: choices.append(('primary_secondary_error', ps_err[0]))
    dup = [r for r in rows if int(r['Duplicate_Flag'])]
    if dup: choices.append(('duplicate_or_overlap', max(dup, key=lambda r: r['FCOS_Score'])))
    seen = set(); index = []
    for name, row in choices:
        if (name, row['WSI_ID'], row['Candidate_ID']) in seen: continue
        seen.add((name, row['WSI_ID'], row['Candidate_ID']))
        sid = row['WSI_ID']; slide = slide_map[sid]; rs = by_sid[sid]
        fig, ax = plt.subplots(figsize=(10, 8))
        for g in slide['gt']:
            b = g['bbox']; color = 'tab:blue' if int(g['class_id']) == 1 else 'tab:orange'
            ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, lw=2, ec=color))
            ax.text(b[0], b[1], f"GT{g['gt_id']} {NAMES[int(g['class_id'])]}", color=color, fontsize=7)
        nearby = sorted(rs, key=lambda x: -float(x['FCOS_Score']))[:20]
        for c in nearby:
            color = 'limegreen' if c['Overlap_Category'] == 'positive' else ('red' if c['Overlap_Category'] == 'background' else 'gray')
            ax.add_patch(Rectangle((c['BBox_x1'], c['BBox_y1']), c['BBox_x2']-c['BBox_x1'], c['BBox_y2']-c['BBox_y1'], fill=False, lw=1, ec=color, alpha=.7))
        c = row
        ax.add_patch(Rectangle((c['BBox_x1'], c['BBox_y1']), c['BBox_x2']-c['BBox_x1'], c['BBox_y2']-c['BBox_y1'], fill=False, lw=3, ec='magenta'))
        ax.scatter([c['Center_x']], [c['Center_y']], c='magenta', s=35)
        try:
            ids = json.loads(c['Patch_Indices'])
            pdata = safe_feature_data(slide); centers = pdata.coords.float() + float(slide['patch_size'])/2
            ids = [i for i in ids if i < len(centers)]
            if len(ids) > 300: ids = ids[::max(1, len(ids)//300)]
            xy = centers[ids].numpy(); ax.scatter(xy[:,0], xy[:,1], s=4, c='cyan', alpha=.35)
        except Exception:
            pass
        ax.set_title(f"{name} | {sid} cand={c['Candidate_ID']} FCOS={c['FCOS_Score']:.3f} M1TLS={float(c['M1_P_TLS']):.3f} fusion={float(c['M2_Fusion_P_TLS']):.3f}\nGT/ROI and patch centers; raw WSI image unavailable in audit inputs")
        ax.set_aspect('equal', adjustable='box'); ax.invert_yaxis(); ax.grid(alpha=.15)
        path = vdir / f'{len(index)+1:02d}_{name}_{sid}_{c["Candidate_ID"]}.png'; fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
        index.append({'case': name, 'slide_id': sid, 'candidate_id': c['Candidate_ID'], 'path': str(path), 'description': 'coordinate overlay; not a raw WSI image'})
    write_csv(vdir / 'visualization_index.csv', index)


def build_reports(rows, trace, slide_stats, summary, alignments, raw_available=True):
    failures = Counter(r['Failure_Stage'] for r in trace)
    kinds = Counter(r['Overlap_Category'] for r in rows)
    bag = np.asarray([int(r['Bag_Size']) for r in rows], dtype=float)
    trace_path = AUDIT / 'gt_trace.csv'
    report = f"""# Joint FCOS E4 + ABMIL 完整诊断审计

## 审计对象与范围

- Validation only: 57 WSI / {len(trace)} GT / {len(rows)} frozen candidates.
- Detector: Joint FCOS Epoch 4, checkpoint `{JOINT}`.
- Candidate interface: `final_candidate_manifest.csv`, native score >= 0.20, Top-100, internal NMS IoU 0.60.
- ABMIL: M0 frozen Stage2, M1/M3/M4 frozen checkpoints; M2 is the saved train-only score-fusion coefficients, not a newly fitted model.
- Test was not read or used. Existing checkpoints and formal results were not modified.

## 核心结果

| 指标 | 结果 |
|---|---:|
| 正式 FCOS 一对一 GT 命中 | {sum(1 for r in trace if r['Official_FCOS_Candidate'])}/{len(trace)} = {sum(1 for r in trace if r['Official_FCOS_Candidate'])/max(len(trace),1):.4f} |
| GT 最终按 M2/0.80 判定 TP | {sum(1 for r in trace if r['Final_Detection_Status']=='TP')}/{len(trace)} = {sum(1 for r in trace if r['Final_Detection_Status']=='TP')/max(len(trace),1):.4f} |
| Candidate label positive | {kinds['positive']} |
| Candidate label reliable background | {kinds['background']} |
| Candidate label duplicate/ROI overlap | {kinds['duplicate_or_roi_overlap']} |
| Candidate label uncertain background | {kinds['uncertain_background']} |
| Bag size min / median / mean / p90 / max | {int(bag.min())} / {np.median(bag):.1f} / {bag.mean():.1f} / {np.quantile(bag,.9):.1f} / {int(bag.max())} |

### Q1 FCOS 覆盖与漏检

实验事实：正式 FCOS 候选池覆盖 {sum(1 for r in trace if r['Official_FCOS_Candidate'])}/{len(trace)} 个 GT。GT failure stage 计数为 `{dict(failures)}`。这里的 `FCOS_no_candidate` 使用正式一对一匹配规则；靠近 GT 但没有成为一对一匹配的候选不会被误报为已检测。

### Q2 FCOS 分数是否区分 TLS/Background

候选分类标签按源码规则执行，并将 279 个 duplicate/ROI-overlap 和 uncertain 候选从可靠二分类指标中排除。详见 `abmil_candidate_predictions.csv` 与 `fcos_output_audit.md`；其中分类概率和 centerness 是本轮从 E4 checkpoint 纯推理恢复的 raw head 输出，而非由联合分数反推。

FCOS raw score AUROC={summary.get('FCOS_AUROC','NA')}, AUPRC={summary.get('FCOS_AUPRC','NA')}; raw classification probability AUROC={summary.get('FCOS_class_AUROC','NA')}; raw centerness AUROC={summary.get('FCOS_centerness_AUROC','NA')}。

### Q3 ABMIL 是否学会 TLS/Background

候选级可靠集合的指标见 `confusion_matrices/`。M0–M4 的 TLS recall、background recall 和 F1 见下表（阈值：M0/M1/M3/M4=0.5，M2 fusion=0.8）：

| model | TLS Recall | TLS Precision | Background Recall | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
"""
    for model in ('M0','M1','M2','M3','M4'):
        m = summary[model]
        report += f"| {model} | {m['tls_recall']:.4f} | {m['tls_precision']:.4f} | {m['background_recall']:.4f} | {m['f1']:.4f} | {summary.get(model+'_AUROC','NA')} |\n"
    report += f"""
### Q4 Primary/Secondary

候选级真实 TLS 条件分型准确率：M0={summary.get('M0_conditional_ps_accuracy',float('nan')):.4f}，M1={summary.get('M1_conditional_ps_accuracy',float('nan')):.4f}，M3={summary.get('M3_conditional_ps_accuracy',float('nan')):.4f}，M4={summary.get('M4_conditional_ps_accuracy',float('nan')):.4f}。这属于候选级/条件指标，不等于端到端 WSI 级计数准确率。

### Q5 Bag 构造

源码事实：ROI 为候选框宽高各扩展 0.5 倍；patch center 为 H5 coordinate + patch_size/2；无候选为空 Bag 时最多取最近 8 个 patch。冻结候选池重算得到 Empty Bag={sum(int(r['Empty_Bag']) for r in rows)}，Fallback={sum(int(r['Fallback_Used']) for r in rows)}，invalid feature index={sum(int(r['Feature_Index_Invalid_Count']) for r in rows)}，NaN feature values={sum(int(r['Feature_NaN_Count']) for r in rows)}。不同 Bag 的 patch 重叠由 `Shared_Patch_Count/Shared_Patch_Ratio` 保留在逐候选表中。

### Q6 主要损失位置

初步按 GT trace 的直接证据分层：`FCOS_no_candidate` 是上游候选缺失；`candidate_or_bag_label_issue` 是候选存在但未形成可靠正样本/Bag 标签；`ABMIL_background` 是候选存在且可靠但 ABMIL TLS 概率不足；`fusion_threshold` 是 ABMIL TLS 概率达到基础阈值但保存的联合分数在 0.80 下未保留；`Primary_Secondary_error` 是保留后分型错误。若一条 GT 同时满足多个条件，报告按实际链条给出首个可证据化阶段，不把推测写成事实。

### Q7 下一步实验建议

本审计不启动新训练。下一步应只在 failure counts 明确后选择一个变量：若 `ABMIL_background + fusion_threshold` 占主导，优先做固定 FCOS 候选池下的 ABMIL/融合校准对照；若 `FCOS_no_candidate` 占主导，才回到 FCOS 候选生成或空间监督。请以 `gt_trace.csv` 的计数为准，不根据单个高分案例决定。

## 证据边界

- 源码事实：FCOS 单类输出、联合分数、Top-k/NMS/cap 顺序、ROI/Bag 规则。
- 实验事实：本目录 CSV、混淆矩阵、raw head 对齐诊断、冻结 ABMIL 纯推理结果。
- 推测：下一步机制解释和优化建议；未用本轮数据直接证明的内容均不作为结论。
"""
    (AUDIT / 'audit_report.md').write_text(report, encoding='utf-8')

    fcos = f"""# FCOS Output Audit

## Source-confirmed implementation

- E4 model class: `SingleClassTLSFCOS -> ScaleConditionedSupportAwareAdapterRepairFCOS -> SupportAwareAdapterRepairFCOS`.
- Input: H-Optimus 1536-D feature, projection to 128-D, mean scatter plus validity mask, one appended physical-scale channel, stride-1 FeatureGridFPN, one foreground class.
- The head returns one classification logit, four box regression values and one centerness logit per valid/invalid grid cell. It does not distinguish Primary from Secondary.
- Joint score is `sqrt(sigmoid(classification_logit) * sigmoid(centerness_logit))`.
- For each level: remove scores `<= score_thresh`, keep top `topk_candidates=1000`, decode boxes, clip boxes, class-aware batched NMS with IoU `0.60`, then keep `detections_per_img=100`.
- Candidate interface then applies external native score `>=0.20` and final Top-100. The frozen manifest has {len(rows)} rows.
- Coordinates in the manifest and audit are Level-0 coordinates; decoded grid boxes are multiplied by the physical stride (patch size) before export.

## Raw head recovery

Raw class probability, centerness probability, logits, validity-cell flag and recomputed joint score were recovered in one pure-inference pass per Validation WSI and aligned to frozen manifest candidates. Alignment summary: `{json.dumps(alignments, ensure_ascii=False)}`.

The persisted `fcos_val_predictions.json` contains boxes, joint scores and labels only; raw head terms were therefore not read from cache but recomputed from the exact E4 checkpoint. No value was inferred by algebra from a rounded score.

## Candidate label vs detection matching

- Detection matching: greedy score order, class-agnostic, one-to-one, center distance `<= 2 x patch_size`.
- Candidate label: center inside XML polygon => Primary/Secondary; otherwise within the source uncertain radius around a GT bbox => uncertain background; otherwise background. Expanded ROI overlap is separately marked `duplicate_or_roi_overlap`.
- These two rules are intentionally kept separate in `candidate_audit.csv`.
"""
    (AUDIT / 'fcos_output_audit.md').write_text(fcos, encoding='utf-8')


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / 'confusion_matrices').mkdir(exist_ok=True)
    (AUDIT / 'visualizations').mkdir(exist_ok=True)
    print(f'Using device {DEVICE}', flush=True)
    records, slides = ab.final_val_records()
    if len(slides) != 57 or len(records) != 1964:
        print(f'WARNING unexpected scope: slides={len(slides)} records={len(records)}', flush=True)
    slide_map = {s['slide_id']: s for s in slides}

    # Load detector once. This is pure eval/inference; no gradient or optimizer is created.
    detector_ckpt = torch.load(JOINT, map_location='cpu', weights_only=False)
    detector = SingleClassTLSFCOS(1536).to(DEVICE)
    detector.load_state_dict(detector_ckpt['model'], strict=True)
    detector.eval()
    manifest_by_slide = defaultdict(list)
    for r in records: manifest_by_slide[r['slide_id']].append(r)
    raw_by_slide = {}
    alignment_rows = []
    for idx, slide in enumerate(slides, 1):
        sid = slide['slide_id']
        print(f'FCOS raw {idx}/{len(slides)} {sid}', flush=True)
        pdata = safe_feature_data(slide)
        raw = raw_fcos_for_slide(detector, slide, pdata, DEVICE)
        aligned, diag = align_raw(manifest_by_slide[sid], raw['rows'], .20)
        raw_by_slide[sid] = {**raw, 'aligned': aligned, **diag}
        alignment_rows.append({'slide_id': sid, **diag, **raw['grid']})
        del pdata
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
    del detector
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()
    write_csv(AUDIT / 'fcos_raw_alignment.csv', alignment_rows)

    print('Running frozen ABMIL inference', flush=True)
    abmil = model_outputs(records, DEVICE)
    rows, slide_stats = make_candidate_rows(records, raw_by_slide, abmil, slides)
    write_csv(AUDIT / 'candidate_audit.csv', rows)
    write_csv(AUDIT / 'bag_audit.csv', rows)
    trace = gt_trace(rows, slides)
    write_csv(AUDIT / 'gt_trace.csv', trace)
    abmil_rows = []
    for r in rows:
        keep = {k: v for k, v in r.items() if k.startswith(('WSI_ID', 'Candidate_ID', 'Candidate_Rank', 'FCOS_', 'Centerness_', 'Matched_GT_ID', 'Candidate_Label', 'Overlap_Category', 'One_to_One_Match', 'Duplicate_Flag', 'Uncertain_Flag', 'M0_', 'M1_', 'M2_', 'M3_', 'M4_'))}
        abmil_rows.append(keep)
    write_csv(AUDIT / 'abmil_candidate_predictions.csv', abmil_rows)
    summary = metrics_from_rows(rows)
    save_confusion(rows, summary)
    make_visualizations(rows, trace, slides)
    build_reports(rows, trace, slide_stats, summary, alignment_rows)

    config = {
        'experiment': 'TLS_Joint_FCOS_E4_ABMIL_Full_Diagnostic_Audit_20261130',
        'scope': {'split': 'Split V2', 'train_wsi': 195, 'val_wsi': len(slides), 'test_used': False, 'val_gt': len(trace), 'candidates': len(rows)},
        'branch': 'fcos/route-b-abmil-20261130',
        'checkpoint': {'joint_fcos_e4': str(JOINT), 'sha256': sha256(JOINT), 'epoch': int(detector_ckpt.get('epoch', 4)), 'checkpoint_config': detector_ckpt.get('config', {})},
        'candidate_interface': {'manifest': str(FINAL / 'final_candidate_manifest.csv'), 'sha256': sha256(FINAL / 'final_candidate_manifest.csv'), 'config': str(FINAL / 'final_candidate_config.yaml'), 'config_sha256': sha256(FINAL / 'final_candidate_config.yaml')},
        'abmil_checkpoints': {name: {'path': str(path), 'sha256': sha256(path)} for name, path in {'M0': STAGE2, 'M1': ABMIL_OUT/'checkpoints/M1_best.pt', 'M3': ABMIL_OUT/'checkpoints/M3_best.pt', 'M4': ABMIL_OUT/'checkpoints/M4_best.pt'}.items()},
        'fusion': {'coefficients': FUSION_COEF.tolist(), 'intercept': FUSION_INTERCEPT, 'threshold': FUSION_THRESHOLD, 'source': str(ABMIL_OUT/'confidence_fusion_results.csv')},
        'source_code': {'model': str(ROOT/'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/single_class_early_training.py'), 'base_model': str(ROOT/'experiments/fcos_adapter_repair_v1/adapter_repair_model.py'), 'masked_fcos': str(ROOT/'experiments/fcos_adapter_repair_v1/support_aware_masked_fcos.py'), 'bag_label': str(ROOT/'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts/build_mil_dataset_e11.py'), 'abmil_script': str(WORK/'final_abmil_optimization_20261130.py')},
        'raw_recovery': {'pure_inference': True, 'raw_fields': ['classification_probability', 'centerness_probability', 'joint_score', 'decoded_box', 'valid_feature_cell'], 'alignment_file': str(AUDIT/'fcos_raw_alignment.csv')},
        'outputs': sorted(str(p.relative_to(AUDIT)) for p in AUDIT.rglob('*') if p.is_file()),
        'notes': ['No model training.', 'No feature extraction.', 'No checkpoint modification.', 'No Test data.', 'Raw WSI image was not available in the supplied audit inputs; visualizations are coordinate overlays.'],
    }
    (AUDIT / 'config_and_hashes.json').write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'audit_dir': str(AUDIT), 'rows': len(rows), 'gt': len(trace), 'summary': summary, 'failure_counts': dict(Counter(r['Failure_Stage'] for r in trace))}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
