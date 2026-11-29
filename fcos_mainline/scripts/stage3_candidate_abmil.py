from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MIL_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil'
DATA = MIL_ROOT / 'mil_data_e11_thr020'
TEST_DATA = MIL_ROOT / 'mil_data_e11_test_thr020'
PREV = MIL_ROOT / 'abmil_optimization_20261128_v3'
OUT = PREV / 'stage3_background_optimization'
STAGE2_CKPT = PREV / 'stage2_bag_augmentation/checkpoints/best.pt'
NAMES = ('Background', 'Primary', 'Secondary')
SEED = 42

sys.path.insert(0, str(MIL_ROOT))
import candidate_abmil_stage1_v1 as s1  # noqa: E402
import candidate_abmil_stage2 as s2  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-12)
    return p, r, f


def classification_metrics(labels: list[int], preds: list[int]) -> dict:
    conf = [[0, 0, 0] for _ in range(3)]
    for y, p in zip(labels, preds):
        conf[int(y)][int(p)] += 1
    per = {}
    recalls = []
    for c, name in enumerate(NAMES):
        tp = conf[c][c]
        fp = sum(conf[r][c] for r in range(3)) - tp
        fn = sum(conf[c]) - tp
        p, r, f = prf(tp, fp, fn)
        per[name] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f}
        recalls.append(r)
    return {
        'n_candidates': len(labels),
        'accuracy': sum(int(y == p) for y, p in zip(labels, preds)) / max(len(labels), 1),
        'balanced_accuracy': float(np.mean(recalls)),
        'confusion_matrix': conf,
        'per_class': per,
        'macro_f1': float(np.mean([x['f1'] for x in per.values()])),
    }


def load_cache(path: Path) -> dict:
    return torch.load(path, map_location='cpu', weights_only=False)


def cache_files(data_dir: Path, split: str) -> list[Path]:
    return sorted((data_dir / 'cache').glob(f'{split}__*.pt'))


def load_feature_data(cache: dict):
    from tlsdet.feature_io import load_patch_data
    return load_patch_data(Path(cache['feature_path']), Path(cache['coords_path']))


def forward_bags(model, bags: list[torch.Tensor], device: torch.device):
    sizes = torch.tensor([len(b) for b in bags], dtype=torch.long, device=device)
    features = torch.cat(bags, 0).to(device, non_blocking=True)
    ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    return model.forward_ragged(features, ids, len(bags)).class_logits


def evaluate_records(model, records: list[dict], device: torch.device, loss_fn, include_uncertain: bool) -> dict:
    selected = records if include_uncertain else [r for r in records if r['kind'] != 'uncertain_background']
    model.eval()
    labels, preds = [], []
    total_loss, total_unweighted = 0.0, 0.0
    unweighted = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for start in range(0, len(selected), 64):
            batch = selected[start:start + 64]
            logits = forward_bags(model, [r['bag'] for r in batch], device)
            y = torch.tensor([r['label'] for r in batch], dtype=torch.long, device=device)
            total_loss += float(loss_fn(logits, y).item()) * len(batch)
            total_unweighted += float(unweighted(logits, y).item()) * len(batch)
            labels.extend(y.cpu().tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
    out = classification_metrics(labels, preds)
    out['loss'] = total_loss / max(len(labels), 1)
    out['unweighted_cross_entropy'] = total_unweighted / max(len(labels), 1)
    out['uncertain_included'] = include_uncertain
    out['true_tls_typing_accuracy'] = true_tls_typing_accuracy(labels, preds)
    out['conditional_typing_accuracy'] = conditional_typing_accuracy(labels, preds)
    return out


def true_tls_typing_accuracy(labels: list[int], preds: list[int]) -> float:
    pos = [(y, p) for y, p in zip(labels, preds) if y > 0]
    return sum(y == p for y, p in pos) / max(len(pos), 1)


def conditional_typing_accuracy(labels: list[int], preds: list[int]) -> float:
    pos = [(y, p) for y, p in zip(labels, preds) if y > 0 and p > 0]
    return sum(y == p for y, p in pos) / max(len(pos), 1)


def build_records_from_cache(data_dir: Path, split: str, include_uncertain: bool, train_use_only: bool = False) -> list[dict]:
    records = []
    for path in cache_files(data_dir, split):
        cache = load_cache(path)
        pdata = load_feature_data(cache)
        features = pdata.features.float().contiguous()
        if features.ndim != 2 or features.shape[1] != 1536 or not torch.isfinite(features).all():
            raise RuntimeError(f'feature integrity failure: {path}')
        for cand in cache['candidates']:
            if train_use_only and not int(cand.get('train_use', 0)):
                continue
            if not include_uncertain and cand['kind'] == 'uncertain_background':
                continue
            ids = torch.tensor(cand['bag_indices'], dtype=torch.long)
            if ids.numel() == 0:
                raise RuntimeError(f'empty Bag: {path} candidate {cand["candidate_id"]}')
            records.append({
                'bag': features.index_select(0, ids).contiguous(),
                'label': int(cand['label']),
                'kind': cand['kind'],
                'split': split,
                'slide_id': cache['slide_id'],
                'candidate_id': int(cand['candidate_id']),
                'box': cand['box'],
                'center': cand['center'],
                'patch_size': float(cache['patch_size']),
            })
    return records


def predict_records(model, records: list[dict], device: torch.device) -> list[dict]:
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            probs = torch.softmax(forward_bags(model, [r['bag'] for r in batch], device), dim=1).cpu().tolist()
            for r, pp in zip(batch, probs):
                rows.append({**{k: r[k] for k in ('slide_id', 'candidate_id', 'label', 'kind')},
                             'background_prob': float(pp[0]), 'primary_prob': float(pp[1]),
                             'secondary_prob': float(pp[2]), 'predicted_class': int(np.argmax(pp)),
                             'foreground_prob': float(pp[1] + pp[2])})
    return rows


def base_weight(record: dict) -> float:
    return (2.0 if int(record['label']) == 2 else 1.0) * (1.0 if record.get('source', 'original') == 'original' else 0.25)


def weighted_choice(pool: list[dict], generator: torch.Generator) -> int:
    weights = torch.tensor([base_weight(x) for x in pool], dtype=torch.double)
    return int(torch.multinomial(weights, 1, replacement=True, generator=generator).item())


def sample_indices(pool: list[dict], n_samples: int, seed: int, hard_ids: set[int] | None = None) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    groups = {c: [i for i, x in enumerate(pool) if int(x['label']) == c] for c in range(3)}
    class_mass = torch.tensor([sum(base_weight(pool[i]) for i in groups[c]) for c in range(3)], dtype=torch.double)
    class_choices = torch.multinomial(class_mass, n_samples, replacement=True, generator=generator).tolist()
    bg_hard = [i for i in groups[0] if hard_ids and i in hard_ids]
    bg_natural = [i for i in groups[0] if i not in set(bg_hard)]
    out = []
    for c in class_choices:
        if c != 0:
            candidates = groups[c]
        elif bg_hard and bg_natural and float(torch.rand((), generator=generator)) < 0.25:
            candidates = bg_hard
        else:
            candidates = bg_natural or bg_hard
        local = weighted_choice([pool[i] for i in candidates], generator)
        out.append(candidates[local])
    return out


def train_epoch(model, pool: list[dict], indices: list[int], device: torch.device, loss_fn, opt) -> float:
    model.train()
    total, n = 0.0, 0
    for start in range(0, len(indices), 64):
        batch = [pool[i] for i in indices[start:start + 64]]
        logits = forward_bags(model, [x['bag'] for x in batch], device)
        y = torch.tensor([x['label'] for x in batch], dtype=torch.long, device=device)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        total += float(loss.item()) * len(batch)
        n += len(batch)
    return total / max(n, 1)


def make_model(ckpt: Path, device: torch.device):
    from tlsdet.model import TLSCandidateMIL
    model = TLSCandidateMIL(input_dim=1536, hidden_dim=256, attention_dim=128, num_classes=3, dropout=0.10).to(device)
    checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint


def save_confusion_csv(path: Path, matrix: list[list[int]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['true/pred', *NAMES])
        for name, row in zip(NAMES, matrix):
            w.writerow([name, *row])


def save_cache_predictions(model, data_dir: Path, split: str, device: torch.device, out_path: Path) -> list[dict]:
    model.eval()
    outputs = []
    with torch.no_grad():
        paths = cache_files(data_dir, split)
        for path in paths:
            cache = load_cache(path)
            pdata = load_feature_data(cache)
            features = pdata.features.float().contiguous()
            candidates = cache['candidates']
            bags = [features[torch.tensor(c['bag_indices'], dtype=torch.long)] for c in candidates]
            rows = []
            for start in range(0, len(bags), 64):
                batch_c = candidates[start:start + 64]
                probs = torch.softmax(forward_bags(model, bags[start:start + 64], device), dim=1).cpu().tolist()
                for c, pp in zip(batch_c, probs):
                    pred = int(np.argmax(pp))
                    rows.append({'candidate_id': int(c['candidate_id']), 'score': float(c['score']), 'label': int(c['label']),
                                 'predicted_class': pred, 'background_prob': float(pp[0]), 'primary_prob': float(pp[1]),
                                 'secondary_prob': float(pp[2]), 'fg_score': float(c['score']) * max(float(pp[1]), float(pp[2])),
                                 'kind': c['kind'], 'box': c['box'], 'center': c['center'], 'matched_gt_id': c['matched_gt_id']})
            outputs.append({'slide_id': cache['slide_id'], 'case_id': cache['case_id'], 'gt_count': cache['gt_count'],
                            'gt_primary': cache['gt_primary'], 'gt_secondary': cache['gt_secondary'], 'candidates': rows})
    out_path.write_text(json.dumps(outputs, ensure_ascii=False), encoding='utf-8')
    return outputs


def hard_negative_mining(train_records: list[dict], device: torch.device, out_dir: Path) -> tuple[set[int], dict]:
    model, ck = make_model(STAGE2_CKPT, device)
    bg = [r for r in train_records if r['label'] == 0 and r['kind'] == 'background']
    predictions = predict_records(model, bg, device)
    ann = s2.annotation_map()
    cache_map = {}
    for path in cache_files(DATA, 'train'):
        cache = load_cache(path)
        cache_map[(cache['slide_id'], int(path.stem.split('__')[1]))] = cache
        for c in cache['candidates']:
            cache_map[(cache['slide_id'], int(c['candidate_id']))] = (cache, c)
    candidates = []
    for row, record in zip(predictions, bg):
        if row['predicted_class'] == 0:
            continue
        cache, cand = cache_map[(record['slide_id'], record['candidate_id'])]
        gt = s2.parse_gt(ann[record['slide_id']])
        x1, y1, x2, y2 = map(float, cand['box'])
        w = max(x2 - x1, float(cache['patch_size'])); h = max(y2 - y1, float(cache['patch_size']))
        expanded = [x1 - 0.5 * w, y1 - 0.5 * h, x2 + 0.5 * w, y2 + 0.5 * h]
        contaminated = any(not (g['bbox'][2] < expanded[0] or g['bbox'][0] > expanded[2] or g['bbox'][3] < expanded[1] or g['bbox'][1] > expanded[3]) for g in gt)
        if contaminated:
            continue
        candidates.append({**row, 'expanded_roi_gt_bbox_overlap': False, 'box': cand['box']})
    candidates.sort(key=lambda x: -x['foreground_prob'])
    per_slide = Counter()
    selected = []
    max_per_slide = 8
    for row in candidates:
        if per_slide[row['slide_id']] >= max_per_slide:
            continue
        selected.append(row); per_slide[row['slide_id']] += 1
        if len(selected) >= max(1, round(len(bg) * 0.25)):
            break
    hard_keys = {(r['slide_id'], r['candidate_id']) for r in selected}
    hard_ids = {i for i, r in enumerate(train_records) if (r['slide_id'], r['candidate_id']) in hard_keys}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'hard_negative_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['rank', 'slide_id', 'candidate_id', 'predicted_class', 'background_prob', 'primary_prob', 'secondary_prob', 'foreground_prob', 'expanded_roi_gt_bbox_overlap', 'box']
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for rank, r in enumerate(selected, 1):
            w.writerow({'rank': rank, **{k: r[k] for k in fields[1:]}})
    summary = {'stage2_checkpoint': str(STAGE2_CKPT), 'stage2_epoch': ck.get('epoch'), 'train_background_records': len(bg),
               'misclassified_background_before_roi_audit': sum(r['predicted_class'] != 0 for r in predictions),
               'roi_contamination_excluded': sum(1 for r in predictions if r['predicted_class'] != 0) - len(candidates),
               'hard_negative_pool': len(selected), 'target_fraction_of_background_budget': 0.25,
               'per_slide_cap': max_per_slide, 'selected_slide_count': len(per_slide)}
    (out_dir / 'hard_negative_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return hard_ids, summary


def run_stage(name: str, pool: list[dict], val_main: list[dict], val_all: list[dict], device: torch.device, hard_ids: set[int] | None, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False); (out_dir / 'checkpoints').mkdir()
    seed_all(SEED)
    model, init_ck = make_model(STAGE2_CKPT, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 1.0], device=device))
    config = {'stage': name, 'architecture': 'TLSCandidateMIL Gated ABMIL unchanged', 'class_order': list(NAMES),
              'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'dropout': 0.1,
              'init_checkpoint': str(STAGE2_CKPT), 'init_epoch': init_ck.get('epoch'), 'class_loss_weights': [1.0, 1.0, 1.0],
              'sampler_weights': {'Background': 1.0, 'Primary': 1.0, 'Secondary': 2.0}, 'augmentation_reused': True,
              'batch_size': 64, 'lr': 3e-5, 'weight_decay': 1e-4, 'seed': SEED, 'max_epochs': 12, 'patience': 3,
              'samples_per_epoch': len([x for x in pool if x.get('source', 'original') == 'original' and x['kind'] != 'uncertain_background']),
              'hard_negative_sampling_fraction_within_background': 0.25 if hard_ids else 0.0,
              'test_used_for_selection': False}
    history = []
    best_score = -1.0; best_epoch = 0; stale = 0
    for epoch in range(0, 13):
        t0 = time.time()
        if epoch > 0:
            indices = sample_indices(pool, config['samples_per_epoch'], SEED + epoch, hard_ids)
            train_loss = train_epoch(model, pool, indices, device, loss_fn, opt)
        else:
            train_loss = None
        val = evaluate_records(model, val_main, device, loss_fn, False)
        val_all_eval = evaluate_records(model, val_all, device, loss_fn, True)
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_main': val, 'val_compatibility_including_uncertain': val_all_eval, 'seconds': time.time() - t0}
        history.append(row)
        score = float(val['macro_f1'])
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best_score, 'config': config}, out_dir / 'checkpoints/last.pt')
        print(json.dumps({'stage': name, 'epoch': epoch, 'train_loss': train_loss, 'val_macro_f1': score,
                          'val_background_recall': val['per_class']['Background']['recall'],
                          'val_background_f1': val['per_class']['Background']['f1'],
                          'val_primary_recall': val['per_class']['Primary']['recall'],
                          'val_secondary_recall': val['per_class']['Secondary']['recall'],
                          'seconds': row['seconds']}), flush=True)
        if score > best_score + 1e-7:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best_score, 'config': config}, out_dir / 'checkpoints/best.pt')
        elif epoch > 0:
            stale += 1
        if epoch > 0 and stale >= 3:
            break
    best_model, best_ck = make_model(out_dir / 'checkpoints/best.pt', device)
    main = evaluate_records(best_model, val_main, device, loss_fn, False)
    all_eval = evaluate_records(best_model, val_all, device, loss_fn, True)
    (out_dir / 'train_history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'val_metrics.json').write_text(json.dumps({'best_epoch': best_ck.get('epoch'), 'main': main,
        'compatibility_including_uncertain': all_eval, 'test_used_for_selection': False}, ensure_ascii=False, indent=2), encoding='utf-8')
    save_confusion_csv(out_dir / 'confusion_matrix.csv', main['confusion_matrix'])
    s1.save_confusion_png(out_dir / 'confusion_matrix.png', main['confusion_matrix'], f'{name} Val')
    val_outputs = save_cache_predictions(best_model, DATA, 'val', device, out_dir / 'val_outputs.json')
    (out_dir / 'provenance.json').write_text(json.dumps({'init_checkpoint': str(STAGE2_CKPT), 'stage2_epoch': init_ck.get('epoch'),
        'test_used_for_selection': False, 'n_val_wsi': len(val_outputs), 'hard_negative_pool_ids': len(hard_ids or set())}, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'name': name, 'dir': out_dir, 'checkpoint': out_dir / 'checkpoints/best.pt', 'best_epoch': best_ck.get('epoch'),
            'main': main, 'all': all_eval, 'history': history}


def load_historical_metrics() -> dict:
    def load(p):
        data = json.loads(p.read_text(encoding='utf-8'))
        return {'main': data['main'], 'best_epoch': data.get('best_epoch', 'historical')}
    return {'Stage 1': load(PREV / 'stage1_secondary_oversampling/val_metrics.json'),
            'Stage 2': load(PREV / 'stage2_bag_augmentation/val_metrics.json')}


def load_stage_result(name: str, stage_dir: Path) -> dict:
    data = json.loads((stage_dir / 'val_metrics.json').read_text(encoding='utf-8'))
    history = json.loads((stage_dir / 'train_history.json').read_text(encoding='utf-8'))
    return {'name': name, 'dir': stage_dir, 'checkpoint': stage_dir / 'checkpoints/best.pt',
            'best_epoch': data.get('best_epoch'), 'main': data['main'],
            'all': data.get('compatibility_including_uncertain'), 'history': history}


def system_metrics(outputs: list[dict], recs: dict, threshold: float | None = None) -> tuple[dict, list[dict]]:
    sys.path.insert(0, str(ROOT / 'experiments/stage2_mil_v2_hard_background'))
    from evaluate_mil_v2_system import match, parse_gt, prf
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80] if threshold is None else [threshold]
    all_rows, aggregates = [], []
    for th in thresholds:
        per = []
        for slide in outputs:
            gt = parse_gt(recs[slide['slide_id']].annotation_dir)
            preds = [p for p in slide['candidates'] if int(p['predicted_class']) != 0 and float(p['fg_score']) >= th]
            tp, fp, fn, cs = match(gt, preds)
            gt1 = sum(g['class_id'] == 1 for g in gt); gt2 = sum(g['class_id'] == 2 for g in gt)
            pred1 = sum(int(p['predicted_class']) == 1 for p in preds); pred2 = sum(int(p['predicted_class']) == 2 for p in preds)
            per.append({'threshold': th, 'slide_id': slide['slide_id'], 'gt_total': len(gt), 'pred_total': len(preds), 'tp': tp, 'fp': fp, 'fn': fn,
                        'gt_primary': gt1, 'gt_secondary': gt2, 'pred_primary': pred1, 'pred_secondary': pred2,
                        'primary_abs_error': abs(pred1 - gt1), 'secondary_abs_error': abs(pred2 - gt2), 'total_abs_error': abs(len(preds) - len(gt)),
                        'joint_count_exact': int(pred1 == gt1 and pred2 == gt2), 'primary_tp': cs[1][0], 'primary_fp': cs[1][1], 'primary_fn': cs[1][2],
                        'secondary_tp': cs[2][0], 'secondary_fp': cs[2][1], 'secondary_fn': cs[2][2]})
        tp = sum(x['tp'] for x in per); fp = sum(x['fp'] for x in per); fn = sum(x['fn'] for x in per); p, r, f = prf(tp, fp, fn)
        p1, r1, f1 = prf(sum(x['primary_tp'] for x in per), sum(x['primary_fp'] for x in per), sum(x['primary_fn'] for x in per))
        p2, r2, f2 = prf(sum(x['secondary_tp'] for x in per), sum(x['secondary_fp'] for x in per), sum(x['secondary_fn'] for x in per))
        n = len(per)
        aggregates.append({'threshold': th, 'n_wsi': n, 'gt_total': sum(x['gt_total'] for x in per), 'pred_total': sum(x['pred_total'] for x in per), 'tp': tp, 'fp': fp, 'fn': fn,
                           'precision': p, 'recall': r, 'f1': f, 'primary_precision': p1, 'primary_recall': r1, 'primary_f1': f1,
                           'secondary_precision': p2, 'secondary_recall': r2, 'secondary_f1': f2,
                           'primary_count_mae': sum(x['primary_abs_error'] for x in per) / max(n, 1), 'secondary_count_mae': sum(x['secondary_abs_error'] for x in per) / max(n, 1),
                           'total_count_mae': sum(x['total_abs_error'] for x in per) / max(n, 1), 'joint_count_exact_accuracy': sum(x['joint_count_exact'] for x in per) / max(n, 1),
                           'center_precision': p, 'center_recall': r, 'center_f1': f, 'fp_per_wsi': fp / max(n, 1)})
        all_rows.extend(per)
    chosen = min(aggregates, key=lambda x: (x['total_count_mae'], -x['f1']))
    return {'selection_metric': 'Validation Total Count MAE, tie-break Overall F1', 'selected_threshold': chosen['threshold'], 'selected_validation': chosen,
            'validation_f1_optimum': max(aggregates, key=lambda x: x['f1']), 'test_used_for_selection': False, 'threshold_sweep': aggregates}, all_rows


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def test_candidate_metrics(outputs: list[dict]) -> tuple[dict, list[dict]]:
    labels, preds = [], []
    per_wsi = []
    for slide in outputs:
        rows = [c for c in slide['candidates'] if c['kind'] != 'uncertain_background']
        ys = [int(c['label']) for c in rows]; ps = [int(c['predicted_class']) for c in rows]
        m = classification_metrics(ys, ps); m['slide_id'] = slide['slide_id']; m['true_tls_typing_accuracy'] = true_tls_typing_accuracy(ys, ps); m['conditional_typing_accuracy'] = conditional_typing_accuracy(ys, ps); per_wsi.append(m)
        labels.extend(ys); preds.extend(ps)
    main = classification_metrics(labels, preds); main['true_tls_typing_accuracy'] = true_tls_typing_accuracy(labels, preds); main['conditional_typing_accuracy'] = conditional_typing_accuracy(labels, preds)
    all_labels, all_preds = [], []
    for slide in outputs:
        for c in slide['candidates']:
            all_labels.append(int(c['label'])); all_preds.append(int(c['predicted_class']))
    main['compatibility_including_uncertain'] = classification_metrics(all_labels, all_preds)
    main['n_wsi'] = len(outputs)
    return main, per_wsi


def load_recs() -> dict:
    sys.path.insert(0, str(ROOT / 'src'))
    from tlsdet.dataset import read_manifest
    V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
    recs = {}
    for split in ('train', 'val', 'test'):
        for r in read_manifest(V2 / f'manifests/{split}.csv', ROOT): recs[r.slide_id] = r
    return recs


def write_comparison(results: dict, selected: str, final_test: dict, system_test: dict, hard_summary: dict, out: Path) -> None:
    lines = ['# TLS Candidate-level ABMIL Stage 3 comparison', '', 'This report continues the FCOS mainline with frozen Single E11 FCOS and unchanged Gated ABMIL architecture.', '',
             '## Validation comparison (Uncertain excluded)', '', '| Model | Macro F1 | BG Recall | BG F1 | Primary Recall | Secondary Recall | Best Epoch |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in results.items():
        m = r['main']; lines.append(f"| {name} | {m['macro_f1']:.4f} | {m['per_class']['Background']['recall']:.4f} | {m['per_class']['Background']['f1']:.4f} | {m['per_class']['Primary']['recall']:.4f} | {m['per_class']['Secondary']['recall']:.4f} | {r.get('best_epoch', 'historical')} |")
    lines += ['', f'Final model selected: **{selected}**.', '', '## Stage 3B hard-negative audit', '']
    for k, v in hard_summary.items(): lines.append(f'- `{k}`: `{v}`')
    lines += ['', '## Final Test candidate-level ABMIL', '', f'- Test is the fixed historical 29-WSI test split reused from the previous FCOS/ABMIL evaluation; it is not a new independent cohort.', f'- Selected model: `{selected}`', f'- Macro F1: `{final_test["macro_f1"]:.4f}`', f'- Accuracy: `{final_test["accuracy"]:.4f}`', f'- Balanced Accuracy: `{final_test["balanced_accuracy"]:.4f}`', f'- True TLS typing accuracy: `{final_test["true_tls_typing_accuracy"]:.4f}`', f'- Conditional Primary/Secondary typing accuracy after excluding predicted Background: `{final_test["conditional_typing_accuracy"]:.4f}`', f'- Confusion matrix BG/Primary/Secondary: `{final_test["confusion_matrix"]}`', '', '## Final Test full FCOS + ABMIL system', '']
    for k in ('threshold', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'primary_f1', 'secondary_f1', 'primary_count_mae', 'secondary_count_mae', 'total_count_mae', 'joint_count_exact_accuracy', 'fp_per_wsi'):
        if k in system_test: lines.append(f'- `{k}`: `{system_test[k]}`')
    lines += ['', '## Decision', '', '- Stage 3A and Stage 3B were initialized independently from Stage 2 best Epoch 14.', '- Selection used Validation only. Test was opened once after the final model and threshold were frozen.', '- If Stage 3 does not improve background rejection without materially reducing TLS recalls, retain Stage 2 and move on to FCOS high-recall optimization.', '']
    (out / 'experiment_comparison.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    resume = False
    if OUT.exists() and any(OUT.iterdir()):
        stage3a_dir = OUT / 'stage3a_background_loss_weight'
        stage3b_dir = OUT / 'stage3b_hard_negative_mining'
        final_complete = (OUT / 'final_test/system_metrics.json').exists() and (OUT / 'provenance.json').exists()
        if (stage3a_dir / 'val_metrics.json').exists() and (stage3b_dir / 'val_metrics.json').exists() and not final_complete:
            resume = True
        else:
            raise RuntimeError(f'output already exists; refusing to overwrite: {OUT}')
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if resume:
        stage3a = load_stage_result('Stage 3A Background Loss Weight 1.0', OUT / 'stage3a_background_loss_weight')
        stage3b = load_stage_result('Stage 3B Hard Negative Mining', OUT / 'stage3b_hard_negative_mining')
        aug_summary = json.loads((OUT / 'augmentation_rebuild_summary.json').read_text(encoding='utf-8'))
        hard_summary = json.loads((OUT / 'hard_negative_summary.json').read_text(encoding='utf-8'))
    else:
        seed_all(SEED)
        train_records = s1.build_records('train', include_uncertain=False)[0]
        val_main = s1.build_records('val', include_uncertain=False)[0]
        val_all = s1.build_records('val', include_uncertain=True)[0]
        # Stage 2 did not serialize augmented tensors. Rebuild its documented augmentation once in a new directory.
        rebuild_dir = OUT / 'reconstructed_stage2_augmentation'
        rebuild_dir.mkdir()
        s2.OUT = rebuild_dir
        seed_all(SEED)
        augmented, aug_summary = s2.build_augmented_records()
        pool = [{'source': 'original', **r} for r in train_records] + augmented
        (OUT / 'augmentation_rebuild_summary.json').write_text(json.dumps(aug_summary, ensure_ascii=False, indent=2), encoding='utf-8')
        hard_ids, hard_summary = hard_negative_mining(train_records, device, OUT)
        stage3a = run_stage('Stage 3A Background Loss Weight 1.0', pool, val_main, val_all, device, None, OUT / 'stage3a_background_loss_weight')
        # Original records occupy the first len(train_records) positions in pool, so the
        # mined indices can be passed directly without a second training pass.
        stage3b = run_stage('Stage 3B Hard Negative Mining', pool, val_main, val_all, device, set(hard_ids), OUT / 'stage3b_hard_negative_mining')
    results = load_historical_metrics()
    results['Stage 3A'] = stage3a
    results['Stage 3B'] = stage3b
    s2m = results['Stage 2']['main']
    candidates = [stage3a, stage3b]
    eligible = [r for r in candidates if r['main']['per_class']['Background']['recall'] >= s2m['per_class']['Background']['recall'] + 0.05
                and r['main']['per_class']['Background']['f1'] >= s2m['per_class']['Background']['f1']
                and r['main']['per_class']['Primary']['recall'] >= s2m['per_class']['Primary']['recall'] - 0.03
                and r['main']['per_class']['Secondary']['recall'] >= s2m['per_class']['Secondary']['recall'] - 0.03]
    if eligible:
        final = max(eligible, key=lambda r: (r['main']['macro_f1'], r['main']['per_class']['Background']['f1']))
    else:
        final = {'name': 'Stage 2', 'checkpoint': STAGE2_CKPT, 'main': s2m, 'best_epoch': 14, 'dir': PREV / 'stage2_bag_augmentation'}
    final_name = final['name']
    recs = load_recs()
    final_dir = OUT / 'final_test'
    final_dir.mkdir(exist_ok=True)
    final_model, final_ck = make_model(final['checkpoint'], device)
    if (final_dir / 'test_outputs.json').exists():
        test_outputs = json.loads((final_dir / 'test_outputs.json').read_text(encoding='utf-8'))
    else:
        test_outputs = save_cache_predictions(final_model, TEST_DATA, 'test', device, final_dir / 'test_outputs.json')
    test_metrics, per_wsi = test_candidate_metrics(test_outputs)
    (final_dir / 'test_abmil_metrics.json').write_text(json.dumps({'selected_model': final_name, 'checkpoint': str(final['checkpoint']), 'checkpoint_epoch': final_ck.get('epoch'), 'test_reused_fixed_29_wsi': True, 'metrics': test_metrics}, ensure_ascii=False, indent=2), encoding='utf-8')
    write_rows(final_dir / 'test_abmil_per_wsi.csv', per_wsi)
    if (final_dir / 'final_val_outputs.json').exists():
        val_outputs = json.loads((final_dir / 'final_val_outputs.json').read_text(encoding='utf-8'))
    else:
        val_outputs = save_cache_predictions(final_model, DATA, 'val', device, final_dir / 'final_val_outputs.json')
    val_system, val_rows = system_metrics(val_outputs, recs)
    threshold = float(val_system['selected_threshold'])
    final_system, final_system_rows = system_metrics(test_outputs, recs, threshold=threshold)
    final_system_selected = {k: v for k, v in final_system['selected_validation'].items() if k != 'threshold'}
    final_system_selected['threshold'] = threshold
    (final_dir / 'system_metrics.json').write_text(json.dumps({'selected_model': final_name, 'threshold_frozen_from_validation': threshold, 'validation': val_system['selected_validation'], 'test': final_system_selected, 'test_reused_fixed_29_wsi': True}, ensure_ascii=False, indent=2), encoding='utf-8')
    write_rows(final_dir / 'system_test_per_wsi.csv', final_system_rows)
    write_rows(final_dir / 'system_val_per_wsi.csv', val_rows)
    # System validation sweeps for the two new models are kept separate for auditability.
    for r in (stage3a, stage3b):
        outs = json.loads((r['dir'] / 'val_outputs.json').read_text(encoding='utf-8'))
        sm, rows = system_metrics(outs, recs)
        sd = OUT / ('system_stage3a' if r is stage3a else 'system_stage3b'); sd.mkdir()
        (sd / 'system_metrics.json').write_text(json.dumps(sm, ensure_ascii=False, indent=2), encoding='utf-8'); write_rows(sd / 'system_per_wsi.csv', rows)
    results_for_report = {k: v for k, v in results.items()}
    write_comparison(results_for_report, final_name, test_metrics, final_system_selected, hard_summary, OUT)
    (OUT / 'provenance.json').write_text(json.dumps({'stage': 'Stage 3 Background Recognition and Generalization', 'device': str(device), 'seed': SEED,
        'data': str(DATA), 'test_data': str(TEST_DATA), 'stage2_checkpoint': str(STAGE2_CKPT), 'stage2_augmentation_rebuilt': True,
        'augmentation_summary': aug_summary, 'hard_negative_summary': hard_summary, 'selected_model': final_name,
        'selected_checkpoint': str(final['checkpoint']), 'validation_threshold': threshold, 'test_used_once_after_selection': True}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'completed', 'selected_model': final_name, 'stage3a_best_epoch': stage3a['best_epoch'], 'stage3b_best_epoch': stage3b['best_epoch'],
                      'stage3a_val': stage3a['main'], 'stage3b_val': stage3b['main'], 'test_abmil': test_metrics, 'test_system': final_system_selected}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
