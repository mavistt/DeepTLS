from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MANIFEST = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130/region_augmented_train_manifest.csv'
RAW_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
FINAL_VAL_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7/final_candidate_manifest.csv'
STAGE2 = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
M1_CONFIG = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_abmil_config.yaml'
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts'))
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import TLSCandidateMIL  # noqa: E402
from build_mil_dataset_e11 import candidate_label  # noqa: E402

NAMES = {0: 'Background', 1: 'Primary', 2: 'Secondary'}
CLASS_W = torch.tensor([0.5, 1.0, 1.0], dtype=torch.float32)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(spec: str) -> torch.device:
    if spec.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f'requested {spec}, but CUDA is unavailable; refusing CPU fallback')
        requested = torch.device(spec)
        index = 0 if requested.index is None else int(requested.index)
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise RuntimeError(f'requested {spec}, but only {count} CUDA devices are visible')
        torch.cuda.set_device(index)
        return requested
    if spec == 'cpu':
        return torch.device('cpu')
    raise ValueError(f'unsupported device specification: {spec!r}; use cpu or cuda:<index>')


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_cache(split: str) -> list[dict]:
    return [torch.load(p, map_location='cpu', weights_only=False)
            for p in sorted((RAW_ROOT / split).glob('*.pt'))]


class ManifestAwareBagDataset:
    """Manifest -> frozen raw-cache paths -> existing Feature rows.

    The Bag is never regenerated: `bag_indices` comes directly from the
    Region-Augmented manifest. Features are loaded once per WSI and reused.
    """

    def __init__(self, manifest_path: Path, raw_slides: list[dict]):
        self.manifest_path = manifest_path
        all_rows = list(csv.DictReader(manifest_path.open(encoding='utf-8', newline='')))
        self.excluded_rows = [r for r in all_rows if r.get('training_use') != '1' or r.get('uncertain') == '1']
        self.rows = [r for r in all_rows if r.get('training_use') == '1' and r.get('uncertain') != '1']
        self.slides = {str(x['slide_id']): x for x in raw_slides}
        self.feature_cache: dict[str, torch.Tensor] = {}
        self.load_count: Counter[str] = Counter()
        self.records = []
        for row in self.rows:
            sid = str(row['slide_id'])
            if sid not in self.slides:
                raise KeyError(f'Manifest WSI missing from raw Train cache: {sid}')
            r = dict(row)
            r['label'] = int(row['label'])
            r['sample_weight'] = 1.0
            self.records.append(r)
        self._assign_sampling_weights()

    def _assign_sampling_weights(self) -> None:
        pos = [float(r['detector_score']) for r in self.records
               if r['label'] > 0 and r.get('source') == 'real_fcos_proposal' and r.get('detector_score') not in ('', None)]
        bg = [float(r['detector_score']) for r in self.records
              if r['label'] == 0 and r.get('detector_score') not in ('', None)]
        p25 = float(np.quantile(pos, .25)) if pos else 0.0
        p75 = float(np.quantile(pos, .75)) if pos else 1.0
        b75 = float(np.quantile(bg, .75)) if bg else 1.0
        self.sampling_reference = {'positive_q25': p25, 'positive_q75': p75, 'background_q75': b75}
        for r in self.records:
            # GT-derived proposals have no detector score and remain weight 1.0.
            if r.get('source') == 'gt_derived_proposal' or r.get('detector_score', '') in ('', None):
                r['sampling_stratum'] = 'gt_derived_or_missing_score'
                r['sample_weight'] = 1.0
                continue
            score = float(r['detector_score'])
            if r['label'] > 0:
                r['sampling_stratum'] = 'hard_positive' if score <= p25 else ('easy_positive' if score >= p75 else 'mid_positive')
            else:
                r['sampling_stratum'] = 'hard_negative' if score >= b75 else 'background'
            r['sample_weight'] = 1.5 if r['sampling_stratum'] in ('hard_positive', 'hard_negative') else 1.0

    def features(self, slide_id: str) -> torch.Tensor:
        sid = str(slide_id)
        if sid not in self.feature_cache:
            slide = self.slides[sid]
            pd = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
            if tuple(pd.features.shape[1:]) != (1536,):
                raise ValueError(f'{sid}: expected [N,1536], got {tuple(pd.features.shape)}')
            self.feature_cache[sid] = pd.features.float().contiguous()
            self.load_count[sid] += 1
        return self.feature_cache[sid]

    def bag(self, row: dict) -> torch.Tensor:
        feats = self.features(row['slide_id'])
        ids = torch.tensor(json.loads(row['bag_indices']), dtype=torch.long)
        if ids.numel() == 0:
            raise ValueError(f'empty Bag: {row["slide_id"]}/{row["proposal_id"]}')
        if int(ids.min()) < 0 or int(ids.max()) >= len(feats):
            raise IndexError(f'index out of range: {row["slide_id"]}/{row["proposal_id"]}')
        if int(row['bag_size']) != len(ids):
            raise ValueError(f'bag_size mismatch: {row["slide_id"]}/{row["proposal_id"]}')
        return feats.index_select(0, ids).contiguous()

    def validate_all_bags(self) -> list[dict]:
        audit = []
        for row in self.records:
            out = {'slide_id': row['slide_id'], 'proposal_id': row['proposal_id'], 'label': row['label'],
                   'label_name': row['label_name'], 'source': row['source'], 'status': 'PASS', 'error': ''}
            try:
                bag = self.bag(row)
                out.update({'feature_rows': len(self.features(row['slide_id'])), 'feature_dim': self.features(row['slide_id']).shape[1],
                            'bag_size_manifest': int(row['bag_size']), 'bag_size_loaded': len(bag),
                            'feature_path': str(self.slides[row['slide_id']]['feature_path']),
                            'coords_path': str(self.slides[row['slide_id']]['coords_path'])})
            except Exception as exc:  # noqa: BLE001
                out['status'] = 'ERROR'
                out['error'] = f'{type(exc).__name__}: {exc}'
            audit.append(out)
        return audit

    def weighted_indices(self, budget: int, seed: int = 42) -> list[int]:
        rng = random.Random(seed)
        weights = [float(r['sample_weight']) for r in self.records]
        return rng.choices(range(len(self.records)), weights=weights, k=budget)


def ragged_forward(model: TLSCandidateMIL, bags: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    sizes = torch.tensor([len(b) for b in bags], dtype=torch.long, device=device)
    feats = torch.cat(bags, dim=0).to(device)
    bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    return model.forward_ragged(feats, bag_ids, len(bags)).class_logits


def load_stage2(device: torch.device) -> TLSCandidateMIL:
    model = TLSCandidateMIL(1536, 256, 128, 3, .10).to(device)
    checkpoint = torch.load(STAGE2, map_location=device, weights_only=False)
    state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model


def build_validation_records(raw_val: list[dict]) -> tuple[list[dict], dict]:
    rows = list(csv.DictReader(FINAL_VAL_MANIFEST.open(encoding='utf-8', newline='')))
    by_sid = {str(x['slide_id']): x for x in raw_val}
    records = []
    errors = []
    for row in rows:
        sid = str(row['slide_id'])
        if sid not in by_sid:
            errors.append(f'missing raw val slide {sid}')
            continue
        if 'gt' in row.get('candidate_source', '').lower() or 'derived' in row.get('candidate_source', '').lower():
            errors.append(f'GT-derived validation source: {row["candidate_source"]}')
        slide = by_sid[sid]
        center = [float(row['center_x']), float(row['center_y'])]
        label, matched, kind = candidate_label(center, slide['gt'], float(slide['patch_size']))
        records.append({'split': 'val', 'slide_id': sid, 'candidate_id': row['candidate_id'],
                        'candidate_source': row['candidate_source'], 'native_score': row['native_score'],
                        'center': center, 'box': [float(row[x]) for x in ('box_x1', 'box_y1', 'box_x2', 'box_y2')],
                        'bag_indices': ast.literal_eval(row['bag_indices']), 'bag_size': int(row['bag_size']),
                        'feature_path': slide['feature_path'], 'coords_path': slide['coords_path'],
                        'gt_count': len(slide.get('gt', [])), 'label': int(label), 'matched_gt_id': matched, 'kind': kind,
                        'gt': slide.get('gt', []), 'patch_size': float(slide['patch_size'])})
    expected_gt = sum(len(x.get('gt', [])) for x in raw_val)
    meta = {'rows': len(rows), 'records': len(records), 'slides': len({r['slide_id'] for r in records}),
            'raw_val_slides': len(raw_val), 'raw_val_gt': expected_gt, 'errors': errors,
            'source_counts': dict(Counter(r['candidate_source'] for r in records))}
    return records, meta


def load_record_bag(row: dict, slide_map: dict[str, dict], cache: dict[str, torch.Tensor]) -> torch.Tensor:
    sid = str(row['slide_id'])
    if sid not in cache:
        slide = slide_map[sid]
        cache[sid] = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path'])).features.float().contiguous()
    feats = cache[sid]
    ids = torch.tensor(row['bag_indices'], dtype=torch.long) if isinstance(row['bag_indices'], list) else torch.tensor(json.loads(row['bag_indices']), dtype=torch.long)
    if ids.numel() == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(feats):
        raise IndexError(f'validation Bag index invalid: {sid}/{row["candidate_id"]}')
    if int(row['bag_size']) != len(ids):
        raise ValueError(f'validation Bag size mismatch: {sid}/{row["candidate_id"]}')
    return feats.index_select(0, ids).contiguous()


def run_validation(model: TLSCandidateMIL, records: list[dict], slide_map: dict[str, dict], device: torch.device, batch_size: int = 64) -> list[dict]:
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            bags = [load_record_bag(r, slide_map, cache) for r in batch]
            logits = ragged_forward(model, bags, device)
            probs = logits.softmax(dim=1).cpu().tolist()
            for row, p in zip(batch, probs):
                outputs.append({'slide_id': row['slide_id'], 'candidate_id': row['candidate_id'], 'label': row['label'],
                                'label_name': NAMES[row['label']], 'kind': row['kind'], 'matched_gt_id': row['matched_gt_id'],
                                'center': row['center'], 'native_score': row['native_score'], 'p_background': p[0],
                                'p_primary': p[1], 'p_secondary': p[2], 'p_tls': p[1] + p[2],
                                'pred_class': int(np.argmax(p)), 'pred_class_name': NAMES[int(np.argmax(p))]})
    return outputs


def candidate_metrics(outputs: list[dict]) -> dict:
    labels = [int(x['label']) for x in outputs]
    preds = [int(x['pred_class']) for x in outputs]
    matrix = [[sum(y == i and p == j for y, p in zip(labels, preds)) for j in range(3)] for i in range(3)]
    per_class = []
    for cls in range(3):
        tp = matrix[cls][cls]; fp = sum(matrix[i][cls] for i in range(3) if i != cls); fn = sum(matrix[cls][j] for j in range(3) if j != cls)
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class.append({'class': NAMES[cls], 'precision': precision, 'recall': recall, 'f1': f1, 'support': sum(y == cls for y in labels)})
    true_ps = [(y, p) for y, p in zip(labels, preds) if y in (1, 2)]
    conditional = sum(y == p for y, p in true_ps if p in (1, 2)) / max(sum(p in (1, 2) for _, p in true_ps), 1)
    macro = float(np.mean([x['f1'] for x in per_class]))
    tls_true = np.asarray([int(y > 0) for y in labels]); tls_score = np.asarray([float(x['p_tls']) for x in outputs])
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        auroc = float(roc_auc_score(tls_true, tls_score)); auprc = float(average_precision_score(tls_true, tls_score))
    except Exception:
        auroc = None; auprc = None
    return {'n': len(outputs), 'confusion_matrix': matrix, 'macro_f1': macro, 'per_class': per_class,
            'conditional_primary_secondary_accuracy': conditional, 'tls_vs_background_auroc': auroc, 'tls_vs_background_auprc': auprc}


def select_validation_threshold(outputs: list[dict]) -> float:
    best = (0.0, 0.5)
    for threshold in np.arange(.10, .91, .05):
        chosen = [x for x in outputs if x['pred_class'] in (1, 2) and x['p_tls'] >= threshold]
        tp = sum(x['label'] == x['pred_class'] and x['label'] in (1, 2) for x in chosen)
        fp = len(chosen) - tp
        fn = sum(x['label'] in (1, 2) for x in outputs) - tp
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best[0]: best = (f1, float(threshold))
    return best[1]


def system_metrics(outputs: list[dict], raw_val: list[dict], threshold: float) -> tuple[dict, list[dict]]:
    by_sid = defaultdict(list)
    for out in outputs: by_sid[out['slide_id']].append(out)
    per_wsi = []; total_tp = total_fp = total_fn = 0
    for slide in raw_val:
        sid = str(slide['slide_id']); gt = slide.get('gt', []); used = set(); tp = fp = 0
        chosen = [x for x in by_sid[sid] if x['pred_class'] in (1, 2) and x['p_tls'] >= threshold]
        for out in sorted(chosen, key=lambda x: -x['p_tls']):
            candidates = [(math.dist(out['center'], g['center']), i) for i, g in enumerate(gt) if i not in used and int(g['class_id']) == int(out['pred_class'])]
            if candidates and min(candidates)[0] <= 2.0 * float(slide['patch_size']):
                _, idx = min(candidates); used.add(idx); tp += 1
            else: fp += 1
        fn = len(gt) - len(used); total_tp += tp; total_fp += fp; total_fn += fn
        true_counts = Counter(int(g['class_id']) for g in gt); pred_counts = Counter(x['pred_class'] for x in chosen)
        per_wsi.append({'slide_id': sid, 'gt_count': len(gt), 'pred_count': len(chosen), 'tp': tp, 'fp': fp, 'fn': fn,
                        'primary_true': true_counts[1], 'secondary_true': true_counts[2], 'primary_pred': pred_counts[1], 'secondary_pred': pred_counts[2],
                        'primary_count_abs_error': abs(true_counts[1] - pred_counts[1]), 'secondary_count_abs_error': abs(true_counts[2] - pred_counts[2]),
                        'total_count_abs_error': abs(len(gt) - len(chosen))})
    precision = total_tp / max(total_tp + total_fp, 1); recall = total_tp / max(total_tp + total_fn, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    summary = {'threshold': threshold, 'tp': total_tp, 'fp': total_fp, 'fn': total_fn, 'precision': precision, 'recall': recall, 'f1': f1,
               'fp_per_wsi': total_fp / max(len(raw_val), 1), 'primary_count_mae': float(np.mean([x['primary_count_abs_error'] for x in per_wsi])),
               'secondary_count_mae': float(np.mean([x['secondary_count_abs_error'] for x in per_wsi])), 'total_count_mae': float(np.mean([x['total_count_abs_error'] for x in per_wsi]))}
    return summary, per_wsi


def train_formal(args, dataset: ManifestAwareBagDataset, raw_val: list[dict], validation_records: list[dict]) -> None:
    device = resolve_device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); (out / 'checkpoints').mkdir(exist_ok=True)
    model = load_stage2(device); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    (out / 'training_config.json').write_text(json.dumps({'dry_run': False, 'manifest': str(MANIFEST), 'stage2': str(STAGE2), 'batch_size': args.batch_size, 'epoch_budget': args.epoch_budget, 'max_epochs': args.max_epochs, 'patience': args.patience, 'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'class_weights': [0.5, 1.0, 1.0], 'gradient_clip': 10.0}, 'sampling_reference': dataset.sampling_reference, 'sampling_rule': 'M1 hard positive/hard negative weight=1.5; GT-derived and other rows weight=1.0; no Secondary oversampling', 'test_used': False}, indent=2), encoding='utf-8')
    (out / 'provenance.json').write_text(json.dumps({'manifest_sha256': sha256(MANIFEST), 'stage2_sha256': sha256(STAGE2), 'm1_config_sha256': sha256(M1_CONFIG), 'final_validation_manifest_sha256': sha256(FINAL_VAL_MANIFEST), 'test_used': False, 'feature_extraction': False, 'score_fusion': False}, indent=2), encoding='utf-8')
    best_f1 = -1.0; stale = 0; history = []
    raw_val_map = {str(x['slide_id']): x for x in raw_val}
    for epoch in range(1, args.max_epochs + 1):
        indices = dataset.weighted_indices(args.epoch_budget, args.seed + epoch); random.Random(args.seed + epoch).shuffle(indices); model.train(); loss_sum = 0.0; seen = 0
        for start in range(0, len(indices), args.batch_size):
            batch = [dataset.records[i] for i in indices[start:start + args.batch_size]]
            bags = [dataset.bag(r) for r in batch]; logits = ragged_forward(model, bags, device); labels = torch.tensor([r['label'] for r in batch], dtype=torch.long, device=device)
            weights = torch.tensor([float(r['sample_weight']) for r in batch], dtype=torch.float32, device=device)
            loss = (F.cross_entropy(logits, labels, weight=CLASS_W.to(device), reduction='none') * weights).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); optimizer.step()
            loss_sum += float(loss.detach()) * len(batch); seen += len(batch)
        outputs = run_validation(model, validation_records, raw_val_map, device, args.batch_size); cm = candidate_metrics(outputs); threshold = select_validation_threshold(outputs); sm, _ = system_metrics(outputs, raw_val, threshold)
        history.append({'epoch': epoch, 'train_loss': loss_sum / max(seen, 1), 'val_macro_f1': cm['macro_f1'], 'val_system_f1': sm['f1'], 'val_threshold': threshold})
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'history': history, 'init': str(STAGE2)}, out / 'checkpoints/last.pt')
        if cm['macro_f1'] > best_f1:
            best_f1 = cm['macro_f1']; stale = 0; torch.save({'model': model.state_dict(), 'epoch': epoch, 'history': history, 'init': str(STAGE2)}, out / 'checkpoints/best.pt')
        else:
            stale += 1
        if stale >= args.patience: break
    best_checkpoint = torch.load(out / 'checkpoints/best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint['model'], strict=True)
    outputs = run_validation(model, validation_records, raw_val_map, device, args.batch_size); cm = candidate_metrics(outputs); threshold = select_validation_threshold(outputs); sm, per_wsi = system_metrics(outputs, raw_val, threshold)
    write_csv(out / 'training_history.csv', history); write_csv(out / 'validation_predictions.csv', outputs); (out / 'candidate_metrics.json').write_text(json.dumps(cm, indent=2), encoding='utf-8'); (out / 'system_metrics.json').write_text(json.dumps(sm, indent=2), encoding='utf-8'); write_csv(out / 'per_wsi_metrics.csv', per_wsi); write_csv(out / 'model_comparison.csv', [{'model': 'Region-Augmented', **sm, 'candidate_macro_f1': cm['macro_f1']}])
    (out / 'training_report.md').write_text('# Region-Augmented Gated ABMIL formal training\n\nFormal training completed. See JSON/CSV outputs for validation metrics.\n', encoding='utf-8')


def write_preflight(args, dataset, raw_train, raw_val, validation_records, val_meta, model, audit, errors, warnings) -> None:
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / 'manifest_loader_audit.csv', audit)
    val_audit = [{'slide_id': r['slide_id'], 'candidate_id': r['candidate_id'], 'bag_size': r['bag_size'],
                  'bag_indices_validated': 1, 'candidate_source': r['candidate_source'], 'status': 'PASS'} for r in validation_records]
    write_csv(OUT / 'validation_candidate_audit.csv', val_audit)
    cfg = {'dry_run': True, 'manifest': str(MANIFEST), 'raw_cache': str(RAW_ROOT), 'stage2': str(STAGE2),
           'model': {'class': 'TLSCandidateMIL', 'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'num_classes': 3, 'dropout': .10},
           'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'class_weights': [0.5, 1.0, 1.0], 'gradient_clip': 10.0},
           'training': {'batch_size': 64, 'epoch_budget': 4096, 'max_epochs': 6, 'patience': 2, 'secondary_oversampling': False},
           'sampling_reference': dataset.sampling_reference, 'sampling_rule': 'old M1 hard positive/hard negative score strata weight=1.5; all other and GT-derived weight=1.0',
           'optimizer_step_called': False, 'checkpoint_saved': False, 'test_used': False, 'raw_train_slides': len(raw_train),
           'feature_cache_load_count': dict(dataset.load_count), 'validation': val_meta}
    (OUT / 'training_config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    provenance = {'manifest_sha256': sha256(MANIFEST), 'stage2_sha256': sha256(STAGE2), 'm1_config_sha256': sha256(M1_CONFIG),
                  'final_validation_manifest_sha256': sha256(FINAL_VAL_MANIFEST), 'test_used': False, 'feature_extraction': False,
                  'formal_training_run': False, 'optimizer_step': False, 'checkpoint_saved': False}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'decision': 'PASS' if not errors else 'FAIL', 'errors': errors, 'warnings': warnings,
               'training_manifest_rows': len(dataset.rows), 'training_class_counts': dict(Counter(r['label_name'] for r in dataset.records)),
               'raw_train_slides': len(raw_train), 'feature_cache_slides': len(dataset.load_count),
               'manifest_loader_error_rows': sum(r['status'] == 'ERROR' for r in audit), 'validation': val_meta,
               'checkpoint_strict_load': 'PASS' if model is not None else 'FAIL', 'optimizer_step_called': False, 'checkpoint_saved': False}
    for name, payload in [('candidate_metrics.json', {'status': 'NOT_RUN', 'reason': 'dry_run'}),
                          ('system_metrics.json', {'status': 'NOT_RUN', 'reason': 'dry_run'}),
                          ('model_comparison.csv', [{'status': 'NOT_RUN', 'reason': 'dry_run'}]),
                          ('training_history.csv', [{'status': 'NOT_RUN', 'reason': 'dry_run'}]),
                          ('per_wsi_metrics.csv', [{'status': 'NOT_RUN', 'reason': 'dry_run'}])]:
        if isinstance(payload, list): write_csv(OUT / name, payload)
        else: (OUT / name).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    (OUT / 'preflight_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    report = [
        '# Region-Augmented Gated ABMIL — Manifest-aware Trainer Preflight', '',
        f'## Decision: **{summary["decision"]}**', '',
        f'- Training Manifest rows actually loaded: {len(dataset.rows)}.',
        f'- Class counts: {dict(Counter(r["label_name"] for r in dataset.records))}.',
        f'- Raw Train WSI: {len(raw_train)}; Feature cache loaded once per WSI: {len(dataset.load_count)}.',
        f'- Validation candidates restored: {val_meta["records"]}/{val_meta["rows"]}; Validation WSI: {val_meta["slides"]}; raw Validation GT: {val_meta["raw_val_gt"]}.', '',
        '## Checks', '',
        f'- **{"PASS" if len(dataset.rows) == 5864 else "FAIL"}** Manifest filter: training_use=1 and uncertain=0.',
        f'- **{"PASS" if len(raw_train) == 195 and not any(r["status"] == "ERROR" for r in audit) else "FAIL"}** Train Feature/Coordinates and Bag index audit.',
        f'- **{"PASS" if model is not None else "FAIL"}** Stage2 checkpoint strict=True load.',
        f'- **{"PASS" if val_meta["records"] == 1964 and val_meta["slides"] == 57 and val_meta["raw_val_gt"] == 549 and not val_meta["errors"] else "FAIL"}** Validation candidate restore.',
        '- **PASS** Dry-run safety: no optimizer.step, no formal Epoch, no checkpoint saved, no Test read.', '',
        '## Sampling rule', '',
        '- Real FCOS hard positives and hard negatives retain the old M1 sample weight 1.5 rule based on detector-score quartiles.',
        '- GT-derived proposals and all non-hard samples use weight 1.0.',
        '- Secondary is not oversampled.', '',
        '## Errors',
    ]
    report += [f'- ERROR: {x}' for x in errors] or ['- ERROR: none']
    report += ['', '## Warnings']
    report += [f'- WARN: {x}' for x in warnings] or ['- WARN: none']
    report += ['', 'Formal training was not started. The existing M1 optimization script is not used because it rebuilds the historical candidate pool rather than reading the Region-Augmented Manifest directly.']
    (OUT / 'preflight_report.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='preflight only; no optimizer.step or checkpoint')
    ap.add_argument('--out', default=str(ROOT / 'experiments/fcos_adapter_repair_v1/region_augmented_gated_abmil_training_20261130'))
    ap.add_argument('--device', default='cuda:6')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--epoch-budget', type=int, default=4096)
    ap.add_argument('--max-epochs', type=int, default=6)
    ap.add_argument('--patience', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    if not args.dry_run:
        raw_train = load_cache('train'); raw_val = load_cache('val')
        dataset = ManifestAwareBagDataset(MANIFEST, raw_train)
        validation_records, val_meta = build_validation_records(raw_val)
        if val_meta['errors'] or val_meta['records'] != 1964:
            raise RuntimeError(f'Validation precondition failed: {val_meta}')
        train_formal(args, dataset, raw_val, validation_records)
        return
    device = resolve_device(args.device)
    errors: list[str] = []
    warnings = ['dry-run requested: formal training intentionally skipped', 'no Validation labels enter gradient updates']
    raw_train = load_cache('train')
    raw_val = load_cache('val')
    dataset = ManifestAwareBagDataset(MANIFEST, raw_train)
    audit = dataset.validate_all_bags()
    if len(dataset.rows) != 5864:
        errors.append(f'expected 5864 training Bags, found {len(dataset.rows)}')
    if dict(Counter(r['label_name'] for r in dataset.records)) != {'Primary': 2066, 'Secondary': 866, 'Background': 2932}:
        errors.append('training class counts differ from expected Region-Augmented counts')
    if any(r['status'] == 'ERROR' for r in audit):
        errors.append(f'{sum(r["status"] == "ERROR" for r in audit)} manifest Bag loader errors')
    # Strict checkpoint load is checked before any model forward.
    model = None
    try:
        model = load_stage2(device)
    except Exception as exc:  # noqa: BLE001
        errors.append(f'Stage2 strict load failed: {type(exc).__name__}: {exc}')
    validation_records, val_meta = build_validation_records(raw_val)
    val_cache = {}
    for r in validation_records:
        try:
            sid = r['slide_id']
            if sid not in val_cache:
                val_cache[sid] = load_patch_data(Path(r['feature_path']), Path(r['coords_path'])).features.float().contiguous()
            ids = torch.tensor(r['bag_indices'], dtype=torch.long)
            if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(val_cache[sid]):
                raise IndexError('Validation Bag index invalid')
            if int(r['bag_size']) != len(ids):
                raise ValueError('Validation bag_size mismatch')
        except Exception as exc:  # noqa: BLE001
            errors.append(f'Validation {r["slide_id"]}/{r["candidate_id"]}: {type(exc).__name__}: {exc}')
    if val_meta['records'] != 1964 or val_meta['slides'] != 57 or val_meta['raw_val_gt'] != 549:
        errors.append(f'Validation count mismatch: {val_meta}')
    write_preflight(args, dataset, raw_train, raw_val, validation_records, val_meta, model, audit, errors, warnings)


if __name__ == '__main__':
    main()
