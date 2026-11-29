from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
DATA = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/mil_data_e11_thr020'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
BASELINE = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/mil_v2_run/checkpoints/best.pt'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3'
sys.path.insert(0, str(ROOT / 'src'))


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


NAMES = ('Background', 'Primary', 'Secondary')


def metrics(labels: list[int], preds: list[int]) -> dict:
    conf = [[0, 0, 0] for _ in range(3)]
    for y, p in zip(labels, preds):
        conf[int(y)][int(p)] += 1
    per = {}
    for c, name in enumerate(NAMES):
        tp = conf[c][c]
        fp = sum(conf[r][c] for r in range(3)) - tp
        fn = sum(conf[c]) - tp
        p, r, f = prf(tp, fp, fn)
        per[name] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f}
    return {'n_candidates': len(labels), 'confusion_matrix': conf, 'per_class': per,
            'macro_f1': float(np.mean([x['f1'] for x in per.values()]))}


def load_cache(path: Path) -> dict:
    return torch.load(path, map_location='cpu', weights_only=False)


def cache_files(split: str) -> list[Path]:
    return sorted((DATA / 'cache').glob(f'{split}__*.pt'))


def load_feature_data(cache: dict):
    from tlsdet.feature_io import load_patch_data
    return load_patch_data(Path(cache['feature_path']), Path(cache['coords_path']))


def forward_bags(model, bags: list[torch.Tensor], device: torch.device):
    if not bags:
        return None
    sizes = torch.tensor([len(b) for b in bags], dtype=torch.long, device=device)
    features = torch.cat(bags, 0).to(device, non_blocking=True)
    ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    return model.forward_ragged(features, ids, len(bags)).class_logits


def evaluate(model, records: list[dict], device: torch.device, loss_fn, include_uncertain: bool) -> dict:
    model.eval()
    labels, preds = [], []
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            bags = [r['bag'] for r in batch]
            logits = forward_bags(model, bags, device)
            y = torch.tensor([r['label'] for r in batch], dtype=torch.long, device=device)
            total_loss += float(loss_fn(logits, y).item()) * len(batch)
            labels.extend(y.cpu().tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
    out = metrics(labels, preds)
    out['loss'] = total_loss / max(len(labels), 1)
    out['uncertain_included'] = include_uncertain
    return out


def train_epoch(model, records: list[dict], device: torch.device, loss_fn, opt, seed: int) -> float:
    model.train()
    labels = torch.tensor([r['label'] for r in records], dtype=torch.long)
    class_weights = {0: 1.0, 1: 1.0, 2: 2.0}
    sample_weights = torch.tensor([class_weights[int(x)] for x in labels], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    sampled = torch.multinomial(sample_weights, len(records), replacement=True, generator=generator).tolist()
    total, n = 0.0, 0
    for start in range(0, len(sampled), 64):
        batch = [records[i] for i in sampled[start:start + 64]]
        logits = forward_bags(model, [r['bag'] for r in batch], device)
        y = torch.tensor([r['label'] for r in batch], dtype=torch.long, device=device)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        total += float(loss.item()) * len(batch)
        n += len(batch)
    return total / max(n, 1)


def build_records(split: str, include_uncertain: bool) -> tuple[list[dict], dict]:
    records = []
    audit = Counter()
    paths = cache_files(split)
    expected = {'train': 195, 'val': 57}[split]
    if len(paths) != expected:
        raise RuntimeError(f'{split} cache count {len(paths)} != {expected}')
    for pi, path in enumerate(paths):
        cache = load_cache(path)
        pdata = load_feature_data(cache)
        features = pdata.features.float().contiguous()
        if features.ndim != 2 or features.shape[1] != 1536:
            raise RuntimeError(f'feature dimension mismatch: {path} {tuple(features.shape)}')
        if not torch.isfinite(features).all():
            raise RuntimeError(f'non-finite feature values in {path}')
        for cand in cache['candidates']:
            if split == 'train' and not int(cand['train_use']):
                continue
            if not include_uncertain and cand['kind'] == 'uncertain_background':
                continue
            ids = torch.tensor(cand['bag_indices'], dtype=torch.long)
            if ids.numel() == 0:
                raise RuntimeError(f'empty bag in cache {path}')
            bag = features.index_select(0, ids).contiguous()
            records.append({'bag': bag, 'label': int(cand['label']), 'kind': cand['kind'],
                            'split': split, 'slide_id': cache['slide_id'],
                            'candidate_id': int(cand['candidate_id'])})
            audit[(cand['kind'], int(cand['label']))] += 1
        print(f'loaded {split} {pi + 1}/{len(paths)} {cache["slide_id"]}', flush=True)
    return records, {f'{k[0]}|{k[1]}': v for k, v in audit.items()}


def save_confusion_png(path: Path, matrix: list[list[int]], title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=160)
    im = ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(3), NAMES, rotation=30, ha='right')
    ax.set_yticks(range(3), NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i][j]), ha='center', va='center')
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stage0() -> dict:
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('stage1_secondary_oversampling', 'stage2_bag_augmentation'):
        (OUT / name / 'checkpoints').mkdir(parents=True)
    manifest = DATA / 'candidate_manifest.csv'
    shutil.copy2(manifest, OUT / 'candidate_manifest.csv')
    rows = list(csv.DictReader(manifest.open(encoding='utf-8')))
    counts = Counter((r['split'], r['kind']) for r in rows)
    train_use = Counter((r['split'], r['label_name']) for r in rows if r['train_use'] == '1')
    bag_rows = []
    for split in ('train', 'val'):
        for kind in ('positive', 'background', 'uncertain_background'):
            vals = [int(r['bag_size']) for r in rows if r['split'] == split and r['kind'] == kind]
            if vals:
                bag_rows.append({'split': split, 'kind': kind, 'n': len(vals),
                                 'min': min(vals), 'median': statistics.median(vals),
                                 'mean': statistics.mean(vals), 'max': max(vals),
                                 'fallback_n': sum(int(r['fallback_bag']) for r in rows if r['split'] == split and r['kind'] == kind)})
    with (OUT / 'bag_statistics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(bag_rows[0])); w.writeheader(); w.writerows(bag_rows)
    audit_source = DATA / 'dataset_audit.json'
    historical = json.loads(audit_source.read_text(encoding='utf-8'))
    sha = hashlib.sha256(E11.read_bytes()).hexdigest()
    checks = {
        'e11_checkpoint_exists': E11.exists(),
        'e11_checkpoint_sha256': sha,
        'historical_builder_split_counts': historical.get('split_counts') == {'train': 195, 'val': 57},
        'case_overlap_train_val_empty': historical.get('case_overlap', {}).get('train_val') == [],
        'candidate_counts_match_expected': train_use == Counter({('train', 'Background'): 1047, ('train', 'Primary TLS'): 1611, ('train', 'Secondary TLS'): 664}),
        'val_counts_match_expected': Counter((r['label_name'], r['kind']) for r in rows if r['split'] == 'val') == Counter({('Background', 'background'): 510, ('Primary TLS', 'positive'): 306, ('Secondary TLS', 'positive'): 168, ('Background', 'uncertain_background'): 72}),
        'train_uncertain_excluded': counts[('train', 'uncertain_background')] == 266 and not any(r['split'] == 'train' and r['kind'] == 'uncertain_background' and r['train_use'] == '1' for r in rows),
        'val_uncertain_count': counts[('val', 'uncertain_background')] == 72,
        'all_bags_nonempty_in_historical_cache': all(int(r['bag_size']) > 0 for r in rows),
    }
    # The historical builder loaded every WSI feature/coordinate pair to make these bags.
    # This run additionally checks finiteness on every stored MIL bag during record loading.
    report = [
        '# Stage 0 audit report', '',
        'This audit reuses the verified E11 candidate dataset and does not alter formal data or checkpoints.', '',
        f'- E11 FCOS checkpoint: `{E11}` (epoch 11)',
        f'- Historical MIL v2 checkpoint: `{BASELINE}` (Best Epoch 6)',
        f'- Candidate records: {len(rows)} (Train 3641, Val 1056)',
        '- Candidate rule: score >= 0.20; historical E11 prediction pool; bag expansion 0.5x; fallback up to 8 patches.',
        '- Negative policy: only safe Background is used for training; Uncertain is excluded from train negatives and reported separately.', '',
        '## Expected counts', '',
        '| Split | Background | Primary | Secondary | Uncertain |', '|---|---:|---:|---:|---:|',
        '| Train (train-use) | 1047 | 1611 | 664 | 266 excluded |',
        '| Val (main metric) | 510 | 306 | 168 | 72 excluded |', '',
        '## Checks', '', '| Check | Result |', '|---|---|',
    ]
    for k, v in checks.items():
        report.append(f'| `{k}` | `{v}` |')
    report += ['', '## Interpretation', '',
               'The historical data builder passed the split, candidate-label, polygon/uncertain-negative policy, and Bag construction checks. Full raw-feature finite scanning is not repeated here; every feature row used in a MIL Bag is checked for finite values when the records are loaded for training. Test remains unopened for model selection.']
    (OUT / 'audit_report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    json_counts = {f'{k[0]}|{k[1]}': v for k, v in counts.items()}
    json_train_use = {f'{k[0]}|{k[1]}': v for k, v in train_use.items()}
    (OUT / 'stage0_audit.json').write_text(json.dumps({'checks': checks, 'historical_audit': historical, 'counts': json_counts, 'train_use': json_train_use}, ensure_ascii=False, indent=2), encoding='utf-8')
    if not all(checks.values()):
        raise RuntimeError(f'Stage 0 failed: {checks}')
    return {'checks': checks, 'rows': len(rows), 'counts': {f'{k[0]}|{k[1]}': v for k, v in counts.items()}}


def run_stage1(train_records, val_main, val_all, device, seed: int) -> dict:
    sys.path.insert(0, str(ROOT / 'src'))
    from tlsdet.model import TLSCandidateMIL
    out = OUT / 'stage1_secondary_oversampling'
    seed_all(seed)
    model = TLSCandidateMIL(input_dim=1536, hidden_dim=256, attention_dim=128, num_classes=3, dropout=0.10).to(device)
    ck = torch.load(BASELINE, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5, 1.0, 1.0], device=device))
    config = {'stage': 'Stage 1 Secondary Oversampling', 'architecture': 'TLSCandidateMIL Gated ABMIL', 'init_checkpoint': str(BASELINE), 'init_epoch': ck.get('epoch'), 'class_order': list(NAMES), 'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'dropout': 0.1, 'class_loss_weights': [0.5, 1.0, 1.0], 'sampler_weights': {'Background': 1.0, 'Primary': 1.0, 'Secondary': 2.0}, 'replacement': True, 'samples_per_epoch': len(train_records), 'batch_size': 64, 'lr': 1e-4, 'weight_decay': 1e-4, 'seed': seed, 'max_epochs': 30, 'patience': 5, 'selection': 'Validation main Macro F1 excluding Uncertain', 'test_used_for_selection': False}
    history, best, best_epoch, stale = [], -1.0, -1, 0
    for epoch in range(1, 31):
        t0 = time.time()
        tr_loss = train_epoch(model, train_records, device, loss_fn, opt, seed + epoch)
        val = evaluate(model, val_main, device, loss_fn, False)
        val_all_eval = evaluate(model, val_all, device, loss_fn, True)
        row = {'epoch': epoch, 'train_loss': tr_loss, 'val_main': val, 'val_compatibility_including_uncertain': val_all_eval, 'seconds': time.time() - t0}
        history.append(row)
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best, 'config': config}, out / 'checkpoints/last.pt')
        print(json.dumps({'stage': 'stage1', 'epoch': epoch, 'train_loss': tr_loss, 'val_macro_f1': val['macro_f1'], 'val_secondary_f1': val['per_class']['Secondary']['f1'], 'val_background_f1': val['per_class']['Background']['f1'], 'val_primary_f1': val['per_class']['Primary']['f1'], 'seconds': row['seconds']}), flush=True)
        if val['macro_f1'] > best + 1e-7:
            best, best_epoch, stale = val['macro_f1'], epoch, 0
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best, 'config': config}, out / 'checkpoints/best.pt')
        else:
            stale += 1
        if stale >= 5:
            break
    best_ck = torch.load(out / 'checkpoints/best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_ck['model'])
    final_main = evaluate(model, val_main, device, loss_fn, False)
    final_all = evaluate(model, val_all, device, loss_fn, True)
    (out / 'train_history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'val_metrics.json').write_text(json.dumps({'best_epoch': best_ck['epoch'], 'main': final_main, 'compatibility_including_uncertain': final_all, 'test_used_for_selection': False}, ensure_ascii=False, indent=2), encoding='utf-8')
    save_confusion_png(out / 'confusion_matrix.png', final_main['confusion_matrix'], 'Stage 1 Val (Uncertain excluded)')
    result = {'best_epoch': best_ck['epoch'], 'main': final_main, 'compatibility_including_uncertain': final_all, 'config': config}
    (out / 'provenance.json').write_text(json.dumps({'stage0_audit': str(OUT / 'stage0_audit.json'), 'baseline_checkpoint': str(BASELINE), 'e11_checkpoint': str(E11), 'test_used_for_selection': False}, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main() -> None:
    seed = 42
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    audit = stage0()
    print(json.dumps({'stage': 'stage0_complete', **audit}, ensure_ascii=False), flush=True)
    train_records, train_audit = build_records('train', include_uncertain=False)
    val_main, val_audit = build_records('val', include_uncertain=False)
    val_all, _ = build_records('val', include_uncertain=True)
    baseline_metrics = json.loads((BASELINE.parent.parent / 'mil_metrics.json').read_text(encoding='utf-8'))['validation']
    baseline_summary = {'source': str(BASELINE), 'best_epoch': 6, 'historical_including_uncertain': baseline_metrics, 'record_counts': {'train': train_audit, 'val_main': val_audit, 'val_all': len(val_all)}}
    (OUT / 'baseline_reference.json').write_text(json.dumps(baseline_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    stage1 = run_stage1(train_records, val_main, val_all, device, seed)
    b = baseline_metrics
    s = stage1['main']
    gate = {
        'macro_f1_delta': s['macro_f1'] - float(b['macro_f1']),
        'secondary_f1_delta': s['per_class']['Secondary']['f1'] - float(b['per_class']['Secondary']['f1']),
        'background_f1_delta': s['per_class']['Background']['f1'] - float(b['per_class']['Background']['f1']),
        'primary_f1_delta': s['per_class']['Primary']['f1'] - float(b['per_class']['Primary']['f1']),
    }
    gate['stage2_condition'] = bool((gate['macro_f1_delta'] >= 0.01 or gate['secondary_f1_delta'] >= 0.02) and gate['background_f1_delta'] >= -0.03 and gate['primary_f1_delta'] >= -0.03)
    (OUT / 'stage1_gate.json').write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'stage1_gate_report.md').write_text('# Stage 1 gate\n\n' + '\n'.join(f'- {k}: `{v}`' for k, v in gate.items()) + '\n', encoding='utf-8')
    print(json.dumps({'stage': 'stage1_complete', 'best_epoch': stage1['best_epoch'], 'main': stage1['main'], 'gate': gate}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
