from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
OUT = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_smoke_20261130'
MANIFEST = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130/region_augmented_train_manifest.csv'
RAW_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
STAGE2 = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
M1_CONFIG = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_abmil_config.yaml'
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import TLSCandidateMIL  # noqa: E402


NAMES = {0: 'Background', 1: 'Primary', 2: 'Secondary'}
EXPECTED_NAMES = {v: k for k, v in NAMES.items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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


def load_bag(row: dict, slide: dict, feature_cache: dict[str, torch.Tensor]) -> torch.Tensor:
    sid = str(row['slide_id'])
    if sid not in feature_cache:
        pd = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
        feature_cache[sid] = pd.features.float().contiguous()
    feats = feature_cache[sid]
    ids = torch.tensor(json.loads(row['bag_indices']), dtype=torch.long)
    if ids.numel() == 0:
        raise ValueError(f'empty Bag: {sid}/{row["proposal_id"]}')
    if int(ids.min()) < 0 or int(ids.max()) >= len(feats):
        raise IndexError(f'Bag index out of range: {sid}/{row["proposal_id"]}')
    if int(row['bag_size']) != len(ids):
        raise ValueError(f'Bag size mismatch: {sid}/{row["proposal_id"]}')
    return feats.index_select(0, ids).contiguous()


def ragged_forward(model: TLSCandidateMIL, bags: list[torch.Tensor]) -> torch.Tensor:
    sizes = torch.tensor([len(b) for b in bags], dtype=torch.long)
    feats = torch.cat(bags, dim=0)
    bag_ids = torch.repeat_interleave(torch.arange(len(bags), dtype=torch.long), sizes)
    return model.forward_ragged(feats, bag_ids, len(bags)).class_logits


def build_training_batches(rows: list[dict]) -> list[list[dict]]:
    by_label = defaultdict(list)
    for row in rows:
        by_label[int(row['label'])].append(row)
    # Three batches of two ensure all three classes participate without any
    # additional class-specific oversampling policy.
    selected = {
        0: by_label[0][:2],
        1: by_label[1][:2],
        2: by_label[2][:2],
    }
    return [selected[1] + selected[2], selected[0] + selected[1], selected[2] + selected[0]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    errors: list[str] = []
    manifest_rows = list(csv.DictReader(MANIFEST.open(encoding='utf-8', newline='')))
    train_rows = [r for r in manifest_rows if r.get('training_use') == '1' and r.get('uncertain') != '1']
    excluded_rows = [r for r in manifest_rows if r.get('training_use') != '1' or r.get('uncertain') == '1']
    raw_train = load_cache('train')
    raw_val = load_cache('val')
    train_by_sid = {str(x['slide_id']): x for x in raw_train}
    val_by_sid = {str(x['slide_id']): x for x in raw_val}
    if len(raw_train) != 195:
        errors.append(f'expected 195 Train raw-cache slides, found {len(raw_train)}')
    if len(raw_val) != 57:
        warnings.append(f'expected 57 Validation raw-cache slides, found {len(raw_val)}')

    loader_rows = []
    feature_cache: dict[str, torch.Tensor] = {}
    for row in train_rows:
        sid = str(row['slide_id'])
        item = {'slide_id': sid, 'proposal_id': row['proposal_id'], 'label': row['label'],
                'label_name': row['label_name'], 'source': row['source'], 'bag_size_manifest': row['bag_size'],
                'status': 'PASS', 'error': ''}
        try:
            if sid not in train_by_sid:
                raise KeyError(f'slide not in Train raw cache: {sid}')
            slide = train_by_sid[sid]
            bag = load_bag(row, slide, feature_cache)
            item['feature_rows'] = len(feature_cache[sid])
            item['feature_dim'] = feature_cache[sid].shape[1]
            item['bag_size_loaded'] = len(bag)
            item['feature_path'] = str(slide['feature_path'])
            item['coords_path'] = str(slide['coords_path'])
            if item['feature_dim'] != 1536:
                raise ValueError(f'feature dim={item["feature_dim"]}, expected 1536')
        except Exception as exc:  # noqa: BLE001
            item['status'] = 'ERROR'
            item['error'] = f'{type(exc).__name__}: {exc}'
            errors.append(f'{sid}/{row["proposal_id"]}: {item["error"]}')
        loader_rows.append(item)
    write_csv(OUT / 'manifest_loader_audit.csv', loader_rows)
    if len(feature_cache) != len({r['slide_id'] for r in train_rows}):
        errors.append('not all training-use slides were loaded into the feature cache')

    # Stage2 initialization and exact M1 optimizer settings.
    init = {'status': 'ERROR', 'checkpoint': str(STAGE2), 'checkpoint_sha256': sha256(STAGE2),
            'model_config': {'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'classes': 3, 'dropout': .10},
            'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'class_weights': [0.5, 1.0, 1.0], 'clip_norm': 10.0}, 'error': ''}
    batch_results = []
    try:
        checkpoint = torch.load(STAGE2, map_location='cpu', weights_only=False)
        state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
        model = TLSCandidateMIL(1536, 256, 128, 3, .10)
        model.load_state_dict(state, strict=True)
        init['status'] = 'PASS'
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        class_weights = torch.tensor([0.5, 1.0, 1.0], dtype=torch.float32)
        batches = build_training_batches(train_rows)
        batch_class_counts = []
        parameter_changed_flags = []
        for batch_index, batch in enumerate(batches, 1):
            labels = torch.tensor([int(r['label']) for r in batch], dtype=torch.long)
            before = {name: value.detach().clone() for name, value in model.state_dict().items()}
            bags = [load_bag(r, train_by_sid[str(r['slide_id'])], feature_cache) for r in batch]
            model.train()
            logits = ragged_forward(model, bags)
            loss = F.cross_entropy(logits, labels, weight=class_weights)
            if logits.shape != (len(batch), 3):
                raise ValueError(f'logits shape={tuple(logits.shape)}')
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise FloatingPointError('non-finite logits or loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_nan_inf = 0
            grad_norm_sq = 0.0
            for parameter in model.parameters():
                if parameter.grad is not None:
                    grad_nan_inf += int((~torch.isfinite(parameter.grad)).sum().item())
                    grad_norm_sq += float(parameter.grad.detach().pow(2).sum())
            clipped_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
            if grad_nan_inf:
                raise FloatingPointError(f'gradient NaN/Inf count={grad_nan_inf}')
            optimizer.step()
            changed = any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
            parameter_changed_flags.append(changed)
            batch_class_counts.append(dict(Counter(NAMES[int(x)] for x in labels.tolist())))
            batch_results.append({'batch_index': batch_index, 'batch_size': len(batch), 'class_counts': json.dumps(batch_class_counts[-1]),
                                  'logits_shape': json.dumps(list(logits.shape)), 'loss': float(loss.detach()),
                                  'loss_finite': int(torch.isfinite(loss).item()), 'grad_nan_inf_count': grad_nan_inf,
                                  'grad_norm_before_clip': math.sqrt(grad_norm_sq), 'clip_returned_norm': clipped_norm,
                                  'optimizer_step_called': 1, 'parameter_changed': int(changed)})
        if not all(parameter_changed_flags):
            errors.append('one or more optimizer steps did not change model parameters')
    except Exception as exc:  # noqa: BLE001
        init['status'] = 'ERROR'
        init['error'] = f'{type(exc).__name__}: {exc}'
        errors.append(f'training smoke: {init["error"]}')
    write_csv(OUT / 'training_smoke_batches.csv', batch_results)

    # Independent frozen inference on real FCOS Validation candidates only.
    inference_rows = []
    inference = {'status': 'ERROR', 'candidate_count': 0, 'slides': 0, 'gt_derived_used': 0, 'gradient_enabled': False, 'error': ''}
    try:
        infer_model = TLSCandidateMIL(1536, 256, 128, 3, .10)
        checkpoint = torch.load(STAGE2, map_location='cpu', weights_only=False)
        state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
        infer_model.load_state_dict(state, strict=True)
        infer_model.eval()
        candidates = []
        for slide in raw_val:
            real_candidates = [c for c in slide['candidates'] if c.get('candidate_id') is not None and c.get('bag_indices') and c.get('kind') != 'gt_assisted_positive']
            real_candidates = sorted(real_candidates, key=lambda c: float(c.get('score') or 0.), reverse=True)[:2]
            candidates.extend((slide, c) for c in real_candidates)
            if len(candidates) >= 6:
                break
        infer_cache: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            for slide, candidate in candidates:
                sid = str(slide['slide_id'])
                row = {'slide_id': sid, 'candidate_id': str(candidate['candidate_id']), 'source': candidate.get('kind', 'real_fcos'),
                       'detector_score': candidate.get('score', ''), 'bag_size': len(candidate['bag_indices'])}
                if candidate.get('kind') == 'gt_assisted_positive':
                    inference['gt_derived_used'] += 1
                bag = load_bag({'slide_id': sid, 'proposal_id': str(candidate['candidate_id']), 'bag_indices': json.dumps(candidate['bag_indices']), 'bag_size': len(candidate['bag_indices'])}, slide, infer_cache)
                logits = ragged_forward(infer_model, [bag])
                probs = logits.softmax(dim=1)
                if logits.shape != (1, 3) or not torch.isfinite(logits).all() or not torch.isfinite(probs).all():
                    raise FloatingPointError(f'non-finite inference output for {sid}/{candidate["candidate_id"]}')
                p = probs[0].tolist()
                row.update({'logits_shape': json.dumps(list(logits.shape)), 'p_background': p[0], 'p_primary': p[1],
                            'p_secondary': p[2], 'p_tls': p[1] + p[2], 'pred_class': NAMES[int(torch.argmax(probs[0]).item())],
                            'prob_sum': sum(p), 'status': 'PASS'})
                inference_rows.append(row)
        inference['candidate_count'] = len(inference_rows)
        inference['slides'] = len({r['slide_id'] for r in inference_rows})
        if not inference_rows:
            raise ValueError('no real FCOS validation candidates selected')
        inference['status'] = 'PASS'
    except Exception as exc:  # noqa: BLE001
        inference['error'] = f'{type(exc).__name__}: {exc}'
        errors.append(f'validation inference: {inference["error"]}')
    write_csv(OUT / 'validation_inference.csv', inference_rows)

    class_counts = Counter(r['label_name'] for r in train_rows)
    summary = {
        'decision': 'PASS' if not errors else 'FAIL',
        'errors': errors,
        'warnings': warnings + ['No formal multi-epoch training or performance evaluation was run.', 'No smoke checkpoint was saved.'],
        'manifest': {'total_rows': len(manifest_rows), 'excluded_rows': len(excluded_rows), 'training_rows': len(train_rows), 'class_counts': dict(class_counts),
                     'source_counts': dict(Counter(r['source'] for r in train_rows)), 'feature_cache_slides': len(feature_cache)},
        'stage2_initialization': init,
        'training_batches': batch_results,
        'validation_inference': inference,
        'provenance': {'manifest': str(MANIFEST), 'manifest_sha256': sha256(MANIFEST), 'stage2_checkpoint': str(STAGE2),
                       'stage2_sha256': sha256(STAGE2), 'm1_config': str(M1_CONFIG), 'm1_config_sha256': sha256(M1_CONFIG),
                       'split': 'Split V2 Train only for training; Validation raw FCOS candidates only for inference',
                       'test_used': False, 'feature_extraction': False, 'score_fusion': False, 'checkpoint_saved': False},
    }
    (OUT / 'smoke_test_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    config = {'experiment': 'Region-Augmented_Gated_ABMIL_Training_Pipeline_Smoke_20261130', 'manifest': str(MANIFEST),
              'training_use_filter': '1', 'uncertain_filter': '0', 'mini_batches': 3, 'batch_size': 2,
              'model': {'class': 'tlsdet.model.TLSCandidateMIL', 'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'classes': 3, 'dropout': .10},
              'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'class_weights': [0.5, 1.0, 1.0], 'gradient_clip_norm': 10.0},
              'validation_inference': {'source': 'route_b_abmil_pilot_20261130/candidate_cache/val', 'max_candidates': 6, 'gt_derived_used': inference['gt_derived_used'], 'score_fusion': False},
              'outputs': sorted(p.name for p in OUT.iterdir() if p.is_file())}
    (OUT / 'smoke_test_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    report = [
        '# Region-Augmented Gated ABMIL — Training-pipeline Smoke Test', '',
        f'## Final decision: **{summary["decision"]}**', '',
        f'- Training-use rows: {len(train_rows)}; excluded rows: {len(excluded_rows)}.',
        f'- Actual participating classes: {dict(class_counts)}.',
        f'- Training smoke batches: {len(batch_results)}; optimizer.step called: {sum(int(x["optimizer_step_called"]) for x in batch_results)}.',
        f'- Validation inference candidates: {inference["candidate_count"]}; GT-derived used: {inference["gt_derived_used"]}; score fusion: False.', '',
        '## Loader audit', '',
        '- `slide_id` was resolved through the frozen Train raw cache to existing `feature_path` and `coords_path`.',
        '- Manifest `bag_indices` were used directly; no candidate box or Bag was regenerated.',
        '- `training_use=0` and Uncertain records were excluded; no Secondary oversampling was added.',
        f'- Feature cache slides loaded once per WSI: {len(feature_cache)}.',
        f'- Loader audit errors: {sum(r["status"] == "ERROR" for r in loader_rows)}.', '',
        '## Training smoke results', '',
    ]
    for row in batch_results:
        report.append(f'- Batch {row["batch_index"]}: logits={row["logits_shape"]}, loss={row["loss"]:.6f}, finite={row["loss_finite"]}, grad_nan_inf={row["grad_nan_inf_count"]}, optimizer_step={row["optimizer_step_called"]}, parameter_changed={row["parameter_changed"]}.')
    report += ['', '## Validation inference', '',
               '- Inference used a separately initialized frozen Stage2 model and only real FCOS Validation raw-cache candidates.',
               f'- Status={inference["status"]}; candidates={inference["candidate_count"]}; slides={inference["slides"]}; GT-derived={inference["gt_derived_used"]}.',
               '- Outputs include Background, Primary, Secondary probabilities and `P(TLS)=P(Primary)+P(Secondary)`; no score fusion was applied.', '',
               '## Errors and warnings', '']
    report += [f'- ERROR: {x}' for x in errors] or ['- ERROR: none']
    report += [f'- WARN: {x}' for x in summary['warnings']] or ['- WARN: none']
    report += ['', '## Recommendation', '',
               'The pipeline is ready for a later formal training run only if this smoke result remains the accepted integration gate. This run intentionally did not train for an epoch, evaluate Validation performance, save a checkpoint, or use Test data.', '']
    (OUT / 'smoke_test_report.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps({'decision': summary['decision'], 'errors': len(errors), 'warnings': len(summary['warnings']),
                      'training_rows': len(train_rows), 'class_counts': dict(class_counts), 'batches': len(batch_results),
                      'validation_candidates': inference['candidate_count'], 'gt_derived_inference': inference['gt_derived_used']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
