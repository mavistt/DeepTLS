from __future__ import annotations

import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch


STAGE1_DIR = Path('/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil')
SCRIPT_DIR = STAGE1_DIR
sys.path.insert(0, str(STAGE1_DIR))
import candidate_abmil_stage1_v1 as s1

sys.path.insert(0, str(SCRIPT_DIR / 'scripts'))
from build_mil_dataset_e11 import bag_indices, candidate_label, parse_gt


OUT = s1.OUT / 'stage2_bag_augmentation'
STAGE1_CKPT = s1.OUT / 'stage1_secondary_oversampling/checkpoints/best.pt'
V2 = s1.V2
ROOT = s1.ROOT
DATA = s1.DATA


def jitter_box(box, patch_size):
    x1, y1, x2, y2 = map(float, box)
    w = max(x2 - x1, float(patch_size))
    h = max(y2 - y1, float(patch_size))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    scale = random.uniform(0.9, 1.1)
    cx += random.uniform(-0.1, 0.1) * w
    cy += random.uniform(-0.1, 0.1) * h
    nw, nh = w * scale, h * scale
    return [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2]


def patch_dropout(bag):
    if len(bag) < 5:
        return bag
    ratio = random.uniform(0.1, 0.2)
    keep_n = max(1, int(round(len(bag) * (1.0 - ratio))))
    ids = torch.randperm(len(bag))[:keep_n]
    return bag.index_select(0, ids).contiguous()


def annotation_map():
    out = {}
    with (V2 / 'manifests/train.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row.get('V2_Split') != 'train':
                continue
            p = Path(row['annotation_dir'])
            out[row['slide_id']] = p if p.is_absolute() else ROOT / p
    return out


def positive_size_pool(caches):
    wh = []
    for cache in caches:
        for c in cache['candidates']:
            if int(c['train_use']) and int(c['label']) > 0:
                b = c['box']
                wh.append((max(float(b[2] - b[0]), cache['patch_size']), max(float(b[3] - b[1]), cache['patch_size'])))
    return wh


def build_augmented_records():
    random.seed(42)
    ann = annotation_map()
    cache_paths = s1.cache_files('train')
    caches = [s1.load_cache(p) for p in cache_paths]
    size_pool = positive_size_pool(caches)
    augmented, manifest = [], []
    gt_assisted_candidates = []
    for pi, path in enumerate(cache_paths):
        cache = s1.load_cache(path)
        pdata = s1.load_feature_data(cache)
        features = pdata.features.float().contiguous()
        coords = pdata.coords.float().contiguous()
        gt = parse_gt(ann[cache['slide_id']])
        for c in cache['candidates']:
            if not int(c['train_use']):
                continue
            label = int(c['label'])
            new_box = None
            new_kind = 'roi_jitter'
            for _ in range(8):
                trial = jitter_box(c['box'], cache['patch_size'])
                new_label, _, new_type = candidate_label(((trial[0] + trial[2]) / 2, (trial[1] + trial[3]) / 2), gt, cache['patch_size'])
                if new_label == label and ((label > 0 and new_type == 'positive') or (label == 0 and new_type == 'background')):
                    new_box = trial
                    break
            if new_box is None:
                new_box = list(map(float, c['box']))
                new_kind = 'patch_dropout_only'
            ids, fallback = bag_indices(coords, cache['patch_size'], new_box)
            bag = patch_dropout(features[torch.tensor(ids, dtype=torch.long)])
            augmented.append({'bag': bag, 'label': label, 'kind': 'background' if label == 0 else 'positive', 'source': new_kind, 'split': 'train', 'slide_id': cache['slide_id'], 'candidate_id': int(c['candidate_id'])})
            manifest.append({'source': new_kind, 'label': label, 'label_name': s1.NAMES[label], 'slide_id': cache['slide_id'], 'candidate_id': c['candidate_id'], 'bag_size': len(bag), 'fallback_bag': int(fallback)})
        safe = [c for c in cache['candidates'] if int(c['train_use']) and c['kind'] == 'background']
        if safe:
            c = safe[0]
            trial = jitter_box(c['box'], cache['patch_size'])
            new_label, _, new_type = candidate_label(((trial[0] + trial[2]) / 2, (trial[1] + trial[3]) / 2), gt, cache['patch_size'])
            if new_label == 0 and new_type == 'background':
                ids, fallback = bag_indices(coords, cache['patch_size'], trial)
                bag = patch_dropout(features[torch.tensor(ids, dtype=torch.long)])
                augmented.append({'bag': bag, 'label': 0, 'kind': 'background', 'source': 'safe_background_sampling', 'split': 'train', 'slide_id': cache['slide_id'], 'candidate_id': int(c['candidate_id'])})
                manifest.append({'source': 'safe_background_sampling', 'label': 0, 'label_name': 'Background', 'slide_id': cache['slide_id'], 'candidate_id': c['candidate_id'], 'bag_size': len(bag), 'fallback_bag': int(fallback)})
        covered = {int(c['matched_gt_id']) for c in cache['candidates'] if int(c['train_use']) and int(c['label']) > 0 and c['matched_gt_id'] is not None}
        for gi, g in enumerate(gt):
            if gi in covered:
                continue
            if g['class_id'] != 2:
                continue
            gt_assisted_candidates.append((cache, features, coords, g, pi))
    # Cap GT-assisted positives at 10% of the original Train bag count so synthetic Bags cannot dominate.
    cap = min(len(gt_assisted_candidates), 332)
    random.shuffle(gt_assisted_candidates)
    for cache, features, coords, g, _ in gt_assisted_candidates[:cap]:
        w, h = random.choice(size_pool)
        cx = sum(x for x, _ in g['points']) / len(g['points'])
        cy = sum(y for _, y in g['points']) / len(g['points'])
        box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        ids, fallback = bag_indices(coords, cache['patch_size'], box)
        bag = patch_dropout(features[torch.tensor(ids, dtype=torch.long)])
        augmented.append({'bag': bag, 'label': 2, 'kind': 'positive', 'source': 'gt_assisted_positive', 'split': 'train', 'slide_id': cache['slide_id'], 'candidate_id': f'gt_{g["gt_id"]}'})
        manifest.append({'source': 'gt_assisted_positive', 'label': 2, 'label_name': 'Secondary', 'slide_id': cache['slide_id'], 'candidate_id': f'gt_{g["gt_id"]}', 'bag_size': len(bag), 'fallback_bag': int(fallback)})
        print(f'augmentation {len(augmented)}', flush=True)
    with (OUT / 'augmentation_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    return augmented, {'n_augmented': len(augmented), 'source_counts': dict(Counter(x['source'] for x in augmented)), 'label_counts': dict(Counter(x['label'] for x in augmented)), 'gt_assisted_cap': cap}


def train_epoch_pool(model, pool, n_samples, device, loss_fn, opt, seed):
    model.train()
    weights = torch.tensor([(2.0 if r['label'] == 2 else 1.0) * (1.0 if r['source'] == 'original' else 0.25) for r in pool], dtype=torch.double)
    sampled = torch.multinomial(weights, n_samples, replacement=True, generator=torch.Generator().manual_seed(seed)).tolist()
    total, n = 0.0, 0
    for start in range(0, len(sampled), 64):
        batch = [pool[i] for i in sampled[start:start + 64]]
        logits = s1.forward_bags(model, [x['bag'] for x in batch], device)
        y = torch.tensor([x['label'] for x in batch], dtype=torch.long, device=device)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        total += float(loss.item()) * len(batch)
        n += len(batch)
    return total / max(n, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'checkpoints').mkdir(exist_ok=True)
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    train_records, train_audit = s1.build_records('train', include_uncertain=False)
    val_main, _ = s1.build_records('val', include_uncertain=False)
    val_all, _ = s1.build_records('val', include_uncertain=True)
    augmented, aug_summary = build_augmented_records()
    pool = [{'source': 'original', **r} for r in train_records] + augmented
    from tlsdet.model import TLSCandidateMIL
    model = TLSCandidateMIL(input_dim=1536, hidden_dim=256, attention_dim=128, num_classes=3, dropout=0.10).to(device)
    init = torch.load(STAGE1_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(init['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.5, 1.0, 1.0], device=device))
    config = {'stage': 'Stage 2 Secondary Oversampling + Bag Augmentation', 'init_checkpoint': str(STAGE1_CKPT), 'init_epoch': init.get('epoch'), 'architecture': 'unchanged TLSCandidateMIL Gated ABMIL', 'augmentations': {'roi_jitter': 'scale 0.9-1.1, center shift +/-10%, label rechecked', 'patch_dropout': '10-20%, min one patch', 'gt_assisted_positive': 'Secondary only, cap 10% of original Train Bags', 'safe_background_sampling': 'same-WSI safe Background only'}, 'class_order': list(s1.NAMES), 'class_loss_weights': [0.5, 1.0, 1.0], 'sampler_weights': {'Background': 1.0, 'Primary': 1.0, 'Secondary': 2.0}, 'replacement': True, 'samples_per_epoch': len(train_records), 'synthetic_sampling_multiplier': 0.25, 'batch_size': 64, 'seed': 42, 'test_used_for_selection': False, 'augmentation_summary': aug_summary}
    history, best, stale = [], -1.0, 0
    for epoch in range(1, 31):
        t0 = time.time()
        tr = train_epoch_pool(model, pool, len(train_records), device, loss_fn, opt, 4200 + epoch)
        val = s1.evaluate(model, val_main, device, loss_fn, False)
        val_all_eval = s1.evaluate(model, val_all, device, loss_fn, True)
        row = {'epoch': epoch, 'train_loss': tr, 'val_main': val, 'val_compatibility_including_uncertain': val_all_eval, 'seconds': time.time() - t0}
        history.append(row)
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best, 'config': config}, OUT / 'checkpoints/last.pt')
        print(json.dumps({'stage': 'stage2', 'epoch': epoch, 'train_loss': tr, 'val_macro_f1': val['macro_f1'], 'val_secondary_f1': val['per_class']['Secondary']['f1'], 'val_background_f1': val['per_class']['Background']['f1'], 'val_primary_f1': val['per_class']['Primary']['f1'], 'seconds': row['seconds']}), flush=True)
        if val['macro_f1'] > best + 1e-7:
            best, stale = val['macro_f1'], 0
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'best_score': best, 'config': config}, OUT / 'checkpoints/best.pt')
        else:
            stale += 1
        if stale >= 5:
            break
    ck = torch.load(OUT / 'checkpoints/best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    main = s1.evaluate(model, val_main, device, loss_fn, False)
    all_eval = s1.evaluate(model, val_all, device, loss_fn, True)
    (OUT / 'train_history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'val_metrics.json').write_text(json.dumps({'best_epoch': ck['epoch'], 'main': main, 'compatibility_including_uncertain': all_eval, 'test_used_for_selection': False}, ensure_ascii=False, indent=2), encoding='utf-8')
    s1.save_confusion_png(OUT / 'confusion_matrix.png', main['confusion_matrix'], 'Stage 2 Val (Uncertain excluded)')
    (OUT / 'provenance.json').write_text(json.dumps({'stage0_audit': str(s1.OUT / 'stage0_audit.json'), 'stage1_checkpoint': str(STAGE1_CKPT), 'e11_checkpoint': str(s1.E11), 'test_used_for_selection': False, 'train_audit': train_audit, 'augmentation_summary': aug_summary}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'stage': 'stage2_complete', 'best_epoch': ck['epoch'], 'main': main, 'augmentation_summary': aug_summary}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
