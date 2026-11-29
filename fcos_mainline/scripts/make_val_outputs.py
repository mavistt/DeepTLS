from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path('/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil')
sys.path.insert(0, str(SCRIPT_DIR))
import candidate_abmil_stage1_v1 as s1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:3')
    args = ap.parse_args()
    sys.path.insert(0, str(s1.ROOT / 'src'))
    from tlsdet.model import TLSCandidateMIL
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = TLSCandidateMIL(input_dim=1536, hidden_dim=256, attention_dim=128, num_classes=3, dropout=0.10).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    model.eval()
    outputs = []
    with torch.no_grad():
        for i, path in enumerate(s1.cache_files('val')):
            cache = s1.load_cache(path)
            pdata = s1.load_feature_data(cache)
            features = pdata.features.float().contiguous()
            candidates = cache['candidates']
            bags = [features[torch.tensor(c['bag_indices'], dtype=torch.long)] for c in candidates]
            rows = []
            for start in range(0, len(bags), 64):
                batch_c = candidates[start:start + 64]
                logits = s1.forward_bags(model, bags[start:start + 64], device)
                probs = torch.softmax(logits, dim=1).cpu().tolist()
                for c, pp in zip(batch_c, probs):
                    pred = int(max(range(3), key=lambda x: pp[x]))
                    rows.append({'candidate_id': int(c['candidate_id']), 'score': float(c['score']), 'label': int(c['label']), 'predicted_class': pred, 'background_prob': float(pp[0]), 'primary_prob': float(pp[1]), 'secondary_prob': float(pp[2]), 'fg_score': float(c['score']) * max(float(pp[1]), float(pp[2])), 'kind': c['kind'], 'box': c['box'], 'center': c['center'], 'matched_gt_id': c['matched_gt_id']})
            outputs.append({'slide_id': cache['slide_id'], 'case_id': cache['case_id'], 'gt_count': cache['gt_count'], 'gt_primary': cache['gt_primary'], 'gt_secondary': cache['gt_secondary'], 'candidates': rows})
            print(f'val outputs {i + 1}/{len(s1.cache_files("val"))} {cache["slide_id"]}', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'val_outputs.json').write_text(json.dumps(outputs, ensure_ascii=False), encoding='utf-8')
    (out / 'provenance.json').write_text(json.dumps({'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_epoch': ck.get('epoch'), 'test_used': False}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'completed', 'checkpoint_epoch': ck.get('epoch'), 'n_wsi': len(outputs), 'out': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
