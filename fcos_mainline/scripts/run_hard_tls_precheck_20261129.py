from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))

from single_class_early_training import SingleClassTLSFCOS
from tlsdet.model import make_grid_spec
from mapping_consolidation import boxes_level0_to_grid, grid_boxes_to_level0, patch_center_to_anchor_indices


CKPT = Path('/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt')
PRECHECK_OUT = Path('/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/FCOS_Hard_TLS_Localization_V1_20261129/precheck_summary.json')


def main() -> None:
    payload = torch.load(CKPT, map_location='cpu', weights_only=False)
    print('checkpoint_keys', sorted(payload.keys()))
    model_cfg = payload.get('config', {})
    model_state = payload.get('model') or payload.get('state_dict') or payload.get('model_state_dict')
    if model_state is None:
        raise KeyError('No model state field in checkpoint')
    input_dim = int(model_cfg.get('input_dim', model_state['projector.projection.0.weight'].shape[1]))
    model = SingleClassTLSFCOS(input_dim).cpu()
    missing, unexpected = model.load_state_dict(model_state, strict=False)

    coords = torch.tensor([[0, 0], [512, 0], [1024, 768], [1536, 2048]], dtype=torch.long)
    spec = make_grid_spec(coords, 512.0, (2048, 3072))
    indices = patch_center_to_anchor_indices(coords, spec, patch_extent_level0=float(spec.stride))
    boxes = torch.tensor([[100.0, 200.0, 900.0, 1200.0], [1100.0, 700.0, 1450.0, 1100.0]])
    prepared = boxes_level0_to_grid(boxes, spec)
    roundtrip_boxes = grid_boxes_to_level0(prepared, spec)

    coder_result = {'available': False}
    try:
        from torchvision.models.detection._utils import BoxLinearCoder
        coder = BoxLinearCoder(normalize_by_size=True)
        reference = torch.tensor([[10.0, 20.0, 30.0, 50.0], [100.0, 100.0, 140.0, 180.0]])
        target = torch.tensor([[12.0, 25.0, 32.0, 54.0], [95.0, 92.0, 155.0, 190.0]])
        anchors = reference
        encoded = coder.encode(anchors, target)
        decoded = coder.decode(encoded, anchors)
        coder_result = {'available': True, 'max_abs_error': float((decoded - target).abs().max()), 'encoded_shape': list(encoded.shape)}
    except Exception as exc:
        coder_result = {'available': False, 'error': repr(exc)}

    named = list(model.named_parameters())
    head_names = [name for name, _ in named if 'detector.head' in name]
    trainable_plan = [name for name in head_names if 'regression_head' in name]
    result = {
        'checkpoint': str(CKPT),
        'checkpoint_epoch': payload.get('epoch'),
        'model_cfg': model_cfg,
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
        'grid_spec': {'stride': spec.stride, 'width': spec.width, 'height': spec.height},
        'coords_to_indices': indices.tolist(),
        'prepared_boxes_grid': prepared.tolist(),
        'boxes_level0_grid_roundtrip_max_abs_error': float((roundtrip_boxes - boxes).abs().max()),
        'scale_condition_codes': {'patch_512': 0.0, 'patch_1024': 1.0},
        'box_coder_roundtrip': coder_result,
        'head_parameter_names': head_names,
        'proposed_trainable_regression_and_shared_centerness': trainable_plan,
        'all_parameter_count': sum(p.numel() for _, p in named),
        'proposed_trainable_parameter_count': sum(p.numel() for name, p in named if 'detector.head.regression_head' in name),
    }
    PRECHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    PRECHECK_OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
