from __future__ import annotations

from pathlib import Path

import torch

from .model import TLSCandidateMIL


def load_mil_checkpoint(path: str | Path, device: torch.device) -> TLSCandidateMIL:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload.get("model_cfg", {})
    model = TLSCandidateMIL(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        attention_dim=int(cfg.get("attention_dim", 128)),
        dropout=float(cfg.get("dropout", 0.10)),
        num_classes=int(cfg.get("num_classes", 2)),
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


@torch.no_grad()
def refine_predictions_with_mil(outputs, dataset, checkpoint: str | Path, device: torch.device):
    model = load_mil_checkpoint(checkpoint, device)
    for out_idx, sample in enumerate(dataset):
        boxes = outputs[out_idx]["boxes"]
        if not len(boxes):
            continue
        centers = sample["patch_data"].centers
        bags, indices = [], []
        for det_idx, box in enumerate(boxes):
            mask = ((centers[:, 0] >= box[0]) & (centers[:, 0] <= box[2])
                    & (centers[:, 1] >= box[1]) & (centers[:, 1] <= box[3]))
            if bool(mask.any()):
                bags.append(sample["patch_data"].features[mask])
                indices.append(det_idx)
        keep = torch.zeros(len(boxes), dtype=torch.bool)
        for start in range(0, len(bags), 64):
            chunk = bags[start:start + 64]
            features = torch.cat(chunk, dim=0).to(device, non_blocking=True)
            sizes = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=device)
            bag_ids = torch.repeat_interleave(torch.arange(len(chunk), device=device), sizes)
            logits = model.forward_ragged(features, bag_ids, len(chunk)).class_logits
            probs = logits.softmax(dim=1).cpu()
            labels = probs.argmax(dim=1)
            for local, label in enumerate(labels.tolist()):
                det_idx = indices[start + local]
                if model.num_classes >= 3 and label == 2:
                    continue
                outputs[out_idx]["labels"][det_idx] = int(label)
                outputs[out_idx]["scores"][det_idx] *= probs[local, label]
                keep[det_idx] = True
        if model.num_classes >= 3:
            outputs[out_idx]["boxes"] = outputs[out_idx]["boxes"][keep]
            outputs[out_idx]["scores"] = outputs[out_idx]["scores"][keep]
            outputs[out_idx]["labels"] = outputs[out_idx]["labels"][keep]
    return outputs
