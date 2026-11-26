#!/usr/bin/env python3
"""Benchmark official torchvision Mask R-CNN on one audited DeepTLS tile.

This is a resource/compatibility benchmark only.  It performs one actual
forward, backward and eval inference pass per configuration, but never calls
an optimizer step and does not produce a training checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.dataset import DeepTLSTileDataset, collate_tiles, read_csv
from deeptls.models import build_maskrcnn


def move_target(target: dict[str, Any], device):
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in target.items()}


def choose_tile(target_map: list[dict[str, str]], split: str) -> str:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in target_map:
        grouped.setdefault(row["tile_id"], []).append(row)
    candidates = []
    for tile_id, rows in grouped.items():
        if any(row.get("split_v2") == split for row in rows):
            classes = {row.get("class_id") for row in rows}
            candidates.append((len(rows) >= 2 and len(classes) >= 2, len(rows), tile_id))
    if not candidates:
        raise RuntimeError(f"no target tile found for split={split}")
    candidates.sort(key=lambda item: (-int(item[0]), -item[1], item[2]))
    return candidates[0][2]


def timed(call, device, torch):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    output = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return output, time.perf_counter() - started


def run_configuration(tile, target, input_size: int, amp: bool, device, torch, torchvision_version: str):
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model, resolved_variant, constructor_name = build_maskrcnn(
        num_classes=3,
        variant="resnet50_fpn_v2",
        min_size=input_size,
        max_size=input_size,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )
    model.to(device)
    image = tile.to(device)
    target_device = move_target(target, device)
    autocast = torch.cuda.amp.autocast if device.type == "cuda" else None

    def context():
        return autocast(dtype=torch.float16) if amp and autocast else __import__("contextlib").nullcontext()

    model.train()
    model.zero_grad(set_to_none=True)

    def train_call():
        with context():
            losses = model([image], [target_device])
            total = sum(losses.values())
        if not torch.isfinite(total).item():
            raise RuntimeError(f"non-finite loss: {losses}")
        total.backward()
        return losses, total

    try:
        (losses, total), backward_seconds = timed(train_call, device, torch)
        loss_values = {key: float(value.detach().cpu()) for key, value in losses.items()}
        model.eval()

        def inference_call():
            with torch.no_grad():
                with context():
                    return model([image])

        predictions, inference_seconds = timed(inference_call, device, torch)
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else None
        )
        return {
            "status": "PASS",
            "input_size": input_size,
            "amp": amp,
            "torchvision_version": torchvision_version,
            "constructor": constructor_name,
            "resolved_variant": resolved_variant,
            "official_weights": weights.url,
            "new_tls_heads": ["roi_heads.box_predictor", "roi_heads.mask_predictor"],
            "target_instance_count": len(target["boxes"]),
            "loss_total": float(total.detach().cpu()),
            "losses": loss_values,
            "forward_backward_seconds": backward_seconds,
            "inference_seconds": inference_seconds,
            "prediction_count": int(predictions[0]["boxes"].shape[0]),
            "cuda_peak_memory_mb": peak_memory_mb,
        }
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--split", default="train")
    parser.add_argument("--input-sizes", default="512,768,1024,1280")
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--report-prefix", default="phase5_maskrcnn_benchmark")
    args = parser.parse_args()

    import torch
    import torchvision

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("GPU benchmark requires CUDA")
    torch.cuda.set_device(device)
    data_root = args.deeptls_root / "data/manifests/deeptls"
    manifest_path = data_root / f"{args.input_prefix}_manifest.csv"
    target_path = data_root / f"{args.input_prefix}_target_map.csv"
    target_rows = read_csv(target_path)
    tile_id = choose_tile(target_rows, args.split)
    dataset = DeepTLSTileDataset(
        manifest_path=manifest_path,
        target_map_path=target_path,
        old_root=args.old_root,
        split=args.split,
        tile_id=tile_id,
    )
    image, target, metadata = dataset[0]
    input_sizes = [int(value) for value in args.input_sizes.split(",") if value.strip()]
    results = []
    for input_size in input_sizes:
        for amp in (False, True):
            started = time.perf_counter()
            try:
                result = run_configuration(image, target, input_size, amp, device, torch, torchvision.__version__)
            except Exception as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                result = {
                    "status": "FAIL",
                    "input_size": input_size,
                    "amp": amp,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            result["wall_seconds_including_setup"] = time.perf_counter() - started
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    result = {
        "status": "PASS_WITH_LIMITATION" if all(item["status"] == "PASS" for item in results) else "FAIL_PARTIAL",
        "task": "official torchvision Mask R-CNN GPU benchmark",
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "input_prefix": args.input_prefix,
        "split": args.split,
        "tile_id": metadata["tile_id"],
        "wsi_id": metadata["wsi_id"],
        "target_instance_count": len(target["boxes"]),
        "image_shape_chw": list(image.shape),
        "new_tls_heads": ["roi_heads.box_predictor", "roi_heads.mask_predictor"],
        "results": results,
        "limitations": [
            "One representative positive tile; not a throughput or training estimate.",
            "No optimizer step and no checkpoint was written.",
            "AMP result is a compatibility check, not evidence of numerical equivalence.",
        ],
    }
    report_dir = args.deeptls_root / "reports/deeptls"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{args.report_prefix}.json"
    md_path = report_dir / f"{args.report_prefix}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# DeepTLS official Mask R-CNN GPU benchmark",
        "",
        f"Status: **{result['status']}**; device: `{device}`; tile: `{metadata['tile_id']}`; target instances: `{len(target['boxes'])}`.",
        "",
        "| input | AMP | status | forward+backward (s) | inference (s) | peak memory (MB) | loss |",
        "|---:|:---:|---|---:|---:|---:|---:|",
    ]
    for item in results:
        lines.append(
            f"| {item['input_size']} | {item['amp']} | {item['status']} | "
            f"{item.get('forward_backward_seconds', '—')} | {item.get('inference_seconds', '—')} | "
            f"{item.get('cuda_peak_memory_mb', '—')} | {item.get('loss_total', '—')} |"
        )
    lines.extend(["", "No optimizer step was executed; no checkpoint was written."])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "report": str(json_path)}, ensure_ascii=False))
    return 0 if result["status"] != "FAIL_PARTIAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())

