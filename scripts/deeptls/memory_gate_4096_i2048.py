#!/usr/bin/env python3
"""Bounded single-tile CUDA memory gate for the 4096 -> 2048 configuration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from PIL import Image
    from deeptls.models import build_maskrcnn

    args.output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(args.cache_dir.glob("*.png"))
    result = {
        "status": "NOT_RUN",
        "configuration": "4096->2048",
        "cache_dir": str(args.cache_dir),
        "input_size": args.input_size,
        "device": str(args.device),
        "sample_tile": str(files[0]) if files else "",
        "peak_memory_bytes": None,
        "elapsed_seconds": None,
    }
    started = time.perf_counter()
    try:
        if not files:
            raise FileNotFoundError(f"no cached 4096 tile in {args.cache_dir}")
        device = torch.device(args.device)
        image = np.asarray(Image.open(files[0]).convert("RGB"), dtype=np.uint8).copy()
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).to(device)
        model = build_maskrcnn(
            num_classes=2,
            variant="resnet50_fpn_v2",
            min_size=args.input_size,
            max_size=args.input_size,
            weights=None,
            rpn_pre_nms_top_n_train=50,
            rpn_post_nms_top_n_train=20,
            rpn_pre_nms_top_n_test=50,
            rpn_post_nms_top_n_test=20,
            box_detections_per_img=100,
        )[0].to(device).eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            prediction = model([tensor])
        if device.type == "cuda":
            result["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
        result.update({"status": "PASS", "prediction_count": int(len(prediction[0].get("boxes", [])))})
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            result.update({"status": "OOM", "error": str(exc).splitlines()[0]})
        else:
            result.update({"status": "FAIL", "error": repr(exc)})
    except Exception as exc:  # noqa: BLE001 - report the gate result explicitly.
        result.update({"status": "FAIL", "error": repr(exc)})
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in {"PASS", "OOM"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
