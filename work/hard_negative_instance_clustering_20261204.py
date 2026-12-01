from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import binary_gated_abmil_20261130 as base


ROOT = base.ROOT
REPO = base.REPO
OUT = ROOT / "experiments/fcos_adapter_repair_v1/hard_negative_instance_clustering_20261204"
REPORT = REPO / "reports/experiments/hard_negative_instance_clustering_20261204"
BINARY_MANIFEST = ROOT / "experiments/fcos_adapter_repair_v1/binary_gated_abmil_20261130/binary_train_manifest.csv"
WP_REPORT = REPO / "reports/experiments/weak_positive_iteration_20261201"
WP_MANIFEST = WP_REPORT / "weak_positive_manifest.csv"
VAL_MANIFEST = base.VAL_MANIFEST
WP_CKPTS = {
    42: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_42/best.pt",
    43: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_43/best.pt",
    44: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_44/best.pt",
}
WP_SEED_PRED = {
    42: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_42/validation_predictions.csv",
    43: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_43/validation_predictions.csv",
    44: ROOT / "experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_44/validation_predictions.csv",
}
SEEDS = (42, 43, 44)
PATCH_DROP_FRACTION = 0.90
MIN_PATCHES_AFTER_DROP = 4
TRAIN_EPOCHS = 5
TRAIN_PATIENCE = 2
TRAIN_LR = 5e-5
TRAIN_WD = 1e-4
BATCH_SIZE = 64
FIXED_THRESHOLD = 0.37
BOX_NMS_IOU = 0.50
PAIR_AFFINITY_THRESHOLD = 0.50


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        candidates = []
        for idx in range(torch.cuda.device_count()):
            try:
                free, total = torch.cuda.mem_get_info(idx)
                candidates.append((int(free), idx, int(total)))
            except Exception:
                candidates.append((0, idx, 0))
        free, idx, _ = max(candidates)
        if free < 2 * 1024**3:
            return torch.device("cpu")
        torch.cuda.set_device(idx)
        return torch.device(f"cuda:{idx}")
    return base.resolve_device(spec)


def parse_ids(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    return [int(x) for x in json.loads(value)]


def parse_center(value: object) -> list[float]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return [float(value[0]), float(value[1])]


def box_area(box: list[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(box_area(a) + box_area(b) - inter, 1e-12)


def row_key(row: dict) -> tuple[str, str]:
    return str(row["slide_id"]), str(row.get("proposal_id", row.get("candidate_id", "")))


def stable_seed(*parts: object) -> int:
    raw = "|".join(str(x) for x in parts).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def load_model_strict(path: Path, device: torch.device) -> base.TLSCandidateMIL:
    model = base.TLSCandidateMIL(1536, 256, 128, 2, 0.10).to(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model


def load_val_records(slides: dict[str, dict]) -> list[dict]:
    records = base.load_validation_records(slides)
    boxes = {
        (r["slide_id"], int(r["candidate_id"])): [float(r["box_x1"]), float(r["box_y1"]), float(r["box_x2"]), float(r["box_y2"])]
        for r in read_csv(VAL_MANIFEST)
    }
    for row in records:
        row["box"] = boxes[(row["slide_id"], int(row["candidate_id"]))]
        row["bag_indices_list"] = parse_ids(row["bag_indices"])
    return records


def audit_inputs() -> dict:
    required = [BINARY_MANIFEST, WP_MANIFEST, VAL_MANIFEST, *WP_CKPTS.values(), *WP_SEED_PRED.values()]
    missing = [str(p) for p in required if not p.exists()]
    train_slides = base.load_slides("train")
    val_slides = base.load_slides("val")
    ds = base.BinaryBagDataset(BINARY_MANIFEST, train_slides) if not missing else None
    val_records = load_val_records(val_slides) if not missing else []
    wp_pred = read_csv(WP_SEED_PRED[42]) if WP_SEED_PRED[42].exists() else []
    binary_rows = read_csv(BINARY_MANIFEST) if BINARY_MANIFEST.exists() else []
    weak_rows = read_csv(WP_MANIFEST) if WP_MANIFEST.exists() else []
    summary = {
        "branch": "experiments/hard-negative-instance-clustering-20261204",
        "required_missing": missing,
        "train_wsi": len(train_slides),
        "val_wsi": len(val_slides),
        "train_manifest_rows": len(binary_rows),
        "train_supervised_rows": len(ds.rows) if ds else 0,
        "train_tls_rows": sum((r.get("binary_label") or "-1") == "1" and r.get("binary_training_use") == "1" for r in binary_rows),
        "train_background_rows": sum((r.get("binary_label") or "-1") == "0" and r.get("binary_training_use") == "1" for r in binary_rows),
        "wp50_weak_rows": sum(r.get("status") == "conservative_weak" and r.get("source") == "real_fcos_proposal" for r in weak_rows),
        "validation_candidates": len(val_records),
        "validation_gt": sum(len(x.get("gt", [])) for x in val_slides.values()),
        "wp50_prediction_rows_per_seed": len(wp_pred),
        "test_used": False,
        "coordinate_system": "Level-0 H5 patch centers and Level-0 candidate boxes/GT polygons",
        "checkpoint_hashes": {str(seed): sha256(path) for seed, path in WP_CKPTS.items() if path.exists()},
        "manifest_hashes": {
            "binary_train_manifest": sha256(BINARY_MANIFEST) if BINARY_MANIFEST.exists() else None,
            "weak_positive_manifest": sha256(WP_MANIFEST) if WP_MANIFEST.exists() else None,
            "validation_candidate_manifest": sha256(VAL_MANIFEST) if VAL_MANIFEST.exists() else None,
        },
    }
    if summary["validation_candidates"] != 1964 or summary["val_wsi"] != 57 or summary["validation_gt"] != 549:
        summary["validation_precondition"] = "FAIL"
    else:
        summary["validation_precondition"] = "PASS"
    summary["input_status"] = "FAIL" if missing else "PASS"
    REPORT.mkdir(parents=True, exist_ok=True)
    save_json(REPORT / "audit_inputs.json", summary)
    report = [
        "# Hard Negative + Instance Clustering Input Audit",
        "",
        f"- Branch: `{summary['branch']}`",
        f"- Train: {summary['train_wsi']} WSI; Validation: {summary['val_wsi']} WSI / {summary['validation_candidates']} candidates / {summary['validation_gt']} GT.",
        f"- Binary training rows: {summary['train_supervised_rows']}; TLS: {summary['train_tls_rows']}; Background: {summary['train_background_rows']}.",
        f"- WP50 conservative real weak rows: {summary['wp50_weak_rows']}.",
        f"- Validation precondition: **{summary['validation_precondition']}**.",
        f"- Input status: **{summary['input_status']}**.",
        "",
        "## Frozen scope",
        "",
        "FCOS, Features, Coordinates, candidate manifests and historical checkpoints are read-only. Test was not read. Validation predictions are evaluation-only and are never used for mining or training.",
        "",
        "## Existing implementation finding",
        "",
        "The historical `mine_hard_negatives()` only selected a Top-20% pool and mixed it at 25%; it did not implement the required 50/25/25 WSI-balanced stratified sampler, quarantine audit, or train-only pair-affinity clustering.",
    ]
    (REPORT / "audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def train_background_rows(ds: base.BinaryBagDataset) -> list[dict]:
    rows = []
    for row in ds.background:
        safe = (
            row.get("binary_training_use") == "1"
            and row.get("binary_ignore", "0") == "0"
            and row.get("uncertain", "0") != "1"
            and row.get("cross_class_ambiguous", "0") != "1"
            and row.get("background_polygon_contaminated", "0") != "1"
            and int(float(row.get("any_gt_polygon_patch_count", 0) or 0)) == 0
        )
        item = dict(row)
        item["mining_eligible"] = int(safe)
        item["quarantine_reason"] = "" if safe else "geometry_or_label_safety_check_failed"
        rows.append(item)
    return rows


def score_backgrounds(ds: base.BinaryBagDataset, rows: list[dict], checkpoint: Path, device: torch.device, seed: int) -> list[dict]:
    model = load_model_strict(checkpoint, device)
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            bags = [ds.bag(r, augment=False) for r in batch]
            p = base.ragged_forward(model, bags, device).softmax(1)[:, 1].cpu().tolist()
            for row, score in zip(batch, p):
                output.append({
                    "slide_id": row["slide_id"], "proposal_id": row["proposal_id"], "candidate_id": row.get("candidate_id", ""),
                    "bag_indices": row["bag_indices"], "bag_size": row["bag_size"], "binary_label": 0,
                    f"p_tls_seed{seed}": float(score), "native_score": row.get("native_score", row.get("score", "")),
                    "mining_eligible": row["mining_eligible"], "quarantine_reason": row["quarantine_reason"],
                })
    return output


def mine_hard_negative_pool(ds: base.BinaryBagDataset, device: torch.device) -> dict:
    rows = train_background_rows(ds)
    by_key: dict[tuple[str, str], dict] = {row_key(r): dict(r) for r in rows}
    for seed, checkpoint in WP_CKPTS.items():
        scored = score_backgrounds(ds, rows, checkpoint, device, seed)
        for item in scored:
            by_key[row_key(item)].update(item)
    eligible = [r for r in by_key.values() if int(r["mining_eligible"]) == 1]
    quarantine = [r for r in by_key.values() if int(r["mining_eligible"]) == 0]
    eligible.sort(key=lambda r: (-float(r["p_tls_seed42"] + r["p_tls_seed43"] + r["p_tls_seed44"]) / 3.0, r["slide_id"], r["proposal_id"]))
    n = len(eligible)
    hard_n = max(1, int(math.ceil(0.20 * n))) if n else 0
    semi_end = int(math.ceil(0.50 * n))
    hard, semi, random_pool = eligible[:hard_n], eligible[hard_n:semi_end], eligible[semi_end:]
    for rank, row in enumerate(eligible, start=1):
        mean_score = float(np.mean([float(row[f"p_tls_seed{s}"]) for s in SEEDS]))
        row.update({"p_tls_mean": mean_score, "p_tls_seed_std": float(np.std([float(row[f"p_tls_seed{s}"]) for s in SEEDS])), "rank": rank, "rank_fraction": rank / max(n, 1)})
        row["bucket"] = "hard" if rank <= hard_n else ("semi_hard" if rank <= semi_end else "random")
    for row in quarantine:
        row["bucket"] = "quarantine"
    write_csv(REPORT / "hard_negative_manifest.csv", eligible)
    write_csv(REPORT / "hard_negative_quarantine.csv", quarantine)
    by_wsi = defaultdict(Counter)
    for row in eligible:
        by_wsi[row["slide_id"]][row["bucket"]] += 1
    wsi_rows = [{"slide_id": sid, **dict(counts), "eligible_total": sum(counts.values())} for sid, counts in sorted(by_wsi.items())]
    write_csv(REPORT / "hard_negative_wsi_distribution.csv", wsi_rows)
    write_csv(REPORT / "hard_negative_sampling_distribution.csv", [{"bucket": k, "count": sum(r["bucket"] == k for r in eligible), "fraction": sum(r["bucket"] == k for r in eligible) / max(n, 1)} for k in ("hard", "semi_hard", "random")])
    summary = {
        "all_clean_background_rows": len(rows), "eligible_rows": n, "quarantine_rows": len(quarantine),
        "hard_rows": len(hard), "semi_hard_rows": len(semi), "random_rows": len(random_pool),
        "hard_definition": "global top 20% by mean WP50 Train-background P(TLS)",
        "semi_hard_definition": "ranks 20%-50% by mean WP50 Train-background P(TLS)",
        "sampling_definition": "WSI-balanced draw: 50% hard, 25% semi-hard, 25% random",
        "source_models": {str(s): str(WP_CKPTS[s]) for s in SEEDS}, "source_split": "Train only", "test_used": False,
    }
    save_json(REPORT / "hard_negative_summary.json", summary)
    save_json(OUT / "hard_negative_pool_index.json", {"eligible": len(eligible), "quarantine": len(quarantine), "summary": summary})
    return {"eligible": eligible, "quarantine": quarantine, "summary": summary}


def load_existing_hard_pool() -> dict | None:
    manifest = REPORT / "hard_negative_manifest.csv"
    quarantine = REPORT / "hard_negative_quarantine.csv"
    summary_path = REPORT / "hard_negative_summary.json"
    if not (manifest.exists() and quarantine.exists() and summary_path.exists()):
        return None
    eligible = read_csv(manifest)
    for row in eligible:
        row["binary_label"] = 0
    return {"eligible": eligible, "quarantine": read_csv(quarantine), "summary": json.loads(summary_path.read_text(encoding="utf-8"))}


def make_visual_audit(ds_slides: dict[str, dict], hard_rows: list[dict]) -> None:
    visual_dir = REPORT / "hard_negative_visual_audit"
    visual_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon, Rectangle
    except Exception as exc:
        (visual_dir / "README.md").write_text(f"Matplotlib unavailable: {exc}\n", encoding="utf-8")
        return
    selected = hard_rows[:12]
    for idx, row in enumerate(selected, start=1):
        slide = ds_slides[row["slide_id"]]
        ids = parse_ids(row["bag_indices"])
        centers = slide["_centers"][ids] if ids else np.zeros((0, 2))
        fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
        for gt in slide.get("gt", []):
            pts = np.asarray(gt["points"], dtype=float)
            ax.add_patch(MplPolygon(pts, closed=True, fill=False, lw=0.7, color="gray", alpha=0.45))
        if len(centers):
            ax.scatter(centers[:, 0], centers[:, 1], s=8, c="tab:orange", alpha=0.65, label="Bag patches")
        if row.get("box"):
            raw_box = ast.literal_eval(row["box"]) if isinstance(row["box"], str) else row["box"]
            b = [float(x) for x in raw_box]
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color="red", lw=1.4, label="candidate box"))
        ax.set_title(f"{row['bucket']} | mean P(TLS)={float(row['p_tls_mean']):.3f} | {row['slide_id']} / {row['proposal_id']}")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best", fontsize=7)
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(visual_dir / f"{idx:02d}_{row['bucket']}.png")
        plt.close(fig)
    (visual_dir / "README.md").write_text(
        "These are coordinate-space audit panels, not raw WSI histology images. Gray outlines are Train XML GT polygons, orange points are Bag patch centers, and red outlines are candidate boxes. They are used to check geometric contamination before treating high-score candidates as hard negatives.\n",
        encoding="utf-8",
    )


PAIR_FEATURES = ["box_iou", "center_distance_norm", "bag_jaccard", "log_area_ratio", "abs_dx_norm", "abs_dy_norm", "score_abs_diff", "bag_size_ratio"]


def pair_feature(a: dict, b: dict, patch_size: float) -> list[float]:
    box_a, box_b = a["box"], b["box"]
    dx = (float(a["center"][0]) - float(b["center"][0])) / max(patch_size, 1.0)
    dy = (float(a["center"][1]) - float(b["center"][1])) / max(patch_size, 1.0)
    a_ids = a.get("bag_indices_list")
    b_ids = b.get("bag_indices_list")
    ia = set(a_ids if a_ids is not None else parse_ids(a["bag_indices"]))
    ib = set(b_ids if b_ids is not None else parse_ids(b["bag_indices"]))
    union = max(len(ia | ib), 1)
    area_a, area_b = max(box_area(box_a), 1e-6), max(box_area(box_b), 1e-6)
    return [
        box_iou(box_a, box_b), math.hypot(dx, dy), len(ia & ib) / union,
        math.log(area_a / area_b), abs(dx), abs(dy), abs(float(a.get("native_score", 0.0)) - float(b.get("native_score", 0.0))),
        min(len(ia), len(ib)) / max(max(len(ia), len(ib)), 1),
    ]


def reliable_train_nodes(slides: dict[str, dict]) -> dict[str, list[dict]]:
    out = {}
    for sid, slide in slides.items():
        nodes = []
        for candidate in slide.get("candidates", []):
            matched = candidate.get("matched_gt_id")
            expanded = candidate.get("expanded_gt_ids", [])
            if matched in (None, "", -1) or candidate.get("kind") != "positive" or int(candidate.get("polluted", 0)) != 0:
                continue
            try:
                expanded_ids = [int(x) for x in expanded]
                gt_id = int(matched)
            except Exception:
                continue
            if len(expanded_ids) != 1 or expanded_ids[0] != gt_id:
                continue
            nodes.append({
                "slide_id": sid, "candidate_id": int(candidate["candidate_id"]), "gt_id": gt_id,
                "box": [float(x) for x in candidate["box"]], "center": [float(x) for x in candidate["center"]],
                "bag_indices": json.dumps(candidate.get("bag_indices", [])), "bag_indices_list": [int(x) for x in candidate.get("bag_indices", [])],
                "native_score": float(candidate.get("score", 0.0)), "patch_size": float(slide["_patch_size"]),
            })
        out[sid] = nodes
    return out


def build_pair_data(slides: dict[str, dict]) -> tuple[list[dict], dict]:
    nodes_by_wsi = reliable_train_nodes(slides)
    rows = []
    rng = random.Random(20261204)
    for sid, nodes in sorted(nodes_by_wsi.items()):
        by_gt = defaultdict(list)
        for node in nodes:
            by_gt[node["gt_id"]].append(node)
        same_pairs = []
        diff_pairs = []
        for group in by_gt.values():
            for a, b in itertools.combinations(group, 2):
                same_pairs.append((a, b, 1))
        for a, b in itertools.combinations(nodes, 2):
            if a["gt_id"] == b["gt_id"]:
                continue
            if math.dist(a["center"], b["center"]) <= 8.0 * float(slides[sid]["_patch_size"]):
                diff_pairs.append((a, b, 0))
        rng.shuffle(same_pairs); rng.shuffle(diff_pairs)
        cap = min(1000, max(len(same_pairs), len(diff_pairs)))
        same_pairs = same_pairs[:cap]
        diff_pairs = diff_pairs[:cap]
        for a, b, label in same_pairs + diff_pairs:
            feats = pair_feature(a, b, float(slides[sid]["_patch_size"]))
            rows.append({"slide_id": sid, "candidate_a": a["candidate_id"], "candidate_b": b["candidate_id"], "gt_a": a["gt_id"], "gt_b": b["gt_id"], "same_instance": label, **dict(zip(PAIR_FEATURES, feats))})
    wsi_ids = sorted({r["slide_id"] for r in rows})
    holdout = {sid for idx, sid in enumerate(wsi_ids) if idx % 5 == 0}
    for row in rows:
        row["split"] = "holdout" if row["slide_id"] in holdout else "fit"
    summary = {"nodes": sum(len(v) for v in nodes_by_wsi.values()), "wsi": len(nodes_by_wsi), "pairs": len(rows), "positive_pairs": sum(r["same_instance"] == 1 for r in rows), "negative_pairs": sum(r["same_instance"] == 0 for r in rows), "fit_wsi": len(wsi_ids) - len(holdout), "holdout_wsi": len(holdout)}
    write_csv(REPORT / "pair_affinity_training_data.csv", rows)
    return rows, summary


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def fit_pair_model(rows: list[dict]) -> dict:
    if not rows or len({int(r["same_instance"]) for r in rows}) < 2:
        model = {"status": "UNAVAILABLE", "features": PAIR_FEATURES}
        save_json(REPORT / "pair_affinity_model.json", model)
        return model
    fit_rows = [r for r in rows if r["split"] == "fit"]
    x = np.asarray([[float(r[f]) for f in PAIR_FEATURES] for r in fit_rows], dtype=np.float64)
    y = np.asarray([int(r["same_instance"]) for r in fit_rows], dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-6] = 1.0
    z = (x - mean) / std
    z = np.column_stack([np.ones(len(z)), z])
    w = np.zeros(z.shape[1], dtype=np.float64)
    for _ in range(800):
        p = sigmoid(z @ w)
        grad = (z.T @ (p - y)) / max(len(y), 1) + np.r_[0.0, 1e-2 * w[1:]]
        w -= 0.15 * grad
    model = {"status": "PASS", "features": PAIR_FEATURES, "mean": mean.tolist(), "std": std.tolist(), "intercept": float(w[0]), "coef": w[1:].tolist(), "threshold": PAIR_AFFINITY_THRESHOLD, "fit_rows": len(fit_rows)}
    save_json(REPORT / "pair_affinity_model.json", model)
    for split in ("fit", "holdout"):
        rr = [r for r in rows if r["split"] == split]
        if not rr:
            continue
        xx = np.asarray([[float(r[f]) for f in PAIR_FEATURES] for r in rr])
        pp = pair_predict(model, xx)
        for r, p in zip(rr, pp):
            r["affinity"] = float(p)
    write_csv(REPORT / "pair_affinity_training_data.csv", rows)
    metrics = {}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        for split in ("fit", "holdout"):
            rr = [r for r in rows if r["split"] == split]
            if rr and len({int(r["same_instance"]) for r in rr}) == 2:
                y_true = [int(r["same_instance"]) for r in rr]
                p = [float(r["affinity"]) for r in rr]
                metrics[split] = {"rows": len(rr), "auroc": float(roc_auc_score(y_true, p)), "auprc": float(average_precision_score(y_true, p))}
    except Exception as exc:
        metrics["error"] = str(exc)
    model["metrics"] = metrics
    save_json(REPORT / "pair_affinity_model.json", model)
    return model


def pair_predict(model: dict, x: np.ndarray) -> np.ndarray:
    if model.get("status") != "PASS":
        return np.zeros(len(x), dtype=float)
    z = (x - np.asarray(model["mean"])) / np.asarray(model["std"])
    return sigmoid(float(model["intercept"]) + z @ np.asarray(model["coef"]))


def affinity_between(a: dict, b: dict, model: dict, patch_size: float) -> float:
    return float(pair_predict(model, np.asarray([pair_feature(a, b, patch_size)], dtype=float))[0]) if model.get("status") == "PASS" else float(geometry_fallback_affinity(a, b, patch_size))


def geometry_fallback_affinity(a: dict, b: dict, patch_size: float) -> float:
    f = pair_feature(a, b, patch_size)
    return float(0.45 * f[0] + 0.35 * f[2] + 0.20 * math.exp(-f[1] / 4.0))


def make_pair_nodes(records: list[dict]) -> list[dict]:
    return [{**r, "candidate_id": int(r["candidate_id"]), "center": parse_center(r["center"]), "box": [float(x) for x in r["box"]], "bag_indices_list": parse_ids(r["bag_indices"])} for r in records]


def cluster_nodes(nodes: list[dict], model: dict, min_score: float) -> list[dict]:
    chosen = [dict(r) for r in nodes if float(r["p_tls"]) >= min_score]
    chosen.sort(key=lambda r: (-float(r["p_tls"]), int(r["candidate_id"])))
    clusters: list[list[dict]] = []
    for node in chosen:
        assigned = None
        for idx, cluster in enumerate(clusters):
            if all(affinity_between(node, other, model, float(node["patch_size"])) >= PAIR_AFFINITY_THRESHOLD for other in cluster):
                assigned = idx
                break
        if assigned is None:
            clusters.append([node])
        else:
            clusters[assigned].append(node)
    out = []
    for cid, cluster in enumerate(clusters):
        if len(cluster) == 1:
            rep = cluster[0]
            cohesion = 1.0
        else:
            scores = []
            for candidate in cluster:
                aff = [affinity_between(candidate, other, model, float(candidate["patch_size"])) for other in cluster if other is not candidate]
                scores.append((float(np.mean(aff)), float(candidate["p_tls"]), candidate))
            cohesion = float(np.mean([x[0] for x in scores]))
            rep = max(scores, key=lambda x: (x[0], x[1]))[2]
        for node in cluster:
            node["cluster_id"] = cid
            node["cluster_size"] = len(cluster)
            node["cluster_cohesion"] = cohesion
            node["is_representative"] = int(node["candidate_id"] == rep["candidate_id"])
            node["representative_reason"] = "complete_link_medoid_then_score" if node["is_representative"] else "cluster_member"
        out.append(rep)
    return out


def hard_nms(rows: list[dict], min_score: float, iou_threshold: float = BOX_NMS_IOU) -> list[dict]:
    out = []
    for sid in sorted({r["slide_id"] for r in rows}):
        pending = [dict(r) for r in rows if r["slide_id"] == sid and float(r["p_tls"]) >= min_score]
        pending.sort(key=lambda r: -float(r["p_tls"]))
        for row in pending:
            if not any(box_iou(row["box"], kept["box"]) > iou_threshold for kept in out if kept["slide_id"] == sid):
                row["postprocess"] = "hard_nms"
                out.append(row)
    return out


def soft_nms(rows: list[dict], min_score: float, iou_threshold: float = BOX_NMS_IOU) -> list[dict]:
    out = []
    for sid in sorted({r["slide_id"] for r in rows}):
        pending = [dict(r) for r in rows if r["slide_id"] == sid]
        while pending:
            pending.sort(key=lambda r: -float(r["p_tls"]))
            current = pending.pop(0)
            if float(current["p_tls"]) < min_score:
                break
            current["postprocess"] = "soft_nms"
            out.append(current)
            for row in pending:
                iou = box_iou(current["box"], row["box"])
                if iou > iou_threshold:
                    row["p_tls"] = float(row["p_tls"]) * (1.0 - iou)
    return out


def postprocess(rows: list[dict], method: str, min_score: float, pair_model: dict) -> list[dict]:
    if method == "hard_nms":
        return hard_nms(rows, min_score)
    if method == "soft_nms":
        return soft_nms(rows, min_score)
    out = []
    for sid in sorted({r["slide_id"] for r in rows}):
        sid_nodes = [dict(r) for r in rows if r["slide_id"] == sid]
        out.extend(cluster_nodes(sid_nodes, pair_model, min_score))
    for row in out:
        row["postprocess"] = "bag_aware_clustering"
    return out


def center_match(rows: list[dict], slides: dict[str, dict]) -> dict:
    by_sid = defaultdict(list)
    for row in rows:
        by_sid[row["slide_id"]].append(row)
    tp = fp = fn = 0
    per = []
    for sid, slide in slides.items():
        used = set(); local_tp = local_fp = 0
        chosen = sorted(by_sid.get(sid, []), key=lambda r: -float(r["p_tls"]))
        for row in chosen:
            opts = [(math.dist(row["center"], g["center"]), i) for i, g in enumerate(slide.get("gt", [])) if i not in used]
            if opts:
                dist, idx = min(opts)
                if dist <= 2.0 * float(slide["_patch_size"]):
                    used.add(idx); local_tp += 1; continue
            local_fp += 1
        local_fn = len(slide.get("gt", [])) - len(used)
        tp += local_tp; fp += local_fp; fn += local_fn
        per.append({"slide_id": sid, "gt_count": len(slide.get("gt", [])), "pred_count": len(chosen), "tp_center": local_tp, "fp_center": local_fp, "fn_center": local_fn, "count_abs_error": abs(len(slide.get("gt", [])) - len(chosen))})
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-12)
    return {"tp_center": tp, "fp_center": fp, "fn_center": fn, "precision_center": p, "recall_center": r, "f1_center": f, "fp_per_wsi_center": fp / max(len(slides), 1), "total_count_mae": float(np.mean([x["count_abs_error"] for x in per])), "per": per}


def gt_polygon(gt: dict):
    from shapely.geometry import Polygon
    return Polygon(gt["points"]).buffer(0)


def gt_box(gt: dict) -> list[float]:
    pts = np.asarray(gt["points"], dtype=float)
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def overlap_iou(row: dict, gt: dict, mode: str) -> float:
    if mode == "box":
        return box_iou(row["box"], gt_box(gt))
    from shapely.geometry import box as shapely_box
    pred = shapely_box(*row["box"])
    poly = gt_polygon(gt)
    return float(pred.intersection(poly).area / max(pred.union(poly).area, 1e-12))


def iou_match(rows: list[dict], slides: dict[str, dict], mode: str, threshold: float) -> dict:
    by_sid = defaultdict(list)
    for row in rows:
        by_sid[row["slide_id"]].append(row)
    tp = fp = fn = 0; per = []
    for sid, slide in slides.items():
        used = set(); local_tp = local_fp = 0
        for row in sorted(by_sid.get(sid, []), key=lambda r: -float(r["p_tls"])):
            opts = [(overlap_iou(row, gt, mode), i) for i, gt in enumerate(slide.get("gt", [])) if i not in used]
            if opts:
                score, idx = max(opts)
                if score >= threshold:
                    used.add(idx); local_tp += 1; continue
            local_fp += 1
        local_fn = len(slide.get("gt", [])) - len(used)
        tp += local_tp; fp += local_fp; fn += local_fn
        per.append({"slide_id": sid, f"tp_{mode}_iou{int(threshold*100)}": local_tp, f"fp_{mode}_iou{int(threshold*100)}": local_fp, f"fn_{mode}_iou{int(threshold*100)}": local_fn})
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-12)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f, "fp_per_wsi": fp / max(len(slides), 1), "per": per}


def detection_ap(rows: list[dict], slides: dict[str, dict], mode: str, threshold: float) -> float:
    ordered = sorted(rows, key=lambda r: -float(r["p_tls"]))
    used = defaultdict(set); tp = []; fp = []
    total_gt = sum(len(s.get("gt", [])) for s in slides.values())
    for row in ordered:
        sid = row["slide_id"]; opts = [(overlap_iou(row, gt, mode), i) for i, gt in enumerate(slides[sid].get("gt", [])) if i not in used[sid]]
        if opts and max(opts)[0] >= threshold:
            used[sid].add(max(opts)[1]); tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    if not tp or total_gt == 0:
        return 0.0
    tp_cum = np.cumsum(tp); fp_cum = np.cumsum(fp)
    recall = tp_cum / total_gt; precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    mrec = np.r_[0.0, recall, 1.0]; mpre = np.r_[0.0, precision, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def metrics_for_method(rows: list[dict], slides: dict[str, dict], method: str, pair_model: dict, threshold: float = FIXED_THRESHOLD) -> tuple[dict, list[dict]]:
    fixed = postprocess(rows, method, threshold, pair_model)
    all_rows = postprocess(rows, method, 0.0, pair_model)
    center = center_match(fixed, slides)
    box50 = iou_match(fixed, slides, "box", 0.50)
    box75 = iou_match(fixed, slides, "box", 0.75)
    poly50 = iou_match(fixed, slides, "polygon", 0.50)
    poly75 = iou_match(fixed, slides, "polygon", 0.75)
    row = {
        "method": method, "threshold": threshold, "n_fixed_predictions": len(fixed), "n_all_predictions_after_postprocess": len(all_rows),
        **{k: v for k, v in center.items() if k != "per"},
        "precision_box_iou50": box50["precision"], "recall_box_iou50": box50["recall"], "f1_box_iou50": box50["f1"],
        "precision_box_iou75": box75["precision"], "recall_box_iou75": box75["recall"], "f1_box_iou75": box75["f1"],
        "precision_polygon_iou50": poly50["precision"], "recall_polygon_iou50": poly50["recall"], "f1_polygon_iou50": poly50["f1"],
        "precision_polygon_iou75": poly75["precision"], "recall_polygon_iou75": poly75["recall"], "f1_polygon_iou75": poly75["f1"],
        "ap50_box": detection_ap(all_rows, slides, "box", 0.50), "ap75_box": detection_ap(all_rows, slides, "box", 0.75),
        "ap50_polygon": detection_ap(all_rows, slides, "polygon", 0.50), "ap75_polygon": detection_ap(all_rows, slides, "polygon", 0.75),
    }
    aps = [detection_ap(all_rows, slides, "box", t) for t in np.arange(0.50, 1.00, 0.05)]
    row["map50_95_box"] = float(np.mean(aps))
    per = []
    for p in center["per"]:
        per.append({"method": method, **p})
    return row, per


def load_wp50_ensemble(records: list[dict]) -> list[dict]:
    maps = []
    for seed in SEEDS:
        saved = {(r["slide_id"], int(r["candidate_id"])): r for r in read_csv(WP_SEED_PRED[seed])}
        maps.append(saved)
    out = []
    for rec in records:
        key = (rec["slide_id"], int(rec["candidate_id"]))
        values = [float(m[key]["p_tls"]) for m in maps]
        out.append({**rec, "p_tls": float(np.mean(values)), "seed_std": float(np.std(values)), "n_seeds": len(values)})
    return out


def deterministic_bag(ds: base.BinaryBagDataset, row: dict, token: int) -> torch.Tensor:
    feats = ds.features(row["slide_id"])
    ids = torch.tensor(parse_ids(row["bag_indices"]), dtype=torch.long)
    if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(feats) or int(row["bag_size"]) != len(ids):
        raise ValueError(f"invalid train bag {row_key(row)}")
    if len(ids) >= 16:
        keep = max(MIN_PATCHES_AFTER_DROP, int(round(len(ids) * PATCH_DROP_FRACTION)))
        generator = torch.Generator(device="cpu").manual_seed(int(token) & 0x7FFFFFFF)
        ids = ids[torch.randperm(len(ids), generator=generator)[:keep]]
    return feats.index_select(0, ids).contiguous()


def wp50_rows(ds: base.BinaryBagDataset, weak: list[dict], seed: int, mode: str, pool_map: dict[str, list[dict]] | None = None) -> list[dict]:
    rng = random.Random(seed)
    keys = list(ds.groups); rng.shuffle(keys)
    n = (len(keys) // 32) * 32
    keys = keys[:n]
    positive = [rng.choice(ds.groups[k]) for k in keys]
    wrng = random.Random(seed + 99173)
    weak_groups = defaultdict(list)
    for row in weak:
        weak_groups[(row["slide_id"], str(row["gt_id"]))].append(row)
    selected_pos = []
    for row in positive:
        key = (row["slide_id"], str(row["gt_id"]))
        if key in weak_groups and wrng.random() < 0.20:
            selected_pos.append({**wrng.choice(weak_groups[key]), "weight": 0.5, "binary_label": 1})
        else:
            selected_pos.append({**row, "weight": 1.0, "binary_label": 1})
    extras = [key for key in weak_groups if key not in ds.groups]
    wrng.shuffle(extras)
    for key in extras[: (len(extras) // 32) * 32]:
        selected_pos.append({**wrng.choice(weak_groups[key]), "weight": 0.5, "binary_label": 1})
    total = len(selected_pos)
    backgrounds = []
    if mode == "control":
        by_wsi = defaultdict(list)
        for row in ds.background:
            by_wsi[row["slide_id"]].append(row)
        sids = sorted(by_wsi)
        for _ in range(total):
            sid = rng.choice(sids)
            backgrounds.append({**rng.choice(by_wsi[sid]), "weight": 1.0, "binary_label": 0})
    else:
        if not pool_map:
            raise RuntimeError("hard pool map missing")
        bucket_rng = random.Random(seed + 718)
        bucket_names = ["hard"] * 50 + ["semi_hard"] * 25 + ["random"] * 25
        for _ in range(total):
            bucket = bucket_names[bucket_rng.randrange(len(bucket_names))]
            available = pool_map.get(bucket) or pool_map.get("random") or pool_map.get("semi_hard") or pool_map.get("hard")
            by_wsi = defaultdict(list)
            for row in available:
                by_wsi[row["slide_id"]].append(row)
            sid = bucket_rng.choice(sorted(by_wsi))
            backgrounds.append({**bucket_rng.choice(by_wsi[sid]), "weight": 1.0, "binary_label": 0, "sampled_bucket": bucket})
    return [row for i in range(0, total, 32) for row in selected_pos[i:i + 32] + backgrounds[i:i + 32]]


def evaluate_model(model: base.TLSCandidateMIL, records: list[dict], slides: dict[str, dict], device: torch.device, feature_cache: dict[str, torch.Tensor] | None = None) -> list[dict]:
    model.eval(); cache = feature_cache if feature_cache is not None else {}; out = []
    with torch.inference_mode():
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            bags = [base.load_record_bag(row, slides, cache) for row in batch]
            p = base.ragged_forward(model, bags, device).softmax(1)[:, 1].cpu().tolist()
            out.extend([{**row, "p_tls": float(score)} for row, score in zip(batch, p)])
    return out


def train_arm(ds: base.BinaryBagDataset, weak: list[dict], pool_map: dict[str, list[dict]], train_slides: dict[str, dict], val_records: list[dict], val_slides: dict[str, dict], pair_model: dict, device: torch.device, seed: int, arm: str) -> dict:
    dest = OUT / "training" / f"seed_{seed}" / arm
    dest.mkdir(parents=True, exist_ok=True)
    init_ckpt = WP_CKPTS[seed]
    best_path = dest / "checkpoints" / "best.pt"
    last_path = dest / "checkpoints" / "last.pt"
    (dest / "checkpoints").mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    model = load_model_strict(init_ckpt, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WD)
    history = []; best_score = -1.0; stale = 0; start_epoch = 1
    val_feature_cache: dict[str, torch.Tensor] = {}
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True); optimizer.load_state_dict(ck["optimizer"])
        history = ck["history"]; best_score = ck["best_score"]; stale = ck["stale"]; start_epoch = int(ck["epoch"]) + 1
        # Older interrupted runs wrote last.pt before updating the best-state
        # fields.  Recover the selection score from best_metrics.json when
        # available so a resume cannot replace a better checkpoint with a
        # worse later epoch.
        best_metrics_path = dest / "best_metrics.json"
        if best_metrics_path.exists():
            best_row = json.loads(best_metrics_path.read_text(encoding="utf-8"))
            best_f1 = float(best_row.get("selection_f1", -1.0))
            best_recall = float(best_row.get("selection_recall", 0.0))
            best_score = best_f1 if best_recall >= 0.70 else best_f1 - 1.0
    for epoch in range(start_epoch, TRAIN_EPOCHS + 1):
        rows = wp50_rows(ds, weak, seed * 1000 + epoch, "control" if arm == "CONTROL" else "hard", pool_map)
        model.train(); losses = []; sampled = Counter()
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            bags = [deterministic_bag(ds, row, stable_seed(seed, arm, epoch, row_key(row))) for row in batch]
            logits = base.ragged_forward(model, bags, device)
            labels = torch.tensor([int(row["binary_label"]) for row in batch], dtype=torch.long, device=device)
            weights = torch.tensor([float(row.get("weight", 1.0)) for row in batch], dtype=torch.float32, device=device)
            loss = (F.cross_entropy(logits, labels, reduction="none") * weights).sum() / weights.sum().clamp_min(1e-6)
            optimizer.zero_grad(set_to_none=True); loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise RuntimeError(f"nonfinite training state seed={seed} arm={arm} epoch={epoch}")
            optimizer.step(); losses.append(float(loss.detach()))
            sampled.update(str(row.get("sampled_bucket", "control")) for row in batch if int(row["binary_label"]) == 0)
        val_out = evaluate_model(model, val_records, val_slides, device, val_feature_cache)
        fixed = metrics_for_method(val_out, val_slides, "hard_nms", pair_model)[0]
        eligible = [r for r in [metrics_for_method(val_out, val_slides, "hard_nms", pair_model, t)[0] for t in (0.25, 0.37, 0.50, 0.65)] if r["recall_center"] >= 0.70]
        selected = max(eligible or [fixed], key=lambda r: (r["f1_center"], r["recall_center"], -r["fp_per_wsi_center"]))
        row = {"arm": arm, "seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), "selection_threshold": selected["threshold"], "selection_f1": selected["f1_center"], "selection_recall": selected["recall_center"], "selection_precision": selected["precision_center"], "fixed_0.37_f1": fixed["f1_center"], "fixed_0.37_recall": fixed["recall_center"], "fixed_0.37_precision": fixed["precision_center"], "fixed_0.37_fp_per_wsi": fixed["fp_per_wsi_center"], "fixed_0.37_count_mae": fixed["total_count_mae"], "sampled_background_counts": json.dumps(dict(sampled), sort_keys=True)}
        history.append(row)
        score = float(selected["f1_center"] if selected["recall_center"] >= 0.70 else selected["f1_center"] - 1.0)
        is_best = score > best_score + 1e-8
        if is_best:
            best_score = score; stale = 0
        else:
            stale += 1
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "history": history, "best_score": best_score, "stale": stale, "seed": seed, "arm": arm, "init_checkpoint": str(init_ckpt)}
        torch.save(payload, last_path)
        if is_best:
            torch.save(payload, best_path)
            write_csv(dest / "validation_predictions.csv", [{k: v for k, v in x.items() if k not in ("gt", "bag_indices_list")} for x in val_out])
            save_json(dest / "best_metrics.json", row)
        write_csv(dest / "training_history.csv", history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if stale >= TRAIN_PATIENCE:
            break
    if not best_path.exists():
        raise RuntimeError(f"no best checkpoint for {seed}/{arm}")
    best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    final_out = evaluate_model(model, val_records, val_slides, device, val_feature_cache)
    final_metric = metrics_for_method(final_out, val_slides, "hard_nms", pair_model)[0]
    write_csv(dest / "validation_predictions.csv", [{k: v for k, v in x.items() if k not in ("gt", "bag_indices_list")} for x in final_out])
    result = {"arm": arm, "seed": seed, "best_epoch": int(best_ck["epoch"]), "fixed_metric": final_metric, "checkpoint": str(best_path), "checkpoint_sha256": sha256(best_path), "init_checkpoint": str(init_ckpt), "init_checkpoint_sha256": sha256(init_ckpt), "history": history}
    save_json(dest / "result.json", result)
    return {**result, "predictions": final_out}


def ensemble_predictions(results: list[dict], records: list[dict]) -> list[dict]:
    maps = []
    for result in results:
        saved = {(r["slide_id"], int(r["candidate_id"])): r for r in read_csv(Path(result["checkpoint"]).parent.parent / "validation_predictions.csv")}
        maps.append(saved)
    out = []
    for row in records:
        values = [float(m[(row["slide_id"], int(row["candidate_id"]))]["p_tls"]) for m in maps]
        out.append({**row, "p_tls": float(np.mean(values)), "seed_std": float(np.std(values)), "n_seeds": len(values)})
    return out


def run_training(ds: base.BinaryBagDataset, weak: list[dict], hard_pool: dict, train_slides: dict[str, dict], val_records: list[dict], val_slides: dict[str, dict], pair_model: dict, device: torch.device) -> dict:
    pool_map = {bucket: [row for row in hard_pool["eligible"] if row["bucket"] == bucket] for bucket in ("hard", "semi_hard", "random")}
    results = []
    for seed in SEEDS:
        for arm in ("CONTROL", "HARD_NEGATIVE"):
            results.append(train_arm(ds, weak, pool_map, train_slides, val_records, val_slides, pair_model, device, seed, arm))
    rows = []
    for result in results:
        m = result["fixed_metric"]
        rows.append({"arm": result["arm"], "seed": result["seed"], "best_epoch": result["best_epoch"], "tp": m["tp_center"], "fp": m["fp_center"], "fn": m["fn_center"], "precision": m["precision_center"], "recall": m["recall_center"], "f1": m["f1_center"], "fp_per_wsi": m["fp_per_wsi_center"], "total_count_mae": m["total_count_mae"], "checkpoint": result["checkpoint"], "checkpoint_sha256": result["checkpoint_sha256"]})
    for arm in ("CONTROL", "HARD_NEGATIVE"):
        rr = [r for r in rows if r["arm"] == arm]
        for stat in ("mean", "sd"):
            fn = statistics.mean if stat == "mean" else statistics.stdev
            rows.append({"arm": arm, "seed": stat, "best_epoch": float(statistics.mean([r["best_epoch"] for r in rr])), "f1": fn([r["f1"] for r in rr]), "recall": fn([r["recall"] for r in rr]), "precision": fn([r["precision"] for r in rr]), "fp_per_wsi": fn([r["fp_per_wsi"] for r in rr]), "total_count_mae": fn([r["total_count_mae"] for r in rr])})
    write_csv(REPORT / "seed_summary.csv", rows)
    save_json(REPORT / "training_provenance.json", {"seeds": list(SEEDS), "arms": ["CONTROL", "HARD_NEGATIVE"], "train_epochs": TRAIN_EPOCHS, "patience": TRAIN_PATIENCE, "lr": TRAIN_LR, "weight_decay": TRAIN_WD, "batch_size": BATCH_SIZE, "gradient_clip": 10.0, "init_checkpoints": {str(s): str(WP_CKPTS[s]) for s in SEEDS}, "hard_pool_summary": hard_pool["summary"], "test_used": False, "validation_used_for_gradient": False})
    ensembles = {}
    for arm in ("CONTROL", "HARD_NEGATIVE"):
        arm_results = [r for r in results if r["arm"] == arm]
        pred = ensemble_predictions(arm_results, val_records)
        ensembles[arm] = pred
        write_csv(REPORT / f"validation_predictions_{arm.lower()}.csv", [{k: v for k, v in r.items() if k not in ("gt", "bag_indices_list")} for r in pred])
    return {"results": results, "ensembles": ensembles}


def detection_unit_tests(slides: dict[str, dict], pair_model: dict) -> dict:
    slide = next(iter(slides.values())) if slides else {"gt": [], "_patch_size": 256.0}
    gt = slide.get("gt", [])
    if gt:
        g0 = gt[0]
        center = list(g0["center"])
    else:
        center = [0.0, 0.0]
    def node(cid, x, y, score=0.9, box=None, bag=None):
        return {"slide_id": "synthetic", "candidate_id": cid, "center": [x, y], "p_tls": score, "box": box or [x - 5, y - 5, x + 5, y + 5], "bag_indices_list": bag or [cid], "patch_size": 10.0}
    isolated = node(1, 0, 0)
    repeated = [node(i, 100 + i * 0.5, 100 + i * 0.5, 0.8 - i * 0.01, [95, 95, 110, 110], [1, 2, 3]) for i in range(5)]
    adjacent = [node(20, 0, 0, 0.9, [0, 0, 20, 20], [1, 2]), node(21, 18, 0, 0.85, [8, 0, 28, 20], [3, 4])]
    tests = {}
    tests["isolated_background_remains_fp"] = len(hard_nms([isolated], 0.37)) == 1
    tests["five_overlapping_background_candidates_dedup_to_one"] = len(hard_nms(repeated, 0.37)) == 1
    tests["adjacent_candidates_not_forced_by_box_overlap"] = len(cluster_nodes(adjacent, {"status": "UNAVAILABLE"}, 0.37)) == 2
    tests["empty_prediction"] = center_match([], {"synthetic": {"gt": [], "_patch_size": 10.0}})["tp_center"] == 0
    tests["empty_gt_prediction_is_fp"] = center_match([isolated], {"synthetic": {"gt": [], "_patch_size": 10.0}})["fp_center"] == 1
    tests["high_score_offset_is_not_iou_tp"] = iou_match([node(30, 100, 100, 0.99, [100, 100, 110, 110])], {"synthetic": {"gt": [{"points": [(0, 0), (10, 0), (10, 10), (0, 10)], "center": [5, 5]}], "_patch_size": 10.0}}, "box", 0.5)["tp"] == 0
    passed = all(tests.values())
    save_json(REPORT / "unit_test_results.json", {"status": "PASS" if passed else "FAIL", "tests": tests})
    if not passed:
        raise RuntimeError(f"unit tests failed: {tests}")
    return {"status": "PASS", "tests": tests}


def evaluate_all(wp_rows: list[dict], hard_rows: list[dict], control_rows: list[dict], val_slides: dict[str, dict], pair_model: dict, val_records: list[dict]) -> dict:
    all_models = {"WP50": wp_rows, "CONTROL_CONTINUATION": control_rows, "HARD_NEGATIVE": hard_rows}
    comparison = []; per_rows = []; clustering_rows = []
    for model_name, rows in all_models.items():
        for method in ("hard_nms", "soft_nms", "bag_aware_clustering"):
            metric, per = metrics_for_method(rows, val_slides, method, pair_model, FIXED_THRESHOLD)
            comparison.append({"model": model_name, "postprocess": method, **metric})
            per_rows.extend({"model": model_name, **r} for r in per)
            if method == "bag_aware_clustering":
                clustered = postprocess(rows, method, FIXED_THRESHOLD, pair_model)
                for r in clustered:
                    clustering_rows.append({"model": model_name, "slide_id": r["slide_id"], "candidate_id": r["candidate_id"], "p_tls": r["p_tls"], "cluster_id": r.get("cluster_id", ""), "cluster_size": r.get("cluster_size", 1), "cluster_cohesion": r.get("cluster_cohesion", 1.0), "is_representative": r.get("is_representative", 1), "representative_reason": r.get("representative_reason", "")})
    write_csv(REPORT / "final_comparison.csv", comparison)
    write_csv(REPORT / "per_wsi_metrics.csv", per_rows)
    write_csv(REPORT / "clustering_predictions.csv", clustering_rows)
    write_csv(REPORT / "matching_metrics.csv", comparison)
    save_json(REPORT / "evaluation_provenance.json", {"validation_candidates": len(val_records), "validation_wsi": len(val_slides), "validation_gt": sum(len(s.get("gt", [])) for s in val_slides.values()), "fixed_threshold": FIXED_THRESHOLD, "box_nms_iou": BOX_NMS_IOU, "pair_affinity_threshold": PAIR_AFFINITY_THRESHOLD, "test_used": False})
    eligible = [r for r in comparison if r["recall_center"] >= 0.70]
    recommended = max(eligible or comparison, key=lambda r: (r["f1_center"], -r["fp_per_wsi_center"], r["recall_center"]))
    report = [
        "# Hard Negative Mining + Instance-aware Clustering",
        "",
        "## Scope",
        "",
        "- FCOS, 1536-D Features, candidate manifest and historical checkpoints were frozen.",
        "- Hard-negative mining used Train only; Validation predictions were never used to create training rows.",
        "- Validation used 57 WSI / 1964 real FCOS candidates / 549 GT.",
        "- Fixed workpoint: P(TLS) >= 0.37 and original Box NMS IoU 0.50 unless the table states another postprocessor.",
        "",
        "## Recommendation",
        "",
        f"Recommended Validation workpoint by fixed recall-first ranking: `{recommended['model']} + {recommended['postprocess']}`; center F1={recommended['f1_center']:.4f}, recall={recommended['recall_center']:.4f}, precision={recommended['precision_center']:.4f}, FP/WSI={recommended['fp_per_wsi_center']:.2f}.",
        "This is a Validation-based engineering recommendation, not an independent generalization estimate.",
        "",
        "## Matching caveat",
        "",
        "Center-distance matching is retained for historical comparison. Box-IoU and Polygon-IoU matching are independent new metrics; AP is computed from all postprocessed scored predictions before the fixed 0.37 cutoff.",
        "",
        "## Evidence limits",
        "",
        "A high-score geometric Background remains a candidate for annotation-related uncertainty. Hard-negative rows were restricted to conservative clean Background rows and quarantined when safety checks failed. Bag-aware clustering uses Train-only pair affinity and complete-link assignment to avoid chain merging; it does not use GT at inference.",
        "",
        "## Artifacts",
        "",
        "- `hard_negative_manifest.csv`, `hard_negative_quarantine.csv`, `hard_negative_visual_audit/`",
        "- `pair_affinity_training_data.csv`, `pair_affinity_model.json`",
        "- `matching_metrics.csv`, `per_wsi_metrics.csv`, `clustering_predictions.csv`, `final_comparison.csv`",
    ]
    (REPORT / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"comparison": comparison, "recommended": recommended}


def run_all(device_spec: str) -> dict:
    # Keep the CPU side of ragged bag loading bounded.  This avoids
    # oversubscribing the shared HPC host while the selected CUDA device is
    # used for the model forward/backward.
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    audit_path = REPORT / "audit_inputs.json"
    summary = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else audit_inputs()
    if summary["input_status"] != "PASS" or summary["validation_precondition"] != "PASS":
        raise RuntimeError(f"input audit failed: {summary}")
    device = resolve_device(device_spec)
    train_slides = base.load_slides("train"); val_slides = base.load_slides("val")
    ds = base.BinaryBagDataset(BINARY_MANIFEST, train_slides)
    weak = [dict(r, binary_label=1, weight=0.5) for r in read_csv(WP_MANIFEST) if r.get("status") == "conservative_weak" and r.get("source") == "real_fcos_proposal"]
    hard_pool = load_existing_hard_pool() or mine_hard_negative_pool(ds, device)
    visual_dir = REPORT / "hard_negative_visual_audit"
    if len(list(visual_dir.glob("*.png"))) < 12:
        make_visual_audit(train_slides, hard_pool["eligible"])
    pair_model_path = REPORT / "pair_affinity_model.json"
    pair_summary_path = REPORT / "pair_affinity_summary.json"
    if pair_model_path.exists() and pair_summary_path.exists():
        pair_model = json.loads(pair_model_path.read_text(encoding="utf-8"))
        pair_summary = json.loads(pair_summary_path.read_text(encoding="utf-8"))
    else:
        pair_rows, pair_summary = build_pair_data(train_slides)
        pair_model = fit_pair_model(pair_rows)
        save_json(pair_summary_path, pair_summary)
    val_records = load_val_records(val_slides)
    unit = detection_unit_tests(val_slides, pair_model)
    train_result = run_training(ds, weak, hard_pool, train_slides, val_records, val_slides, pair_model, device)
    wp_rows = load_wp50_ensemble(val_records)
    hard_rows = train_result["ensembles"]["HARD_NEGATIVE"]
    control_rows = train_result["ensembles"]["CONTROL"]
    evaluation = evaluate_all(wp_rows, hard_rows, control_rows, val_slides, pair_model, val_records)
    config = {
        "experiment": "hard_negative_instance_clustering_20261204", "branch": "experiments/hard-negative-instance-clustering-20261204", "device": str(device), "seeds": list(SEEDS), "train_only_mining": True, "model": "TLSCandidateMIL binary 1536/256/128/2", "init": "corresponding WP50 seed checkpoint", "hard_pool": {"top_fraction": 0.20, "sampling": {"hard": 0.50, "semi_hard": 0.25, "random": 0.25}, "wsi_balanced": True}, "training": {"epochs": TRAIN_EPOCHS, "patience": TRAIN_PATIENCE, "lr": TRAIN_LR, "weight_decay": TRAIN_WD, "batch_size": BATCH_SIZE, "gradient_clip": 10.0, "patch_drop": "10% if K>=16, min 4"}, "pair_affinity": {"features": PAIR_FEATURES, "threshold": PAIR_AFFINITY_THRESHOLD, "complete_link": True, "train_split": "Train WSI only"}, "validation": {"wsi": 57, "candidates": 1964, "gt": 549, "threshold": FIXED_THRESHOLD, "box_nms_iou": BOX_NMS_IOU}, "test_used": False}
    save_json(REPORT / "experiment_config.json", config)
    (REPORT / "experiment_config.yaml").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "COMPLETED", "device": str(device), "audit": summary, "hard_pool": hard_pool["summary"], "pair": pair_summary, "unit_tests": unit, "evaluation": evaluation}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("audit", "mine", "pair", "train", "eval", "all"), default="all")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.stage == "all":
        result = run_all(args.device)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
        return
    # The staged entry points intentionally share the same audited code path; all is the supported full workflow.
    result = audit_inputs()
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
