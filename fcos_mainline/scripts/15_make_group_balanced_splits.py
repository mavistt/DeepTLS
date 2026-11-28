#!/usr/bin/env python3
"""Create a case-disjoint split from the unified center-target manifest.

The three grid64-dominant cases are kept in train and also emitted as a dense
stress manifest. This avoids a tiny test set dominated by three extreme cases.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
FRAC = {"train": .70, "val": .20, "test": .10}


def stats(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["case_id"]].append(r)
    out = {}
    for case, rs in groups.items():
        out[case] = {"rows": rs, "slides": len(rs),
                     "primary": sum(int(r["n_primary"]) for r in rs),
                     "secondary": sum(int(r["n_secondary"]) for r in rs),
                     "grid64": sum(int(r["exact64_count"]) > 0 for r in rs)}
    return out


def summarize(rows):
    out = {}
    for s in SPLITS:
        rs = [r for r in rows if r["split"] == s]
        out[s] = {"n_slides": len(rs), "n_cases": len({r["case_id"] for r in rs}),
                  "n_primary": sum(int(r["n_primary"]) for r in rs),
                  "n_secondary": sum(int(r["n_secondary"]) for r in rs),
                  "density_bins": dict(Counter(r["density_bin"] for r in rs)),
                  "categories": dict(Counter(r["category"] for r in rs)),
                  "grid64_slides": sum(int(r["exact64_count"]) > 0 for r in rs)}
    case_sets = {s: {r["case_id"] for r in rows if r["split"] == s} for s in SPLITS}
    out["case_overlap"] = {f"{a}_{b}": len(case_sets[a] & case_sets[b])
                            for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    return out


def objective(rows, targets):
    total_p = sum(int(r["n_primary"]) for r in rows)
    total_s = sum(int(r["n_secondary"]) for r in rows)
    score = 0.0
    for s in SPLITS:
        rs = [r for r in rows if r["split"] == s]
        ns = len(rs); nc = len({r["case_id"] for r in rs})
        tp = sum(int(r["n_primary"]) for r in rs); ts = sum(int(r["n_secondary"]) for r in rs)
        score += 30.0 * abs(ns - targets[s]["slides"]) / max(1, targets[s]["slides"])
        score += 10.0 * abs(nc - targets[s]["cases"]) / max(1, targets[s]["cases"])
        score += 8.0 * abs(tp - total_p * FRAC[s]) / max(1.0, total_p * FRAC[s])
        score += 8.0 * abs(ts - total_s * FRAC[s]) / max(1.0, total_s * FRAC[s])
        if s != "train" and tp and ts:
            score += 4.0 * abs(ts / tp - total_s / max(1, total_p))
    return score


def valid(rows, targets):
    sm = summarize(rows)
    if any(v != 0 for v in sm["case_overlap"].values()):
        return False
    for s in SPLITS:
        if abs(sm[s]["n_slides"] - targets[s]["slides"]) > 6 or sm[s]["n_cases"] == 0:
            return False
    for s in ("val", "test"):
        p, sec = sm[s]["n_primary"], sm[s]["n_secondary"]
        if p == 0 or sec == 0 or sec / p < .15 or sec / p > 1.5:
            return False
    if sm["val"]["grid64_slides"] or sm["test"]["grid64_slides"]:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "outputs/datasets/center_targets_v1/manifest.csv"))
    ap.add_argument("--output", default=str(ROOT / "data/splits_v3"))
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = list(csv.DictReader(Path(args.manifest).open(encoding="utf-8-sig", newline="")))
    gs = stats(rows); cases = list(gs)
    targets = {s: {"slides": round(len(rows) * FRAC[s]), "cases": round(len(cases) * FRAC[s])} for s in SPLITS}
    fixed_train = {c for c, v in gs.items() if v["grid64"] > 0}
    old_map = {}
    for s in SPLITS:
        p = ROOT / "data/splits" / f"{s}.csv"
        if p.exists():
            for r in csv.DictReader(p.open(encoding="utf-8-sig", newline="")):
                old_map.setdefault(r["case_id"], s)
    best = None
    for trial in range(args.trials):
        rng = random.Random(args.seed + trial)
        assignment = {c: "train" for c in fixed_train}
        remaining = [c for c in cases if c not in fixed_train]
        if trial == 0 and len(old_map) == len(cases):
            order = remaining[:]
        else:
            order = remaining[:]; rng.shuffle(order)
            order.sort(key=lambda c: gs[c]["slides"] + .01 * (gs[c]["primary"] + gs[c]["secondary"]), reverse=True)
        for c in order:
            if trial == 0 and c in old_map and c not in fixed_train:
                assignment[c] = old_map[c]; continue
            choices = []
            for s in SPLITS:
                assignment[c] = s
                partial = [dict(r, split=assignment[r["case_id"]]) for r in rows if r["case_id"] in assignment]
                penalty = objective(partial, targets)
                if s != "train" and len([r for r in partial if r["split"] == s]) > targets[s]["slides"] + 8:
                    penalty += 100
                choices.append((penalty, s))
            assignment[c] = min(choices)[1]
        candidate = [dict(r, split=assignment[r["case_id"]]) for r in rows]
        if valid(candidate, targets):
            score = objective(candidate, targets)
            if best is None or score < best[0]: best = (score, candidate)
    if best is None:
        raise SystemExit("No valid case-disjoint split found under hard constraints")
    chosen = best[1]; out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    fields = [k for k in chosen[0] if k != "split"]
    for s in SPLITS:
        with (out / f"{s}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows({k: r[k] for k in fields} for r in chosen if r["split"] == s)
    stress = [r for r in chosen if int(r["exact64_count"]) > 0]
    with (out / "dense_stress.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows({k: r[k] for k in fields} for r in stress)
    summary = summarize(chosen); summary["_meta"] = {"manifest": str(Path(args.manifest).resolve()),
        "seed": args.seed, "trials": args.trials, "objective": best[0], "fixed_train_grid64_cases": sorted(fixed_train),
        "policy": "case-disjoint; unified center targets; grid64 cases train/stress only"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
