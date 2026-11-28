#!/usr/bin/env python
from __future__ import annotations
import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINS = ("0-5", "6-15", "16-30", "31+")
CATS = ("both", "primary_only", "secondary_only")
SPLITS = ("train", "val", "test")
FRAC = {"train": 0.70, "val": 0.20, "test": 0.10}

def density_bin(n: int) -> str:
    return "0-5" if n <= 5 else "6-15" if n <= 15 else "16-30" if n <= 30 else "31+"

def group_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row)
    out = {}
    for case, rs in groups.items():
        v = {"slides": len(rs), "primary": sum(int(r["n_primary"]) for r in rs),
             "secondary": sum(int(r["n_secondary"]) for r in rs),
             "bins": {b: 0 for b in BINS}, "cats": {c: 0 for c in CATS}}
        for r in rs:
            v["bins"][density_bin(int(r["n_primary"]) + int(r["n_secondary"]))] += 1
            v["cats"][r["category"]] += 1
        out[case] = v
    return groups, out

def vector(stat):
    return [stat["slides"], stat["primary"], stat["secondary"],
            *[stat["bins"][b] for b in BINS], *[stat["cats"][c] for c in CATS]]

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def score(actual, target, total):
    # Relative squared error across slide count, class counts, density bins, and categories.
    value = 0.0
    for a, t, z in zip(actual, target, total):
        scale = max(abs(t), 1.0)
        value += ((a - t) / scale) ** 2
    return value

def summarize(rows):
    out = {}
    for split in SPLITS:
        rs = [r for r in rows if r["split"] == split]
        out[split] = {
            "n_slides": len(rs),
            "n_cases": len({r["case_id"] for r in rs}),
            "n_primary": sum(int(r["n_primary"]) for r in rs),
            "n_secondary": sum(int(r["n_secondary"]) for r in rs),
            "density_bins": {b: sum(density_bin(int(r["n_primary"]) + int(r["n_secondary"])) == b for r in rs) for b in BINS},
            "categories": {c: sum(r["category"] == c for r in rs) for c in CATS},
        }
    out["case_overlap"] = {
        a + "_" + b: len({r["case_id"] for r in rows if r["split"] == a} & {r["case_id"] for r in rows if r["split"] == b})
        for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]
    }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/splits/all_labeled.csv"))
    ap.add_argument("--output", default=str(ROOT / "data/splits_v2"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=300)
    args = ap.parse_args()
    rows = list(csv.DictReader(Path(args.input).open(encoding="utf-8-sig", newline="")))
    groups, stats = group_stats(rows)
    total = vector({"slides": len(rows), "primary": sum(int(r["n_primary"]) for r in rows),
                    "secondary": sum(int(r["n_secondary"]) for r in rows),
                    "bins": {b: sum(density_bin(int(r["n_primary"]) + int(r["n_secondary"])) == b for r in rows) for b in BINS},
                    "cats": {c: sum(r["category"] == c for r in rows) for c in CATS}})
    targets = {s: [v * FRAC[s] for v in total] for s in SPLITS}
    cases = list(groups)
    best = None
    for trial in range(args.trials):
        rng = random.Random(args.seed + trial)
        order = sorted(cases, key=lambda c: (stats[c]["slides"], stats[c]["primary"] + stats[c]["secondary"]), reverse=True)
        # Small random perturbation prevents deterministic greedy traps.
        order = order[:]
        rng.shuffle(order)
        order.sort(key=lambda c: (stats[c]["slides"], stats[c]["primary"] + stats[c]["secondary"]), reverse=True)
        actual = {s: [0] * len(total) for s in SPLITS}
        assignment = {}
        for case in order:
            v = vector(stats[case])
            candidates = []
            for s in SPLITS:
                after = add(actual[s], v)
                penalty = score(after, targets[s], total)
                # Prefer keeping the test split near its target size.
                if s == "test" and after[0] > targets[s][0] * 1.35:
                    penalty += 3.0
                candidates.append((penalty, s))
            _, chosen = min(candidates)
            assignment[case] = chosen
            actual[chosen] = add(actual[chosen], v)
        objective = sum(score(actual[s], targets[s], total) for s in SPLITS)
        if best is None or objective < best[0]:
            best = (objective, assignment, actual)
    assignment = best[1]
    for r in rows:
        r["split"] = assignment[r["case_id"]]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    fields = [k for k in rows[0].keys() if k != "split"]
    for s in SPLITS:
        with (out / f"{s}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows({k: r[k] for k in fields} for r in rows if r["split"] == s)
    summary = summarize(rows)
    summary["_meta"] = {"source": str(Path(args.input).resolve()), "seed": args.seed, "trials": args.trials,
                        "objective": best[0], "fractions": FRAC}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
