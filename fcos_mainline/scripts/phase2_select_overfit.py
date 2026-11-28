from __future__ import annotations

import argparse
import csv
from pathlib import Path


def choose(rows, category, targets):
    pool=[r for r in rows if r["category"]==category]
    out=[]
    for target in targets:
        candidates=[r for r in pool if r not in out]
        out.append(min(candidates,key=lambda r:abs(int(r["n_total"])-target)))
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--output",required=True); a=ap.parse_args()
    with Path(a.input).open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    selected=choose(rows,"primary_only",[1,5,31])+choose(rows,"secondary_only",[1,3,12])+choose(rows,"both",[3,16,31,50,84])
    # Add one additional mid-density mixed slide so the gate is not dominated by extremes.
    selected += choose([r for r in rows if r not in selected],"both",[10])
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]);
    for name in ("train.csv","val.csv"):
        with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(selected)
    with (out/"selection_manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["slide_id","category","n_primary","n_secondary","n_total","case_id"]); w.writeheader()
        for r in selected: w.writerow({k:r[k] for k in w.fieldnames})
    (out/"README.md").write_text("# Stage 2 overfit gate v2\n\nRepresentative subset from clean Train only: category and density strata are deliberately mixed; this is a fitting/target-path gate, not a generalization score. The original clean split is unchanged.\n",encoding="utf-8")
    print("selected",len(selected)); print("\n".join(f'{r["slide_id"]}\t{r["category"]}\t{r["n_total"]}' for r in selected))

if __name__=="__main__": main()
