from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
from phase2_common import build_datasets, dataset_provenance, save_json, validate_clean_inputs
from tlsdet.metrics import center_match_counts


def import_route(route: str):
    if route == "fcos_v2":
        from fcos_v2.train import FeatureGridFCOSV2, make_model, collect
        return make_model, collect
    if route == "centernet_v1":
        from centernet_v1.train import FeatureGridCenterNet, collect
        return lambda dim, cfg: FeatureGridCenterNet(dim, int(cfg.get("grid_dim", 64)), int(cfg.get("hidden_dim", 96))), collect
    raise ValueError(route)


def class_counts(output, threshold: float, cls: int) -> tuple[int, int, int]:
    gt_mask = output["gt_labels"] == cls; pred_mask = (output["labels"] == cls) & (output["scores"] >= threshold)
    g = output["gt_boxes"][gt_mask]; p = output["boxes"][pred_mask]; s = output["scores"][pred_mask]
    zeros_g = torch.zeros(len(g), dtype=torch.long); zeros_p = torch.zeros(len(p), dtype=torch.long)
    return center_match_counts(g, zeros_g, p, zeros_p, s, float(output["patch_size_level0"]) * 2.0)


def summarize(outputs, threshold: float) -> tuple[dict, list[dict]]:
    rows=[]; total_tp=total_fp=total_fn=0; cls={0:[0,0,0],1:[0,0,0]}; total_abs=[]; total_sq=[]
    for o in outputs:
        keep=o["scores"] >= threshold; labels=o["labels"][keep]; gp=int((o["gt_labels"]==0).sum()); gs=int((o["gt_labels"]==1).sum()); pp=int((labels==0).sum()); ps=int((labels==1).sum())
        tp,fp,fn=0,0,0
        for c in (0,1):
            a=class_counts(o,threshold,c)
            for i,v in enumerate(a): cls[c][i]+=v
            tp+=a[0]; fp+=a[1]; fn+=a[2]
        total_tp+=tp; total_fp+=fp; total_fn+=fn; total=gp+gs; pred_total=pp+ps; total_abs.append(abs(total-pred_total)); total_sq.append((total-pred_total)**2)
        rows.append({"slide_id":o["slide_id"],"gt_primary":gp,"pred_primary":pp,"gt_secondary":gs,"pred_secondary":ps,"gt_total":total,"pred_total":pred_total,"primary_abs_error":abs(gp-pp),"secondary_abs_error":abs(gs-ps),"total_abs_error":abs(total-pred_total),"exact_total":int(total==pred_total)})
    n=max(len(rows),1); precision=total_tp/max(total_tp+total_fp,1); recall=total_tp/max(total_tp+total_fn,1)
    metrics={"n_slides":len(rows),"primary_count_mae":sum(r["primary_abs_error"] for r in rows)/n,"secondary_count_mae":sum(r["secondary_abs_error"] for r in rows)/n,"total_count_mae":sum(total_abs)/n,"total_count_rmse":(sum(total_sq)/n)**0.5,"total_exact_count_accuracy":sum(r["exact_total"] for r in rows)/n,"joint_count_exact_accuracy":sum(int(r["gt_primary"]==r["pred_primary"] and r["gt_secondary"]==r["pred_secondary"]) for r in rows)/n,"center_precision":precision,"center_recall":recall,"center_f1":2*precision*recall/max(precision+recall,1e-12),"center_tp":total_tp,"center_fp":total_fp,"center_fn":total_fn}
    for c,name in ((0,"primary"),(1,"secondary")):
        tp,fp,fn=cls[c]; p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); metrics[f"{name}_precision"]=p; metrics[f"{name}_recall"]=r; metrics[f"{name}_f1"]=2*p*r/max(p+r,1e-12); metrics[f"{name}_tp"]=tp; metrics[f"{name}_fp"]=fp; metrics[f"{name}_fn"]=fn
    return metrics, rows


def save_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["slide_id"]); w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--route",choices=["fcos_v2","centernet_v1"],required=True); ap.add_argument("--run-dir",required=True); ap.add_argument("--split-dir",required=True); ap.add_argument("--checkpoint",default="best.pt"); ap.add_argument("--device",default="cuda"); a=ap.parse_args()
    root=ROOT; split=Path(a.split_dir); run=Path(a.run_dir); validate_clean_inputs(root,split); train,val,test=build_datasets(root,split); payload=torch.load(run/"checkpoints"/a.checkpoint,map_location="cpu",weights_only=False); maker,collector=import_route(a.route); model=maker(int(payload["input_dim"]),payload.get("config",{})).to(a.device if torch.cuda.is_available() else "cpu"); model.load_state_dict(payload["model"]); device=next(model.parameters()).device
    val_raw=collector(model,val,device,.01); test_raw=collector(model,test,device,.01) if test is not None else []
    thresholds=[round(x,2) for x in torch.arange(.05,.91,.05).tolist()]; sweep=[]
    for t in thresholds:
        m,_=summarize(val_raw,t); sweep.append({"threshold":t,**m})
    chosen=min(sweep,key=lambda r:(r["total_count_mae"]+r["primary_count_mae"]+r["secondary_count_mae"],-r["center_f1"]))["threshold"]
    vm,vr=summarize(val_raw,chosen); tm,tr=summarize(test_raw,chosen) if test_raw else ({},[])
    save_json(run/"unified_threshold_sweep.json",sweep); save_json(run/"unified_threshold_selection.json",{"selected_threshold":chosen,"selection_split":"val","selection_rule":"min total+class count MAE, F1 tie-break","checkpoint":a.checkpoint}); save_json(run/"unified_val_metrics.json",vm); save_json(run/"unified_test_metrics.json",tm); save_rows(run/"unified_val_per_slide.csv",vr); save_rows(run/"unified_test_per_slide.csv",tr); save_json(run/"unified_provenance.json",{"route":a.route,**dataset_provenance(root,split),"checkpoint":str(run/"checkpoints"/a.checkpoint),"checkpoint_epoch":payload.get("epoch"),"source_is_unchanged":True})
    print(json.dumps({"threshold":chosen,"val":vm,"test":tm},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
