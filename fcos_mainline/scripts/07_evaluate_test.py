#!/usr/bin/env python
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from tlsdet.config import load_config,resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.checkpoint import load_checkpoint
from tlsdet.eval_utils import collect_predictions,score_collected,save_prediction_json
from tlsdet.refinement import refine_predictions_with_mil


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config/config.yaml'));ap.add_argument('--checkpoint',default=None);ap.add_argument('--mil-checkpoint',default=None);ap.add_argument('--prediction-dir',default=None);ap.add_argument('--device',default='cuda');args=ap.parse_args()
 cfg=load_config(args.config);device=torch.device(args.device if args.device!='cuda' or torch.cuda.is_available() else 'cpu')
 ckpt=Path(args.checkpoint) if args.checkpoint else resolve_project_path(cfg,cfg['paths']['checkpoint_dir'])/'best.pt';model,_=load_checkpoint(ckpt,device)
 pred_dir=Path(args.prediction_dir) if args.prediction_dir else resolve_project_path(cfg,cfg['paths']['prediction_dir']);sel=json.loads((pred_dir/'selected_threshold.json').read_text(encoding='utf-8'));thr=float(sel['threshold'])
 split=resolve_project_path(cfg,cfg['paths']['split_dir']);pre=resolve_project_path(cfg,cfg['paths']['prepath_output_dir'])
 ds=FeatureSlideDataset(split/'test.csv',cfg['_project_root'],pre,cfg['prepath']['features_subdir'],cfg['prepath']['coords_subdir'])
 preds=collect_predictions(model,ds,device,internal_threshold=float(cfg['model']['score_threshold']))
 if args.mil_checkpoint:
  preds=refine_predictions_with_mil(preds,ds,args.mil_checkpoint,device)
 metrics,per=score_collected(preds,thr,float(cfg['evaluation']['center_match_tolerance_cells']))
 (pred_dir/'test_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
 with (pred_dir/'test_per_slide.csv').open('w',newline='',encoding='utf-8-sig') as f:
  fields=list(per[0].__dict__.keys());w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(m.__dict__ for m in per)
 save_prediction_json(preds,pred_dir/'test_predictions.json',thr)
 print('FINAL TEST METRICS (test was not used to tune threshold):');print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
