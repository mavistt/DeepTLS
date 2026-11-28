#!/usr/bin/env python
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from tlsdet.config import load_config,resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.checkpoint import load_checkpoint
from tlsdet.eval_utils import collect_predictions,score_collected
from tlsdet.refinement import refine_predictions_with_mil


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config/config.yaml'));ap.add_argument('--checkpoint',default=None);ap.add_argument('--mil-checkpoint',default=None);ap.add_argument('--prediction-dir',default=None);ap.add_argument('--device',default='cuda');args=ap.parse_args()
 cfg=load_config(args.config);device=torch.device(args.device if args.device!='cuda' or torch.cuda.is_available() else 'cpu')
 ckpt=Path(args.checkpoint) if args.checkpoint else resolve_project_path(cfg,cfg['paths']['checkpoint_dir'])/'best.pt'
 model,_=load_checkpoint(ckpt,device)
 split=resolve_project_path(cfg,cfg['paths']['split_dir']);out=resolve_project_path(cfg,cfg['paths']['prepath_output_dir'])
 ds=FeatureSlideDataset(split/'val.csv',cfg['_project_root'],out,cfg['prepath']['features_subdir'],cfg['prepath']['coords_subdir'])
 preds=collect_predictions(model,ds,device,internal_threshold=float(cfg['model']['score_threshold']))
 if args.mil_checkpoint:
  preds=refine_predictions_with_mil(preds,ds,args.mil_checkpoint,device)
 e=cfg['evaluation'];ths=np.arange(float(e['threshold_start']),float(e['threshold_end'])+1e-9,float(e['threshold_step']))
 rows=[]
 for t in ths:
  m,_=score_collected(preds,float(t),float(e['center_match_tolerance_cells']));m['threshold']=float(round(t,6));rows.append(m)
 # Exact joint count on a small validation split is high variance and selected
 # an overly conservative threshold in the previous run. Prefer the stable
 # count error first, then localization F1, and retain exact count as a tie-break.
 best=sorted(rows,key=lambda x:(x['mean_count_mae'],-x['center_f1'],-x['joint_count_exact_accuracy']))[0]
 outdir=Path(args.prediction_dir) if args.prediction_dir else resolve_project_path(cfg,cfg['paths']['prediction_dir']);outdir.mkdir(parents=True,exist_ok=True)
 (outdir/'threshold_search_val.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 (outdir/'selected_threshold.json').write_text(json.dumps(best,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Selected threshold from VALIDATION only:');print(json.dumps(best,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
