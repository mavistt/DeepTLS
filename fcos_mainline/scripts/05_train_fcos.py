#!/usr/bin/env python
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tlsdet.config import load_config,resolve_project_path
from tlsdet.dataset import FeatureSlideDataset,missing_feature_files
from tlsdet.model import make_grid_spec
from tlsdet.checkpoint import build_model,save_checkpoint
from tlsdet.eval_utils import collect_predictions,score_collected


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default=str(ROOT/'config/config.yaml'))
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--max-train',type=int,default=0,help='Limit train slides for a smoke run; 0 means all')
    ap.add_argument('--max-val',type=int,default=0,help='Limit validation slides for a smoke run; 0 means all')
    ap.add_argument('--epochs',type=int,default=0,help='Override config epochs; 0 means config value')
    ap.add_argument('--checkpoint-dir',default=None,help='Override checkpoint output directory')
    ap.add_argument('--resume',default=None,help='Resume a compatible checkpoint and continue from the next epoch')
    args=ap.parse_args()
    cfg=load_config(args.config);seed_all(int(cfg['project']['seed']))
    device=torch.device(args.device if args.device!='cuda' or torch.cuda.is_available() else 'cpu')
    split_dir=resolve_project_path(cfg,cfg['paths']['split_dir']);out=resolve_project_path(cfg,cfg['paths']['prepath_output_dir'])
    common=(cfg['_project_root'],out,cfg['prepath']['features_subdir'],cfg['prepath']['coords_subdir'])
    train_ds=FeatureSlideDataset(split_dir/'train.csv',*common)
    val_ds=FeatureSlideDataset(split_dir/'val.csv',*common)
    if args.max_train > 0:
        train_ds.records = train_ds.records[:args.max_train]
    if args.max_val > 0:
        val_ds.records = val_ds.records[:args.max_val]
    miss=missing_feature_files(train_ds)+missing_feature_files(val_ds)
    if miss:
        print('Feature extraction is incomplete. First missing entries:')
        for x in miss[:20]:print(x)
        raise SystemExit(2)
    first=train_ds[0];input_dim=int(first['patch_data'].features.shape[1])
    configured=cfg['model'].get('input_dim')
    if configured is not None and int(configured)!=input_dim:raise ValueError(f'config input_dim={configured}, actual={input_dim}')
    model=build_model(cfg['model'],input_dim).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=float(cfg['training']['lr']),weight_decay=float(cfg['training']['weight_decay']))
    amp=bool(cfg['training']['amp']) and device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    ckpt_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else resolve_project_path(cfg,cfg['paths']['checkpoint_dir'])
    if not ckpt_dir.is_absolute():
        ckpt_dir = resolve_project_path(cfg,ckpt_dir)
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    best_score=-1e18
    start_epoch=1
    if args.resume:
        payload=torch.load(args.resume,map_location=device,weights_only=False)
        model.load_state_dict(payload['model'])
        if payload.get('optimizer'):
            opt.load_state_dict(payload['optimizer'])
        start_epoch=int(payload.get('epoch',0))+1
        best_score=float(payload.get('best_metric',-1e18))
        print(f'Resumed {args.resume} at epoch {start_epoch}; best_score={best_score}')
    history=[]
    epochs = args.epochs if args.epochs > 0 else int(cfg['training']['epochs'])
    for epoch in range(start_epoch,epochs+1):
        model.train();order=list(range(len(train_ds)));random.Random(int(cfg['project']['seed'])+epoch).shuffle(order)
        running=0.0;parts={}
        bar=tqdm(order,desc=f'train {epoch}')
        for idx in bar:
            sample=train_ds[idx];pd=sample['patch_data'];spec=make_grid_spec(pd.coords,pd.patch_size_level0,pd.level_dim)
            features=pd.features.to(device,non_blocking=True);coords=pd.coords.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                losses=model.forward_train(features,coords,spec,sample['boxes'],sample['labels'],float(cfg['model']['min_target_cells']))
                loss=sum(losses.values())
            if not torch.isfinite(loss):
                print('WARNING non-finite loss, skip',sample['record'].slide_id,losses);continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),float(cfg['training']['grad_clip_norm']))
            scaler.step(opt);scaler.update()
            running+=float(loss.detach())
            for k,v in losses.items():parts[k]=parts.get(k,0.0)+float(v.detach())
            bar.set_postfix(loss=f'{float(loss):.3f}')
            del features,coords,losses,loss
            if device.type=='cuda':torch.cuda.empty_cache()
        # Validate once per epoch at a provisional threshold. Final threshold is tuned later.
        preds=collect_predictions(model,val_ds,device,internal_threshold=float(cfg['model']['score_threshold']))
        metrics,_=score_collected(preds,float(cfg['evaluation']['default_score_threshold']),float(cfg['evaluation']['center_match_tolerance_cells']))
        selection=float(metrics.get('center_f1',0.0))-0.005*float(metrics.get('mean_count_mae',1e6))
        row={'epoch':epoch,'train_loss':running/max(len(order),1),'val':metrics,'selection_score':selection};history.append(row)
        print(json.dumps(row,ensure_ascii=False,indent=2))
        save_checkpoint(ckpt_dir/'last.pt',model,opt,epoch,cfg,input_dim,best_score)
        if selection>best_score:
            best_score=selection;save_checkpoint(ckpt_dir/'best.pt',model,opt,epoch,cfg,input_dim,best_score)
            print('Saved new best:',ckpt_dir/'best.pt')
        (ckpt_dir/'history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Training finished. Best checkpoint:',ckpt_dir/'best.pt')

if __name__=='__main__':main()
