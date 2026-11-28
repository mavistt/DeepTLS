#!/usr/bin/env python
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tlsdet.config import load_config,resolve_project_path
from tlsdet.dataset import FeatureSlideDataset,missing_feature_files
from tlsdet.feature_io import load_patch_data


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config/config.yaml'));ap.add_argument('--split',default='train');args=ap.parse_args()
    cfg=load_config(args.config);split_dir=resolve_project_path(cfg,cfg['paths']['split_dir']);out=resolve_project_path(cfg,cfg['paths']['prepath_output_dir'])
    ds=FeatureSlideDataset(split_dir/f'{args.split}.csv',cfg['_project_root'],out,cfg['prepath']['features_subdir'],cfg['prepath']['coords_subdir'])
    missing=missing_feature_files(ds)
    if missing:
        print(f'Missing {len(missing)}/{len(ds)} feature/coord pairs. First 20:')
        for x in missing[:20]: print(x)
        raise SystemExit(2)
    dims=[];rows=[]
    for rec in ds.records[:min(10,len(ds.records))]:
        fp,cp=ds.paths_for(rec);pd=load_patch_data(fp,cp);dims.append(pd.features.shape[1]);rows.append(len(pd.features))
        print(rec.slide_id, 'features',tuple(pd.features.shape),'coords',tuple(pd.coords.shape),'patch_size_level0',pd.patch_size_level0,'level_dim',pd.level_dim)
    print('OK. feature_dim(s)=',sorted(set(dims)),'patch-count range(sample)=',(min(rows),max(rows)))

if __name__=='__main__':main()
