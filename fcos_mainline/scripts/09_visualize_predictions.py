#!/usr/bin/env python
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
from PIL import ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from tlsdet.config import load_config,resolve_project_path
from tlsdet.annotations import load_slide_annotations


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config/config.yaml'));ap.add_argument('--predictions',default=None);ap.add_argument('--max-slides',type=int,default=20);ap.add_argument('--slide-ids',default=None,help='Comma-separated slide IDs to render') ;args=ap.parse_args()
 cfg=load_config(args.config);pred_dir=resolve_project_path(cfg,cfg['paths']['prediction_dir']);pred_path=Path(args.predictions) if args.predictions else pred_dir/'test_predictions.json'
 wsi_dir=Path(cfg['paths']['wsi_dir']);link_dir=resolve_project_path(cfg,cfg['paths']['prepath_output_dir'])/'labeled_wsi_links';exts=cfg['wsi'].get('supported_extensions', ['.dyqx','.sdpc','.svs','.mdsx']);out=pred_dir/'visualizations';out.mkdir(parents=True,exist_ok=True)
 try:import openslide
 except ImportError as e:raise SystemExit('Install openslide-python and system OpenSlide to visualize WSI thumbnails.') from e
 preds=json.loads(pred_path.read_text(encoding='utf-8'))
 index={}
 for root in (link_dir, wsi_dir):
  if not root.exists(): continue
  for ext in exts:
   for p in root.rglob(f'*{ext}'):
    index.setdefault(p.stem,p)
 ann_index={}
 test_csv=resolve_project_path(cfg,cfg['paths']['split_dir'])/'test.csv'
 if test_csv.exists():
  with test_csv.open(encoding='utf-8-sig',newline='') as handle:
   for row in csv.DictReader(handle):
    ann_index[row['slide_id']]=load_slide_annotations(row['annotation_dir'])
 selected_ids={x for x in args.slide_ids.split(',') if x} if args.slide_ids else None
 chosen=[p for p in preds if selected_ids is None or p['slide_id'] in selected_ids]
 for rec in chosen[:args.max_slides]:
  sid=rec['slide_id'];path=index.get(sid)
  if path is None:print('skip missing WSI',sid);continue
  slide=openslide.OpenSlide(str(path));W,H=slide.dimensions;thumb=slide.get_thumbnail((1800,1800)).convert('RGB');tw,th=thumb.size;sx,sy=tw/W,th/H
  draw=ImageDraw.Draw(thumb)
  ann=ann_index.get(sid)
  if ann is not None:
   for gb,gl in zip(ann.boxes.tolist(),ann.labels.tolist()):
    x0,y0,x1,y1=gb; box=[x0*sx,y0*sy,x1*sx,y1*sy]
    draw.rectangle(box,outline=(40,180,40),width=2)
    draw.text((box[0],box[1]),'GT-P' if gl==0 else 'GT-S',fill=(40,180,40))
  for d in rec['detections']:
   x0,y0,x1,y1=d['box'];label=d['label'];score=d['score'];box=[x0*sx,y0*sy,x1*sx,y1*sy]
   # Primary=orange, Secondary=blue only for visualization readability.
   color=(220,120,0) if label==0 else (20,100,220)
   draw.rectangle(box,outline=color,width=3);draw.text((box[0],box[1]),f'{"P" if label==0 else "S"}:{score:.2f}',fill=color)
  thumb.save(out/f'{sid}.jpg',quality=92)
  slide.close()
 print('Saved visualizations to',out)

if __name__=='__main__':main()
