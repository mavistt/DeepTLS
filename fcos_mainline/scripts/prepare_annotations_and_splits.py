#!/usr/bin/env python
from __future__ import annotations
import argparse,csv,json,re,shutil,tempfile,zipfile,sys
from pathlib import Path
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from tlsdet.annotations import load_slide_annotations,infer_case_id


def main():
    ap=argparse.ArgumentParser(description='Extract only annotated slides and create 70/10/20 train/test/val manifests.')
    ap.add_argument('--source-zip',required=True)
    ap.add_argument('--out-dir',default=str(ROOT/'data'))
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args();out=Path(args.out_dir);ann_out=out/'annotations_labeled';split_out=out/'splits'
    if ann_out.exists():shutil.rmtree(ann_out)
    ann_out.mkdir(parents=True);split_out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(args.source_zip) as z:z.extractall(td)
        roots=list(Path(td).rglob('xml'))
        src=roots[0] if roots else Path(td)
        rows=[]
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            if not (d/'Primary TLS.xml').exists() and not (d/'Secondary TLS.xml').exists():continue
            ann=load_slide_annotations(d)
            if len(ann.labels)==0:continue
            dst=ann_out/d.name;dst.mkdir()
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() in {'.xml','.json'}:shutil.copy2(f,dst/f.name)
            np=int((ann.labels==0).sum());ns=int((ann.labels==1).sum());cat='both' if np and ns else ('primary_only' if np else 'secondary_only')
            rows.append({'slide_id':d.name,'case_id':infer_case_id(d.name),'category':cat,'n_primary':np,'n_secondary':ns,'annotation_dir':str(Path('data/annotations_labeled')/d.name)})
    if len(rows)<10:raise RuntimeError(f'Only found {len(rows)} labeled slides; check zip layout.')
    n=len(rows);n_test=round(n*0.10);n_val=round(n*0.20)
    idx=list(range(n));y=[r['category'] for r in rows]
    rest,test=train_test_split(idx,test_size=n_test,random_state=args.seed,stratify=y)
    train,val=train_test_split(rest,test_size=n_val,random_state=args.seed,stratify=[rows[i]['category'] for i in rest])
    fields=list(rows[0].keys())
    for name,inds in [('train',sorted(train)),('test',sorted(test)),('val',sorted(val)),('all_labeled',range(n))]:
        with (split_out/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows[i] for i in inds)
    print(f'Prepared {n} labeled slides: train={len(train)}, test={len(test)}, val={len(val)}')
    print('NOTE: this development split is slide-level stratified. If multiple slides belong to one patient/case, there can be leakage; use a patient-group split for publication-grade evaluation.')

if __name__=='__main__':main()
