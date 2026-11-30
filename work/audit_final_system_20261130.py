import csv, json, math, hashlib, sys
from pathlib import Path
import torch

ROOT=Path('/data2/lyt/TLS_Detection_Starter')
OUT=ROOT/'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130'
WORK=ROOT/'DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130/work'
sys.path.insert(0,str(WORK))
import final_abmil_optimization_20261130 as a

def load_model(kind, device):
    if kind=='M0':
        m=a.TLSCandidateMIL(1536,256,128,3,.10).to(device); p=torch.load(a.STAGE2,map_location=device,weights_only=False); m.load_state_dict(p['model'],strict=True); return m,False
    if kind=='M1':
        m=a.TLSCandidateMIL(1536,256,128,3,.10).to(device); p=torch.load(OUT/'checkpoints/M1_best.pt',map_location=device,weights_only=False); m.load_state_dict(p['model'],strict=True); return m,False
    if kind=='M3':
        m=a.ConfidenceMIL().to(device); p=torch.load(OUT/'checkpoints/M3_best.pt',map_location=device,weights_only=False); m.load_state_dict(p['model'],strict=True); return m,True
    m=a.CoreContextMIL(a.TLSCandidateMIL(1536,256,128,3,.10)).to(device); p=torch.load(OUT/'checkpoints/M4_best.pt',map_location=device,weights_only=False); m.load_state_dict(p['model'],strict=True); return m,False

def main():
    device=torch.device('cuda:6' if torch.cuda.is_available() else 'cpu'); val,val_slides=a.final_val_records(); train_raw,train_slides=a.final_train_records(); train_raw=a.add_gt_assisted(train_raw,train_slides); train,_=a.select_train(train_raw,train_slides)
    outs={}; keys={}
    for k in ('M0','M1','M3','M4'):
        m,conf=load_model(k,device); outs[k]=a.run_core_context(m,val,device) if k=='M4' else a.run_model(m,val,device,conf); keys[k]='tls_prob'
    m1,conf=load_model('M1',device); train_m1=a.run_model(m1,train,device); val_m2,cfg=a.fuse(train_m1,outs['M1']); outs['M2']=val_m2; keys['M2']='fusion_prob'
    trade=[]; comps=[]; all_gt=[]; all_counts=[]
    grid=[round(x,3) for x in [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95]]
    for name,o in outs.items():
        key=keys[name]; best=None
        for t in grid:
            sm,gt,cr=a.system_metrics(val_slides,o,key,t); row={'model':name,'score_key':key,**sm}; trade.append(row)
            if best is None or row['f1']>best['f1']: best=row; best_gt=gt; best_cr=cr
        comps.append({'model':name,'workpoint':'best_system_f1','score_key':key,**best})
        all_gt += [dict(x,model=name) for x in best_gt]; all_counts += [dict(x,model=name,threshold=best['threshold']) for x in best_cr]
    def wc(path,rows):
        fields=[]; seen=set()
        for r in rows:
            for k in r:
                if k not in seen: fields.append(k); seen.add(k)
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    wc(OUT/'system_recall_fp_tradeoff.csv',trade); wc(OUT/'system_comparison.csv',comps); wc(OUT/'per_gt_retention.csv',all_gt); wc(OUT/'wsi_count_metrics.csv',all_counts)
    (OUT/'system_audit_provenance.json').write_text(json.dumps({'method':'offline replay from saved M0/M1/M3/M4 checkpoints','fusion':cfg,'threshold_grid':grid,'test_used':False},indent=2),encoding='utf-8')
    print(json.dumps({'models':comps,'fusion':cfg},ensure_ascii=False))
if __name__=='__main__': main()
