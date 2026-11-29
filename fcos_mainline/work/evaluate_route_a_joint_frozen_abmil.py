from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
JOINT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/abmil_eval'
REPORT = MAINLINE / 'reports/experiments/Route_A_Recall_First_20261129'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(MAINLINE / 'scripts'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
from run_center_candidate_pilot_20261129 import (ABMIL, abmil_system_rows, parse_polygons, run_abmil)  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')
    payload = torch.load(JOINT, map_location='cpu', weights_only=False)
    model = SingleClassTLSFCOS(1536).to(device); model.load_state_dict(payload['model'], strict=True); model.eval()
    ds = build_dataset(V2 / 'manifests/val.csv', ROOT)
    slides=[]
    with torch.inference_mode():
        for idx in range(len(ds)):
            sample=merged_sample(ds[idx]); pd=sample['patch_data']; spec=make_grid_spec(pd.coords,pd.patch_size_level0,pd.level_dim)
            pred=model.predict(pd.features.to(device),pd.coords.to(device),spec,score_threshold=0.0)
            boxes=pred['boxes'].cpu().tolist(); scores=pred['scores'].cpu().tolist()
            candidates=[]
            for j,(b,s) in enumerate(zip(boxes,scores)):
                candidates.append({'candidate_id':j,'raw_id':j,'score':float(s),'center':[(b[0]+b[2])/2.,(b[1]+b[3])/2.],'roi_box':[float(x) for x in b],'source':'A2_Joint_FCOS','threshold':0.0})
            gt=parse_polygons(sample['record'].annotation_dir)
            cdict={str(0.2):candidates}
            slides.append({'slide_id':sample['record'].slide_id,'patch_size':float(pd.patch_size_level0),'tolerance':2.*float(pd.patch_size_level0),'gt':gt,'candidates':{'A_E11_FCOS':cdict,'B_Epoch6_FCOS':{'0.2':[]},'C_E11_Center':{'0.2':[]}}})
            if (idx+1)%5==0: print(f'FCOS+ABMIL {idx+1}/{len(ds)}',flush=True)
    enriched=run_abmil(slides,ds,device,OUT)
    rows=[r for r in abmil_system_rows(enriched) if r.get('method')=='A_E11_FCOS']
    for r in rows: r['method']='A2_Joint_FCOS+Stage2_ABMIL'; r['joint_checkpoint']=str(JOINT); r['abmil_checkpoint']=str(ABMIL)
    with (REPORT/'joint_frozen_abmil_system_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        fields=sorted({k for r in rows for k in r}); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (REPORT/'joint_frozen_abmil_provenance.json').write_text(json.dumps({'joint_checkpoint':str(JOINT),'abmil_checkpoint':str(ABMIL),'val_wsi':len(ds),'test_used':False,'candidate_generation':'best Joint FCOS predict score_threshold=0, historical detections_per_image=100','note':'A2 only; A0/A1 historical frozen ABMIL rows are retained in frozen_abmil_system_comparison.csv'},indent=2),encoding='utf-8')
    print(json.dumps({'rows':len(rows),'report':str(REPORT/'joint_frozen_abmil_system_comparison.csv')},ensure_ascii=False))


if __name__=='__main__': main()
