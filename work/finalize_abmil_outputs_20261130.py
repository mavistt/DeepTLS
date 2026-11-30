import csv, json, hashlib
from pathlib import Path

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
FINAL = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7'
STAGE2 = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
JOINT = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130'

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def rows(p):
    with p.open(encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    dist=rows(OUT/'candidate_distribution.csv'); sys=rows(OUT/'system_comparison.csv'); man=rows(FINAL/'final_candidate_manifest.csv')
    train=[r for r in dist if r['split']=='train']; val=[r for r in dist if r['split']=='val']
    summary={'upstream_candidates_val':len(man),'upstream_gt_val':549,'train_records':len(train),'train_real_candidates':sum(r['kind'] in ('positive','background') for r in train),'gt_assisted':sum(r['kind']=='gt_assisted_positive' for r in train),'val_kind_counts':{},'models':sys,'m5':'not_run: M1-M4 provided the required comparison; no separate cascade was launched','test_used':False}
    from collections import Counter
    summary['val_kind_counts']=dict(Counter(r['kind'] for r in val))
    (OUT/'experiment_summary.md').write_text('# Final Candidate Pool + ABMIL Optimization\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\nM0 is frozen Stage2; M1 standard candidate-pool adaptation; M2 train-only logistic fusion; M3 confidence-aware ABMIL; M4 shared-encoder Core+Context. Validation labels were used only for evaluation/work-point reporting.\n',encoding='utf-8')
    prov={'final_candidate_config':str(FINAL/'final_candidate_config.yaml'),'final_candidate_manifest':str(FINAL/'final_candidate_manifest.csv'),'abmil_interface':str(FINAL/'abmil_interface.md'),'stage2_checkpoint':str(STAGE2),'joint_checkpoint':str(JOINT),'joint_sha256':sha256(JOINT),'split':'V2 Train 195 / Val 57 / Test unused','test_used':False,'seed':42,'training_config':{'budget':4096,'epochs':6,'patience':2},'outputs_completed':sorted(p.name for p in OUT.iterdir() if p.is_file())}
    (OUT/'provenance.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'summary':str(OUT/'experiment_summary.md'),'provenance':str(OUT/'provenance.json')}))

if __name__=='__main__': main()
