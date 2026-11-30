import ast,csv,json,math,sys
from collections import defaultdict
import numpy as np
import tls_iteration_20261130 as it
b=it.b

def parse_predictions(path):
    rows=list(csv.DictReader(path.open()))
    for r in rows:
        r['candidate_id']=int(r['candidate_id']);r['center']=ast.literal_eval(r['center']);r['p_tls']=float(r['p_tls']);r['patch_size']=float(r.get('patch_size') or 512)
    return rows

def main():
    slides=b.load_slides('val');records=b.load_validation_records(slides)
    meta={(r['slide_id'],int(r['candidate_id'])):[float(r[k]) for k in ['box_x1','box_y1','box_x2','box_y2']] for r in csv.DictReader(b.VAL_MANIFEST.open())}
    runs=json.loads((it.REPORT/'run_summary.json').read_text())
    sets={'historical_ensemble':parse_predictions(b.OUT/'validation_predictions.csv')}
    for result in runs['results']:
        name=result['method'];seed=result['seed']
        sets[f'{name}_seed{seed}']=parse_predictions(it.OUT/name/f'seed_{seed}/validation_predictions.csv')
    methods=set(r['method'] for r in runs['results'])
    for method in methods:
        group=[p for name,p in sets.items() if name.startswith(method+'_seed')]
        if len(group)==3:
            m={}
            for rows in group:
                for r in rows:m.setdefault((r['slide_id'],r['candidate_id']),[]).append(r['p_tls'])
            sets[method+'_ensemble']=[{**r,'p_tls':float(np.mean(m[(r['slide_id'],r['candidate_id'])]))} for r in group[0]]
    comparison=[]
    for name,pred in sets.items():
        for r in pred:r['patch_size']=float(slides[r['slide_id']]['_patch_size'])
        wp=it.workpoints(pred,slides,meta)
        for r in wp:comparison.append({'method':name,**r})
    b.write_csv(it.REPORT/'operating_points.csv',comparison)
    historic=[r for r in comparison if r['method']=='historical_ensemble']
    # Two explicit decision points, shared finite grid; threshold selection is Validation-only.
    ensemble_rows=[r for r in comparison if 'ensemble' in r['method']]
    recall=max([r for r in ensemble_rows if r['recall']>=.70],key=lambda r:r['f1'])
    balanced=max(ensemble_rows,key=lambda r:r['f1'])
    selected={'recall_first':recall,'balanced':balanced}
    traces=[]
    for name,r in selected.items():
        pred=sets[r['method']];kept=it.dedup(pred,meta,r['dedup'],r['threshold']);_,per=b.binary_system_metrics(kept,slides,0)
        b.write_csv(it.REPORT/f'{name}_per_wsi.csv',per)
        b.write_csv(it.REPORT/f'{name}_predictions.csv',[{k:v for k,v in x.items() if k!='gt'} for x in kept])
        arr=np.array([[x['tp'],x['fp'],x['fn'],x['total_count_abs_error']] for x in per]);rng=np.random.default_rng(42);boot=[]
        for _ in range(1000):
            sample=arr[rng.integers(len(arr),size=len(arr))];tp,fp,fn=sample[:,:3].sum(0);boot.append([tp/max(tp+fn,1),tp/max(tp+fp,1),2*tp/max(2*tp+fp+fn,1),sample[:,3].mean()])
        ci=np.quantile(boot,[.025,.975],axis=0)
        r['bootstrap_ci95']={k:list(map(float,ci[:,j])) for j,k in enumerate(['recall','precision','f1','count_mae'])}
        by=defaultdict(list);raw=defaultdict(list)
        for x in kept:by[x['slide_id']].append(x)
        for x in pred:raw[x['slide_id']].append(x)
        for sid,slide in slides.items():
            used=set();assigned={}
            for c in sorted(by[sid],key=lambda x:-x['p_tls']):
                opts=[(math.dist(c['center'],g['center']),j) for j,g in enumerate(slide['gt']) if j not in used]
                if opts:
                    d,j=min(opts)
                    if d<=2*slide['_patch_size']:used.add(j);assigned[j]=c['candidate_id']
            for j,g in enumerate(slide['gt']):
                near=[c for c in raw[sid] if math.dist(c['center'],g['center'])<=2*slide['_patch_size']]
                bestp=max([x['p_tls'] for x in near],default=None)
                stage='TP' if j in used else 'proposal_miss' if not near else 'binary_rejection' if bestp<r['threshold'] else 'matching_or_dedup_loss'
                traces.append({'workpoint':name,'slide_id':sid,'gt_id':j,'status':stage,'matched_candidate_id':assigned.get(j),'best_near_p_tls':bestp,'class_id':g['class_id']})
    b.write_csv(it.REPORT/'final_gt_trace.csv',traces)
    it.save(it.REPORT/'model_index.json',{'selected':selected,'checkpoints':runs['results'],'feature':'existing frozen 1536-D H-Optimus','FCOS':'Joint E4 frozen','candidate_manifest':str(b.VAL_MANIFEST),'manifest_hash':b.sha256(it.MAN),'test_used':False})
    diagnosis=json.loads((it.REPORT/'attention_summary.json').read_text())
    (it.REPORT/'research_diagnosis.md').write_text('# Research diagnosis\n\nThe frozen detector and Gated ABMIL architecture were retained. Existing errors show simultaneous proposal misses, MIL rejections, low-support Bags and spatial duplicates. The controlled experiment compares real-proposal-priority sampling and uniform-WSI background sampling separately against the same-seed control. Validation FP are never added to training.\n\nAttention diagnostics use the selected seed42 Phase2 model, not the ensemble; attention is an association, not proof of feature discriminability.\n\n'+json.dumps(diagnosis,indent=2)+'\n')
    (it.REPORT/'data_evaluation_audit.md').write_text('# Data and evaluation audit\n\nTrain and Val WSI sets asserted disjoint; Test files are never opened. Manifest labels and indices unchanged. 1964 frozen real FCOS Validation candidates, 57 WSI and 549 GT are enforced by the original loader. Existing official center-distance <=2 patch greedy matching retained. Features use H5 upper-left level0 coordinates plus patch_size*downsample/2; read through the existing validated feature loader.\n\nHistorical Phase2 uses load_binary_model, which excludes classifier parameters even for a binary continuation checkpoint. This reinitializes the classifier: historical results are preserved, and this round compares fresh same-initialization Phase1 experiments. strict_model restores every binary weight for diagnostics.\n\nThe previous recommendation to train on 278 Validation FP is corrected: those rows are evaluation-only. B6 draws exclusively from existing clean Train backgrounds, uniformly over Train WSI.\n\nCenter greedy suppression anchors each group to a retained representative, preventing transitive connected-component chain merging. Distances use each WSI patch size in level0 units; physical MPP uniformity is not claimed.\n')
    report=['# TLS Detection iteration','', 'All model selection remains Validation-only; Test is frozen. Both recall-first and balanced points are reported on the same fixed candidate pool.','', '| Method | Recall | Precision | F1 | FP/WSI | Count MAE |','|---|---:|---:|---:|---:|---:|']
    for label,row in selected.items():report.append(f"| {label}: {row['method']} {row['dedup']} t={row['threshold']} | {row['recall']:.4f} | {row['precision']:.4f} | {row['f1']:.4f} | {row['fp_per_wsi']:.2f} | {row['total_count_mae']:.2f} |")
    report+=['','## Controlled training',json.dumps(runs['results'],indent=2),'','## Limits and next action','Single-seed screening is not a stability claim. A promoted method is trained at seeds 43 and 44 only if its recall-qualified F1 exceeds the same-seed control by 0.005. Whole-WSI bootstrap intervals are stored in model_index.json. All trial working points are published; repeated Validation selection may overestimate improvement. Upstream retraining and architecture replacement are deferred. Broader proposal generation and B2-B5 are not run without stronger evidence.','', 'The most useful next experiment should follow the winning controlled comparison; if neither sampling change improves the control, stop those directions and investigate attention/footprint-guided weak positives with a separate clean control.']
    (it.REPORT/'final_report.md').write_text('\n'.join(report))
    (it.REPORT/'failure_analysis.md').write_text('# Failure analysis\n\nPer-WSI TP/FP/FN and kept candidate IDs for both selected operating points are saved. Historical 54 proposal misses cannot be resolved by downstream sampling. Attention/footprint support diagnostics identify whether center-outside patches still intersect TLS. Lower attention mass does not establish that the representation lacks TLS information. Geometrically background-labelled FP are not verified tissue diagnoses.\n\n'+json.dumps(selected,indent=2))
    print(json.dumps(selected,indent=2))

if __name__=='__main__':main()
