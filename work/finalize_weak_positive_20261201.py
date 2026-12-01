import ast,json,csv,math,shutil
from collections import defaultdict,Counter
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,precision_recall_fscore_support
import weak_positive_iteration_20261201 as w
b=w.b

def load(path):
    rows=w.read(path)
    for r in rows:
        r['candidate_id']=int(r['candidate_id']);r['p_tls']=float(r['p_tls']);r['center']=ast.literal_eval(r['center']) if isinstance(r['center'],str) else r['center']
    return rows

def main():
    summary=json.loads((w.REPORT/'run_summary.json').read_text());slides=b.load_slides('val')
    audits={(r['WSI_ID'],int(r['Candidate_ID'])):r for r in w.read(b.REPO/'reports/diagnostics/joint_fcos_e4_abmil_audit_20261130/candidate_audit.csv')}
    meta={(r['slide_id'],int(r['candidate_id'])):[float(r[k]) for k in ['box_x1','box_y1','box_x2','box_y2']] for r in w.read(b.VAL_MANIFEST)}
    records=b.load_validation_records(slides)
    label_map={(r['slide_id'],r['candidate_id']):int(r['label']) for r in records}
    sets={}
    for result in summary['results']:
        name=f"{result['method']}_seed{result['seed']}";path=__import__('pathlib').Path(result['checkpoint']).parent;sets[name]=load(path/'validation_predictions.csv')
        result['checkpoint_sha256']=b.sha256(__import__('pathlib').Path(result['checkpoint']))
        dest=w.REPORT/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
        for file in ['result.json','history.csv','workpoints.csv']:
            if (path/file).exists():shutil.copy2(path/file,dest/file)
    # Historical B6 seed42 and ensemble protect the production baseline.
    for seed in [42,43,44]:sets[f'historical_B6_seed{seed}']=load(w.BASE/f'seed_{seed}/validation_predictions.csv')
    for method in ['historical_B6']+summary['promoted']:
        names=[f'{method}_seed{seed}' for seed in [42,43,44]]
        if all(name in sets for name in names):
            mp=[{(r['slide_id'],r['candidate_id']):r['p_tls'] for r in sets[name]} for name in names]
            sets[method+'_ensemble']=[{**r,'p_tls':float(np.mean([p[(r['slide_id'],r['candidate_id'])] for p in mp]))} for r in sets[names[0]]]
    comparison=[];classification=[];traces=[]
    for name,pred in sets.items():
        for r in pred:r['patch_size']=slides[r['slide_id']]['_patch_size']
        y=[label_map[(r['slide_id'],r['candidate_id'])] for r in pred];p=[r['p_tls'] for r in pred]
        proxy_auc=roc_auc_score(y,p);proxy_ap=average_precision_score(y,p)
        for t in [.15,.25,.37,.5,.65]:
            kept=w.old.dedup(pred,meta,'box_nms_050',t);met,per=b.binary_system_metrics(kept,slides,0)
            comparison.append({'method':name,**met,'threshold':t,'dedup':'box_nms_050','auroc_historical_labels':proxy_auc,'auprc_historical_labels':proxy_ap})
            # Reliable label subset excludes ROI/uncertain candidates from candidate metrics only.
            yy=[];pp=[]
            for r in pred:
                a=audits[(r['slide_id'],r['candidate_id'])]
                if a['Candidate_Label'] in ['Primary','Secondary']:yy.append(1);pp.append(r['p_tls'])
                elif a['Overlap_Category']=='background' and a['Uncertain_Flag']=='0':yy.append(0);pp.append(r['p_tls'])
            if len(set(yy))==2:
                pr,re,f1,_=precision_recall_fscore_support(yy,np.array(pp)>=t,average='binary',zero_division=0)
                classification.append({'method':name,'threshold':t,'population':'reliable_positive_and_geometric_background','n':len(yy),'auroc':roc_auc_score(yy,pp),'auprc':average_precision_score(yy,pp),'precision':pr,'recall':re,'f1':f1,'confusion_matrix':json.dumps(confusion_matrix(yy,np.array(pp)>=t).tolist())})
            if t not in [.25,.37]:continue
            by=defaultdict(list);raw=defaultdict(list)
            for r in kept:by[r['slide_id']].append(r)
            for r in pred:raw[r['slide_id']].append(r)
            for sid,s in slides.items():
                used=set();matched={}
                for r in sorted(by[sid],key=lambda x:-x['p_tls']):
                    opts=[(math.dist(r['center'],g['center']),j) for j,g in enumerate(s['gt']) if j not in used]
                    if opts:
                        d,j=min(opts)
                        if d<=2*s['_patch_size']:used.add(j);matched[j]=r['candidate_id']
                for j,g in enumerate(s['gt']):
                    near=[r for r in raw[sid] if math.dist(r['center'],g['center'])<=2*s['_patch_size']]
                    maxp=max([r['p_tls'] for r in near],default=None)
                    stage='TP' if j in used else 'proposal_miss' if not near else 'binary_rejection' if maxp<t else 'dedup_or_matching_loss'
                    traces.append({'method':name,'threshold':t,'slide_id':sid,'gt_id':j,'class_id':g['class_id'],'status':stage,'matched_candidate':matched.get(j),'best_near_p_tls':maxp})
    w.write(w.REPORT/'experiment_comparison.csv',comparison);w.write(w.REPORT/'candidate_classification_metrics.csv',classification);w.write(w.REPORT/'final_gt_trace.csv',traces)
    fixed=[r for r in comparison if r['threshold'] in [.25,.37]]
    w.write(w.REPORT/'fixed_workpoint_comparison.csv',fixed)
    failure=[]
    for name in sets:
        for t in [.25,.37]:
            rr=[r for r in traces if r['method']==name and r['threshold']==t]
            failure.append({'method':name,'threshold':t,**Counter(r['status'] for r in rr)})
    w.write(w.REPORT/'failure_breakdown.csv',failure)
    # Default recommendation requires improvement at the same fixed threshold, not a private optimum.
    base={r['threshold']:r for r in fixed if r['method']=='historical_B6_ensemble'}
    candidates=[r for r in fixed if r['method'] not in ['historical_B6_seed43','historical_B6_seed44'] and not r['method'].startswith('historical_B6')]
    qualifying=[r for r in candidates if r['recall']>=.70 and r['f1']>=base[r['threshold']]['f1']+.005 and r['fp_per_wsi']<=base[r['threshold']]['fp_per_wsi']*1.05 and r['total_count_mae']<=base[r['threshold']]['total_count_mae']*1.05]
    qualified_ensembles=[r for r in qualifying if r['method'].endswith('ensemble')]
    recommendation=max(qualified_ensembles,key=lambda r:r['f1']) if qualified_ensembles else base[.37]
    # A single-seed winner remains a research candidate, not a replacement for a stable ensemble.
    index={'recommendation':recommendation,'validated_multiseed':recommendation['method'].endswith('ensemble'),'checkpoints':summary['results'],'b6_checkpoints':[str(w.BASE/f'seed_{seed}/best.pt') for seed in [42,43,44]],'fcOS':'Joint E4','candidate_manifest_sha256':b.sha256(b.VAL_MANIFEST),'train_manifest_sha256':b.sha256(w.MAN),'test_used':False,'promoted_wp_methods':summary['promoted']}
    w.save(w.REPORT/'model_index.json',index)
    config=summary['weak_audit'];diagnosis=json.loads((w.REPORT/'classification_summary.json').read_text())
    lines=['# Weak Positive Learning and Binary Classification Optimization','', 'Only frozen Joint E4 candidates and existing 1536-D features were used. Test was never read. Validation FP/FN were never used for training.','', '## Train feasibility',json.dumps(config,indent=2),'', '## Fixed workpoints','| Method | Threshold | Recall | Precision | F1 | FP/WSI | Count MAE |','|---|---:|---:|---:|---:|---:|---:|']
    for r in fixed:
        if r['method'] in ['historical_B6_seed43','historical_B6_seed44']:continue
        lines.append(f"| {r['method']} | {r['threshold']} | {r['recall']:.4f} | {r['precision']:.4f} | {r['f1']:.4f} | {r['fp_per_wsi']:.2f} | {r['total_count_mae']:.2f} |")
    lines+=['','## Interpretation','Weak positives target partial-support proposals and are not a relabeling of the historical 73 strong-support FN. The latter set is held fixed for diagnosis; its B6 probabilities may differ from the old ensemble. Main Weak training uses only conservative real FCOS proposals. Existing Strong/Background rows are unchanged. Each GT contributes at most one positive per epoch. WP25/WP50 share strong sampling and background prefixes; newly admitted weak-only GT groups add balanced background rows. The weighted loss normalizes by the sum of sample weights.','', 'Promotion checks use same-seed B6, Recall>=0.70, F1 improvement>=0.005, no more than 5% deterioration in FP/WSI and count MAE and no more than 0.01 AUPRC decrease. Whole-model training uses six epochs, patience two. Frozen-encoder classifier-only fitting is a separate fallback initialized from B6, not the three-class initialization.','',json.dumps(diagnosis,indent=2),'', '## Recommendation',json.dumps(index['recommendation'],indent=2),'', 'Single-seed gains do not establish stability. Geometric labels do not establish histological purity. Centroid distances are descriptive Validation diagnostics and never used in inference. A monotonic temperature adjustment cannot change AUROC or candidate ordering, so the existing fixed threshold sweep is the relevant low-cost decision control. Full representations and raw Patch Feature exports are retained only on HPC.']
    (w.REPORT/'final_report.md').write_text('\n'.join(lines))
    (w.REPORT/'failure_analysis.md').write_text('# Failure analysis\n\nExact same-threshold per-GT states are in final_gt_trace.csv. FN categories below do not treat partial-support geometry as proof of semantic insufficiency. Upstream proposal misses are unchanged.\n\n'+json.dumps(failure,indent=2))
    history=[]
    for r in summary['results']:
        for h in w.read(__import__('pathlib').Path(r['checkpoint']).parent/'history.csv'):history.append(h)
    w.write(w.REPORT/'training_history.csv',history)
    shutil.copy2(w.OUT/'run.log',w.REPORT/'execution.log')
    print(json.dumps({'recommendation':recommendation,'promoted':summary['promoted'],'fixed':fixed},indent=2))

if __name__=='__main__':main()
