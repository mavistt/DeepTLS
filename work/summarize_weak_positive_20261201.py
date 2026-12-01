import json,math,statistics
from collections import Counter,defaultdict
import numpy as np
import finalize_weak_positive_20261201 as f
w=f.w;b=w.b

def main():
    index=json.loads((w.REPORT/'model_index.json').read_text());summary=json.loads((w.REPORT/'run_summary.json').read_text())
    trace=w.read(w.REPORT/'final_gt_trace.csv')
    baseline={(r['slide_id'],r['gt_id']):r for r in trace if r['method']=='historical_B6_ensemble' and float(r['threshold'])==.37}
    wp={(r['slide_id'],r['gt_id']):r for r in trace if r['method']=='WP50_ensemble' and float(r['threshold'])==.37}
    transitions=Counter((baseline[k]['status'],wp[k]['status']) for k in baseline)
    recovered=[k for k in baseline if baseline[k]['status']!='TP' and wp[k]['status']=='TP']
    lost=[k for k in baseline if baseline[k]['status']=='TP' and wp[k]['status']!='TP']
    w.write(w.REPORT/'gt_transitions.csv',[{'baseline_status':a,'wp50_status':c,'count':n} for (a,c),n in transitions.items()])
    slides=b.load_slides('val');records=b.load_validation_records(slides)
    meta={(r['slide_id'],int(r['candidate_id'])):[float(r[k]) for k in ['box_x1','box_y1','box_x2','box_y2']] for r in w.read(b.VAL_MANIFEST)}
    sets=[]
    for prefix,root in [('B6',w.BASE),('WP50',w.OUT/'WP50')]:
        allp=[f.load(root/f'seed_{s}/validation_predictions.csv') for s in [42,43,44]]
        mp=[{(r['slide_id'],r['candidate_id']):r['p_tls'] for r in rr} for rr in allp]
        pred=[{**r,'p_tls':float(np.mean([p[(r['slide_id'],r['candidate_id'])] for p in mp]))} for r in allp[0]]
        kept=w.old.dedup(pred,meta,'box_nms_050',.37);_,per=b.binary_system_metrics(kept,slides,0)
        sets.append(np.array([[r['tp'],r['fp'],r['fn'],r['total_count_abs_error']] for r in per]))
        w.write(w.REPORT/f'{prefix}_per_wsi_037.csv',per)
    rng=np.random.default_rng(42);deltas=[]
    for _ in range(1000):
        ids=rng.integers(57,size=57);metrics=[]
        for array in sets:
            arr=array[ids];tp,fp,fn=arr[:,:3].sum(0);metrics.append([tp/max(tp+fn,1),tp/max(tp+fp,1),2*tp/max(2*tp+fp+fn,1),arr[:,3].mean()])
        deltas.append(np.array(metrics[1])-metrics[0])
    ci=np.quantile(deltas,[.025,.975],axis=0)
    evidence={'recovered_gt':len(recovered),'lost_gt':len(lost),'paired_wsi_bootstrap_delta_ci95':{k:list(map(float,ci[:,j])) for j,k in enumerate(['recall','precision','f1','count_mae'])},'validation_selection_caveat':'same Validation used for checkpoint/threshold selection; bootstrap is descriptive, not independent confirmation'}
    w.save(w.REPORT/'paired_bootstrap.json',evidence)
    stats={}
    for t in [.25,.37]:
        rr=[r for r in w.read(w.REPORT/'experiment_comparison.csv') if r['method'] in ['WP50_seed42','WP50_seed43','WP50_seed44'] and float(r['threshold'])==t]
        stats[str(t)]={key:{'mean':statistics.mean(float(r[key]) for r in rr),'sample_sd':statistics.stdev(float(r[key]) for r in rr)} for key in ['recall','precision','f1','fp_per_wsi','total_count_mae','auroc_historical_labels','auprc_historical_labels']}
    w.save(w.REPORT/'seed_statistics.json',stats)
    cfg={'architecture':'TLSCandidateMIL 1536/256/128/2 dropout0.10','init_checkpoint':str(b.REGION_CKPT),'optimizer':'AdamW','lr':1e-4,'weight_decay':1e-4,'batch_size':64,'positive_background':'32:32','epochs':6,'patience':2,'gradient_clip':10,'strong_weight':1.,'WP25_weight':.25,'WP50_weight':.5,'weak_probability_if_strong_exists':.2,'new_weak_only_gt_groups':219,'weak_only_groups_per_epoch':192,'positive_rows_per_epoch':1792,'strong_rows_control_per_epoch':1600,'loss':'sum(weight*CE)/sum(weight)','background':'B6 WSI-balanced; identical original B6 prefix across arms','selection_repair':summary.get('selection_repair'),'inference':'probability mean of three WP50 checkpoints; threshold0.37; BoxNMS0.50; official greedy <=2 patch','test_used':False}
    w.save(w.REPORT/'training_config.json',cfg)
    index['paired_bootstrap']=evidence;index['fixed_threshold_seed_statistics']=stats
    index['final_code_sha256']={name:b.sha256(b.REPO/'work'/name) for name in ['weak_positive_iteration_20261201.py','finalize_weak_positive_20261201.py','summarize_weak_positive_20261201.py']}
    index['provenance_note']='provenance.json source hash records the first run; final_code_sha256 records scripts after the independent WP25 selection repair.'
    w.save(w.REPORT/'model_index.json',index)
    diag=json.loads((w.REPORT/'classification_summary.json').read_text())
    embed=w.read(w.REPORT/'embedding_diagnostics.csv');rr=[r for r in embed if r['group']=='original_73_rejected'];near_bg=sum(float(r['cosine_to_background_centroid'])>float(r['cosine_to_positive_centroid']) for r in rr)
    path=w.REPORT/'classification_diagnosis.md'
    path.write_text(path.read_text().split('\nOf the historical 73,')[0]+f'\nOf the historical 73, {near_bg}/73 are closer to the geometric-background centroid than the reliable-positive centroid under normalized cosine distance. This is a descriptive embedding-space result, not proof that raw Feature evidence is absent.\n')
    path=w.REPORT/'final_report.md'
    path.write_text(path.read_text().split('\n## Paired GT changes and uncertainty')[0]+'\n## Paired GT changes and uncertainty\n'+json.dumps(evidence,indent=2)+'\n\n## Seed variability at identical thresholds\n'+json.dumps(stats,indent=2)+'\n\n## Selection implementation correction\n'+str(summary.get('selection_repair'))+' Original WP25 checkpoints and logs remain in their original directory. The corrected WP25 model is reported from WP25_recall_guard. The correction does not alter B6/WP50 selected checkpoints because those selected epochs already satisfy the Recall floor.\n')
    print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
