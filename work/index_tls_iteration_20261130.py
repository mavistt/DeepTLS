import json,statistics,shutil
import tls_iteration_20261130 as t
b=t.b
p=t.REPORT/'model_index.json';index=json.loads(p.read_text())
index['historical_ensemble_checkpoints']=[str(b.OUT/f'seed_{seed}'/phase/'checkpoints/best.pt') for seed,phase in [(42,'phase2'),(43,'phase1'),(44,'phase2')]]
index['hashes']={str(path):b.sha256(path) for path in [t.REPO/'work/tls_iteration_20261130.py',t.REPO/'work/finalize_tls_iteration_20261130.py',b.VAL_MANIFEST,t.MAN,b.REGION_CKPT]}
for r in index['checkpoints']:
    r['sha256']=b.sha256(__import__('pathlib').Path(r['checkpoint']))
    dest=t.REPORT/'runs'/r['method']/f'seed_{r["seed"]}';dest.mkdir(parents=True,exist_ok=True)
    source=t.OUT/r['method']/f'seed_{r["seed"]}'
    for name in ['history.csv','result.json','best_metrics.json']:
        shutil.copy2(source/name,dest/name)
    t.save(dest/'config.json',{'shared_config':'../../../config.json','method':r['method'],'seed':r['seed'],'best_epoch':r['epoch'],'train_manifest_sha256':b.sha256(t.MAN),'init_checkpoint_sha256':b.sha256(b.REGION_CKPT)})
t.save(p,index)
rows=[r for r in index['checkpoints'] if r['method']=='B6_wsi_balanced']
t.save(t.REPORT/'seed_statistics.json',{k:{'mean':statistics.mean(r[k] for r in rows),'sample_sd':statistics.stdev(r[k] for r in rows)} for k in ['recall','precision','f1','auroc','auprc','fp_per_wsi','total_count_mae']})
shutil.copy2(t.OUT/'run.log',t.REPORT/'execution.log')
print('Indexed',len(index['checkpoints']),'runs')
