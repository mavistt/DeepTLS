"""Bounded downstream experiments; historical files are read-only inputs."""
import sys, json, csv, time, random, math, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import torch
import torch.nn.functional as F
import binary_gated_abmil_20261130 as b

ROOT=b.ROOT; REPO=b.REPO
OUT=ROOT/'experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130'
REPORT=REPO/'reports/experiments/tls_detection_iteration_20261130'
MAN=b.OUT/'binary_train_manifest.csv'
DEVICE='cuda:4'

def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=str))

def strict_model(path,device):
    m=b.TLSCandidateMIL(1536,256,128,2,.10).to(device)
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    return m

def infer(model,records,bags,device):
    model.eval(); outputs=[]
    with torch.inference_mode():
        for start in range(0,len(records),64):
            probs=b.ragged_forward(model,bags[start:start+64],device).softmax(1)[:,1].cpu().tolist()
            outputs.extend({**r,'p_tls':float(p)} for r,p in zip(records[start:start+64],probs))
    return outputs

def dedup(pred,meta,method,threshold):
    by=defaultdict(list)
    for r in pred:
        if r['p_tls']>=threshold:by[r['slide_id']].append(r)
    out=[]
    for sid,rows in by.items():
        kept=[]
        for r in sorted(rows,key=lambda x:-x['p_tls']):
            box=meta[(sid,int(r['candidate_id']))]
            def overlaps(k):
                if method=='center_greedy':return math.dist(r['center'],k['center'])<=r['patch_size']
                bb=meta[(sid,int(k['candidate_id']))]
                inter=max(0,min(box[2],bb[2])-max(box[0],bb[0]))*max(0,min(box[3],bb[3])-max(box[1],bb[1]))
                area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
                return inter/max(area(box)+area(bb)-inter,1e-9)>.5
            if method=='none' or not any(overlaps(k) for k in kept):kept.append(r)
        out.extend(kept)
    return out

def workpoints(pred,slides,meta):
    rows=[]
    for method in ['none','center_greedy','box_nms_050']:
        for t in [.15,.25,.37,.5,.65]:
            kept=dedup(pred,meta,method,t)
            metric,per=b.binary_system_metrics(kept,slides,0)
            rows.append({**metric,'threshold':t,'dedup':method})
    return rows

def sample(dataset,seed,mode):
    rng=random.Random(seed); keys=list(dataset.groups);rng.shuffle(keys)
    n=len(keys)//32*32; positives=[]
    for key in keys[:n]:
        pool=dataset.groups[key]
        real=[r for r in pool if r['source']=='real_fcos_proposal']
        if mode=='B1_real_priority' and real and rng.random()<.8:pool=real
        positives.append(rng.choice(pool))
    bg=dataset.background
    by=defaultdict(list)
    for r in bg:by[r['slide_id']].append(r)
    sids=list(by)
    negatives=[rng.choice(by[rng.choice(sids)]) if mode=='B6_wsi_balanced' else rng.choice(bg) for _ in range(n)]
    return [r for k in range(0,n,32) for r in positives[k:k+32]+negatives[k:k+32]]

def train(dataset,records,bags,slides,meta,device,mode,seed):
    dest=OUT/mode/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text())
    b.seed_all(seed);m=b.load_binary_model(device,b.REGION_CKPT)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)
    history=[];best=-1.;stale=0;start_epoch=1;started=time.monotonic()
    last=dest/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);m.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best'];stale=ck['stale'];start_epoch=ck['epoch']+1
        torch.set_rng_state(ck['rng']);random.setstate(ck['random']);np.random.set_state(ck['numpy']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    for epoch in range(start_epoch,7):
        m.train();losses=[];chosen=sample(dataset,seed*1000+epoch,mode)
        for pos in range(0,len(chosen),64):
            rr=chosen[pos:pos+64]
            logits=b.ragged_forward(m,[dataset.bag(r,True) for r in rr],device)
            loss=F.cross_entropy(logits,torch.tensor([r['binary_label'] for r in rr],device=device))
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10.)
            if not torch.isfinite(norm):raise RuntimeError('nonfinite gradient')
            opt.step();losses.append(float(loss.detach()))
        pred=infer(m,records,bags,device)
        wp=workpoints(pred,slides,meta)
        # Recall-first guard: only rank working points preserving >= historical 70% recall.
        eligible=[r for r in wp if r['recall']>=.70]
        metric=max(eligible or wp,key=lambda x:(x['f1'],x['recall']))
        auroc,auprc=b.auc_metrics(pred)
        row={'method':mode,'seed':seed,'epoch':epoch,'loss':float(np.mean(losses)),**metric,'auroc':auroc,'auprc':auprc}
        history.append(row)
        if metric['f1']>best+1e-6:
            best=metric['f1'];stale=0
            torch.save({'model':m.state_dict(),'epoch':epoch,'seed':seed,'mode':mode},dest/'best.pt')
            b.write_csv(dest/'validation_predictions.csv',[{k:v for k,v in p.items() if k!='gt'} for p in pred]);save(dest/'best_metrics.json',row)
        else:stale+=1
        torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'history':history,'best':best,'stale':stale,'epoch':epoch,'rng':torch.get_rng_state(),'random':random.getstate(),'numpy':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state_all()},last)
        b.write_csv(dest/'history.csv',history);print(json.dumps(row),flush=True)
        if stale>=2:break
    result=json.loads((dest/'best_metrics.json').read_text());result.update(training_seconds=time.monotonic()-started,checkpoint=str(dest/'best.pt'))
    save(dest/'result.json',result);return result

def attention(records,bags,slides,device):
    from shapely.geometry import Polygon,box
    errors=REPO/'reports/diagnostics/binary_abmil_error_forensics_20261130'
    fn=list(csv.DictReader((errors/'fn_forensics.csv').open()))
    wanted={(r['slide_id'],int(r['best_candidate_id'])):r for r in fn if r['failure_category']=='candidate_exists_binary_rejected'}
    fps=list(csv.DictReader((errors/'fp_forensics.csv').open()))
    wanted.update({(r['slide_id'],int(r['candidate_id'])):r for r in fps if r['fp_category']=='true_background_fp'})
    model=strict_model(b.OUT/'seed_42/phase2/checkpoints/best.pt',device);model.eval();out=[]
    with torch.inference_mode():
        for rec,bag in zip(records,bags):
            key=(rec['slide_id'],int(rec['candidate_id']))
            if key not in wanted:continue
            h=model.encoder(bag.to(device));w=model.attention(h).softmax(0).cpu().numpy();pred=model.classifier((h*torch.tensor(w,device=device).unsqueeze(1)).sum(0)).softmax(0)[1].item()
            slide=slides[key[0]];ids=b.parse_ids(rec['bag_indices']);centers=slide['_centers'][ids];patch=slide['_patch_size']
            source=wanted[key];gid=source.get('gt_id');poly=None
            if gid is not None:poly=Polygon(slide['_gt_by_id'][int(gid)]['points']).buffer(0)
            mask=np.array([poly.covers(__import__('shapely').geometry.Point(p)) if poly else False for p in centers])
            footprint=np.array([poly.intersection(box(p[0]-patch/2,p[1]-patch/2,p[0]+patch/2,p[1]+patch/2)).area/(patch*patch) if poly else 0 for p in centers])
            order=np.argsort(-w)
            out.append({'slide_id':key[0],'candidate_id':key[1],'group':'rejected_FN' if gid is not None else 'background_FP','bag_size':len(ids),'p_tls_seed42':pred,'center_support_count':int(mask.sum()),'footprint_support_count':int((footprint>0).sum()),'attention_mass_polygon':float(w[mask].sum()),'attention_footprint_weighted':float((w*footprint).sum()),'top5_polygon_hits':int(mask[order[:5]].sum()),'top5_patch_indices':json.dumps([ids[j] for j in order[:5]])})
    b.write_csv(REPORT/'attention_forensics.csv',out)
    return {g:{'n':len(rr),'mean_polygon_attention':float(np.mean([r['attention_mass_polygon'] for r in rr])),'mean_top5_hits':float(np.mean([r['top5_polygon_hits'] for r in rr]))} for g in ['rejected_FN','background_FP'] if (rr:=[r for r in out if r['group']==g])}

def main():
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6);device=b.resolve_device(DEVICE)
    train_slides=b.load_slides('train');val_slides=b.load_slides('val')
    assert set(train_slides).isdisjoint(val_slides)
    records=b.load_validation_records(val_slides)
    cache={};bags=[b.load_record_bag(r,val_slides,cache) for r in records]
    meta={(r['slide_id'],int(r['candidate_id'])):[float(r[k]) for k in ['box_x1','box_y1','box_x2','box_y2']] for r in csv.DictReader(b.VAL_MANIFEST.open())}
    print('VALIDATION_CACHED',len(bags),flush=True)
    diag=attention(records,bags,val_slides,device);save(REPORT/'attention_summary.json',diag)
    ds=b.BinaryBagDataset(MAN,train_slides)
    # One actual optimizer step before the experiment, discarded afterward.
    smoke=b.load_binary_model(device,b.REGION_CKPT);opt=torch.optim.AdamW(smoke.parameters(),lr=1e-4)
    rows=sample(ds,42,'B0_control')[:64];before=smoke.classifier.weight.detach().clone()
    logits=b.ragged_forward(smoke,[ds.bag(r) for r in rows],device);loss=F.cross_entropy(logits,torch.tensor([r['binary_label'] for r in rows],device=device));loss.backward();opt.step()
    assert torch.isfinite(loss) and not torch.equal(before,smoke.classifier.weight)
    save(REPORT/'smoke.json',{'status':'PASS','loss':float(loss.detach()),'shape':list(logits.shape),'parameters_changed':True});del smoke,opt
    config={'methods':['B0_control','B1_real_priority','B6_wsi_balanced'],'max_epochs':6,'patience':2,'lr':1e-4,'seed_screen':42,'architecture':'unchanged TLSCandidateMIL 1536/256/128/2','device':DEVICE,'init':str(b.REGION_CKPT),'test_used':False,'phase2_classifier_reset_avoided':True,'manifest_sha256':b.sha256(MAN),'val_manifest_sha256':b.sha256(b.VAL_MANIFEST),'checkpoint_sha256':b.sha256(b.REGION_CKPT),'selection':'best F1 among fixed workpoints with recall>=0.70','resume':'last.pt restores optimizer and RNG','validation_feature_cache':'loaded once per process'}
    save(REPORT/'config.json',config)
    results=[train(ds,records,bags,val_slides,meta,device,mode,42) for mode in config['methods']]
    control=results[0];winner=max(results[1:],key=lambda x:x['f1'])
    if winner['f1']>control['f1']+.005 and winner['recall']>=.70:
        for seed in [43,44]:results.append(train(ds,records,bags,val_slides,meta,device,winner['method'],seed))
    b.write_csv(REPORT/'experiment_comparison.csv',results)
    save(REPORT/'run_summary.json',{'attention':diag,'results':results,'winner':max(results,key=lambda x:x['f1']),'status':'completed'})
    print('COMPLETED',json.dumps(results),flush=True)

if __name__=='__main__':main()
