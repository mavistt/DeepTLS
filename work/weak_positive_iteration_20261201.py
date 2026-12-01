"""Train-only footprint audit, controlled weak-positive experiments, and frozen-encoder head test."""
import argparse, ast, csv, json, math, random, time, shutil
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import torch
import torch.nn.functional as F
import shapely
from shapely.geometry import Polygon, Point
import tls_iteration_20261130 as old
b=old.b
OUT=b.ROOT/'experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201'
REPORT=b.REPO/'reports/experiments/weak_positive_iteration_20261201'
MAN=b.OUT/'binary_train_manifest.csv'
BASE=b.ROOT/'experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced'

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def save(path,obj):old.save(path,obj)
def read(path):return list(csv.DictReader(path.open()))

def geometry(slide,ids,polys):
    ids=np.array(ids,dtype=int)
    if not len(ids) or ids.min()<0 or ids.max()>=len(slide['_centers']):return None
    pts=slide['_centers'][ids];half=slide['_patch_size']/2
    footprints=shapely.box(pts[:,0]-half,pts[:,1]-half,pts[:,0]+half,pts[:,1]+half)
    union=shapely.union_all(footprints)
    evidence=[]
    for gid,poly in polys.items():
        if not union.intersects(poly):continue
        areas=shapely.area(shapely.intersection(footprints,poly))
        hit=shapely.covers(poly,shapely.points(pts))
        fractions=areas/(2*half)**2
        coverage=union.intersection(poly).area/max(poly.area,1e-10)
        evidence.append({'gt_id':gid,'center_count':int(hit.sum()),'center_ratio':float(hit.mean()),'footprint_count':int((fractions>0).sum()),'patch_max_coverage':float(fractions.max()),'union_intersection_area':float(union.intersection(poly).area),'union_polygon_coverage':float(coverage),'sum_intersection_area':float(areas.sum())})
    return sorted(evidence,key=lambda r:-r['sum_intersection_area'])

def audit(slides):
    rows=read(MAN);polygons={};repairs=[]
    for sid,s in slides.items():
        polygons[sid]={}
        for g in s['gt']:
            p=Polygon(g['points']);valid=p.is_valid
            if not valid:p=shapely.make_valid(p)
            if p.is_empty or p.area<=0:repairs.append({'slide_id':sid,'gt_id':g['gt_id'],'status':'EXCLUDED'});continue
            polygons[sid][int(g['gt_id'])]=p
            if not valid:repairs.append({'slide_id':sid,'gt_id':g['gt_id'],'status':'REPAIRED'})
    strong_bags={(r['slide_id'],tuple(b.parse_ids(r['bag_indices']))) for r in rows if r['binary_training_use']=='1' and r['binary_label']=='1'}
    background_bags={(r['slide_id'],tuple(b.parse_ids(r['bag_indices']))) for r in rows if r['binary_training_use']=='1' and r['binary_label']=='0'}
    proposals=[]
    for r in rows:
        if r['label'] not in ['1','2']:continue
        proposals.append({'slide_id':r['slide_id'],'proposal_id':r['proposal_id'],'bag_indices':r['bag_indices'],'bag_size':r['bag_size'],'source':r['source'],'gt_id':r['gt_id'],'original_strong':int(r['binary_training_use']=='1'),'uncertain':int(r['uncertain']=='1' and r.get('cross_class_ambiguous')!='1'),'candidate_id':r['candidate_id']})
    # Also inspect unused real FCOS proposals, retaining frozen geometry and Bag indices.
    used={(r['slide_id'],str(r['candidate_id'])) for r in proposals if r['source']=='real_fcos_proposal'}
    for sid,s in slides.items():
        for c in s['candidates']:
            if c.get('score') is None or float(c['score'])<.20 or (sid,str(c['candidate_id'])) in used:continue
            proposals.append({'slide_id':sid,'proposal_id':f"{sid}__raw_{c['candidate_id']}",'bag_indices':json.dumps(c['bag_indices']),'bag_size':len(c['bag_indices']),'source':'real_fcos_proposal','gt_id':'','original_strong':0,'uncertain':int(c.get('kind')=='uncertain_background'),'candidate_id':c['candidate_id']})
    geoms=[];weak=[];seen=set()
    for idx,r in enumerate(proposals):
        sid=r['slide_id'];ids=b.parse_ids(r['bag_indices']);key=(sid,tuple(ids))
        evidence=geometry(slides[sid],ids,polygons[sid]);reason='';target=None
        if evidence:
            target=next((x for x in evidence if str(x['gt_id'])==str(r['gt_id'])),evidence[0])
            others=[e for e in evidence if e['gt_id']!=target['gt_id']]
            ambiguous=any(e['sum_intersection_area']>=target['sum_intersection_area']*.5 for e in others)
            stronglike=target['center_count']>=3 and target['center_ratio']>=1/11
            if r['original_strong']:reason='historical_strong'
            elif key in strong_bags:reason='same_bag_as_strong'
            elif key in background_bags:reason='conflicts_with_existing_background'
            elif r['uncertain']:reason='uncertain'
            elif ambiguous:reason='multi_gt_ambiguous'
            elif stronglike:reason='strong_support_outside_current_manifest'
            elif target['patch_max_coverage']>=.25 and target['union_polygon_coverage']>=.25:reason='conservative_weak'
            elif target['patch_max_coverage']>=.10 and target['union_polygon_coverage']>=.10:reason='moderate_weak'
            else:reason='insufficient_footprint_evidence'
        else:reason='no_valid_polygon_support'
        row={**r,**(target or {}),'status':reason,'other_gt_count':max(0,len(evidence or [])-1),'split':'train'}
        geoms.append(row)
        if reason in ['conservative_weak','moderate_weak'] and key not in seen:
            weak.append({**row,'binary_label':1,'sample_weight':.25,'binary_training_use':'1'});seen.add(key)
        if idx%500==0:print('AUDIT',idx,len(proposals),flush=True)
    sensitivity=[]
    for threshold in [.10,.25,.50]:
        for source in ['real_fcos_proposal','gt_derived_proposal']:
            rr=[r for r in weak if r['source']==source and r['patch_max_coverage']>=threshold and r['union_polygon_coverage']>=threshold]
            sensitivity.append({'patch_coverage_threshold':threshold,'union_polygon_threshold':threshold,'source':source,'rows':len(rr),'unique_gt':len({(r['slide_id'],r['gt_id']) for r in rr}),'wsi':len({r['slide_id'] for r in rr}),'median_bag_size':float(np.median([int(r['bag_size']) for r in rr])) if rr else None,'mean_union_coverage':float(np.mean([r['union_polygon_coverage'] for r in rr])) if rr else None})
    write(REPORT/'weak_positive_geometry.csv',geoms);write(REPORT/'weak_positive_manifest.csv',weak);write(REPORT/'weak_positive_distribution.csv',sensitivity);write(REPORT/'polygon_repairs.csv',repairs)
    # Main test requires conservative, real proposals and enough independent GTs.
    chosen=[r for r in weak if r['status']=='conservative_weak' and r['source']=='real_fcos_proposal']
    config={'train_only':True,'test_used':False,'main_quality':'conservative','min_max_patch_fraction':.25,'min_union_polygon_coverage':.25,'dominance_max_other_over_target':.5,'main_source':'real_fcos_proposal','strong_unchanged':True,'selected_rows':len(chosen),'selected_gt':len({(r['slide_id'],r['gt_id']) for r in chosen}),'feasible':len({(r['slide_id'],r['gt_id']) for r in chosen})>=20,'reason_counts':dict(Counter(r['status'] for r in geoms)),'manifest_sha256':b.sha256(MAN),'shapely':shapely.__version__}
    save(REPORT/'weak_positive_config.json',config)
    (REPORT/'weak_positive_audit.md').write_text('# Weak positive audit\n\nFootprints use H5 level0 coordinates and patch_size*downsample. Intersection coverage uses union geometry, not summed overlapping areas. Strong rows retain historical labels; conflicting background Bags and multi-GT ambiguity are excluded from Weak sampling. Conservative thresholds are 0.25 for maximum single-Patch fraction and Polygon union coverage; moderate thresholds are 0.10. These are Train-only geometry screens, not histological verification.\n\n'+json.dumps(config,indent=2)+'\n\n'+json.dumps(sensitivity,indent=2))
    return chosen,config

def sampling(ds,weak,seed,mode):
    base=old.sample(ds,seed,'B6_wsi_balanced')
    if mode=='B6_control':return [{**r,'weight':1.} for r in base]
    # Preserve the exact B6 strong selections and background prefix across all arms.
    wrng=random.Random(seed+99173);groups=dict(ds.groups);wg=defaultdict(list)
    for r in weak:wg[(r['slide_id'],str(r['gt_id']))].append(r)
    positive=[]
    for original in [r for r in base if int(r['binary_label'])==1]:
        k=(original['slide_id'],str(original['gt_id']))
        if k not in wg or wrng.random()>=.2:r=original;weight=1.
        else:r=wrng.choice(wg[k]);weight=.25 if mode=='WP25' else .5
        positive.append({**r,'weight':weight})
    extras=[k for k in wg if k not in groups];wrng.shuffle(extras)
    for k in extras[:len(extras)//32*32]:positive.append({**wrng.choice(wg[k]),'weight':.25 if mode=='WP25' else .5})
    n=len(positive)
    by=defaultdict(list)
    for r in ds.background:by[r['slide_id']].append(r)
    brng=random.Random(seed+718);sids=list(by)
    negative=[{**r,'weight':1.} for r in base if int(r['binary_label'])==0]
    negative.extend({**brng.choice(by[brng.choice(sids)]),'weight':1.} for _ in range(n-len(negative)))
    return [r for j in range(0,n,32) for r in positive[j:j+32]+negative[j:j+32]]

def evaluate(model,records,bags,slides,meta,device):
    pred=old.infer(model,records,bags,device);wp=old.workpoints(pred,slides,meta)
    # Checkpoint selection: fixed Box NMS, shared grid, Recall>=0.70 guard.
    eligible=[r for r in wp if r['dedup']=='box_nms_050' and r['recall']>=.70]
    metric=max(eligible or [r for r in wp if r['dedup']=='box_nms_050'],key=lambda x:(x['f1'],x['recall']))
    auroc,auprc=b.auc_metrics(pred)
    return pred,wp,{**metric,'auroc':auroc,'auprc':auprc}

def train(ds,weak,records,bags,slides,meta,device,mode,seed,folder=None):
    dest=OUT/(folder or mode)/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text())
    b.seed_all(seed);model=b.load_binary_model(device,b.REGION_CKPT);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    start=1;history=[];best=-1.;stale=0;clock=time.monotonic()
    if (dest/'last.pt').exists():
        ck=torch.load(dest/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);history=ck['history'];start=ck['epoch']+1;best=ck['best'];stale=ck['stale'];torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda_rng'],device)
    for epoch in range(start,7):
        rows=sampling(ds,weak,seed*1000+epoch,mode);model.train();losses=[];weights=Counter()
        for pos in range(0,len(rows),64):
            rr=rows[pos:pos+64];logits=b.ragged_forward(model,[ds.bag(r,True) for r in rr],device)
            y=torch.tensor([int(r['binary_label']) for r in rr],device=device);w=torch.tensor([r['weight'] for r in rr],device=device)
            loss=(F.cross_entropy(logits,y,reduction='none')*w).sum()/w.sum()
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('nonfinite training')
            opt.step();losses.append(float(loss.detach()));weights.update(str(r['weight']) for r in rr if int(r['binary_label'])==1)
        pred,wp,met=evaluate(model,records,bags,slides,meta,device)
        row={'method':mode,'seed':seed,'epoch':epoch,'loss':float(np.mean(losses)),**met,'positive_weight_counts':json.dumps(weights)};history.append(row)
        selection_score=met['f1'] if met['recall']>=.70 else met['f1']-1.
        if selection_score>best+1e-6:
            best=selection_score;stale=0;torch.save({'model':model.state_dict(),'epoch':epoch,'seed':seed},dest/'best.pt');save(dest/'best_metrics.json',row)
            write(dest/'validation_predictions.csv',[{k:v for k,v in r.items() if k!='gt'} for r in pred]);write(dest/'workpoints.csv',wp)
        else:stale+=1
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'history':history,'best':best,'stale':stale,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)},dest/'last.pt')
        write(dest/'history.csv',history);print('EPOCH',json.dumps(row),flush=True)
        if stale>=2:break
    result=json.loads((dest/'best_metrics.json').read_text());result.update(checkpoint=str(dest/'best.pt'),training_seconds=time.monotonic()-clock);save(dest/'result.json',result);return result

def representations(model,records,bags,device):
    model.eval();vectors=[];details=[]
    with torch.inference_mode():
        for r,bag in zip(records,bags):
            h=model.encoder(bag.to(device));att=model.attention(h).softmax(0);z=(h*att[:,None]).sum(0);logits=model.classifier(z)
            vectors.append(z.cpu());details.append({'slide_id':r['slide_id'],'candidate_id':r['candidate_id'],'bag_size':len(bag),'background_logit':logits[0].item(),'tls_logit':logits[1].item(),'margin':(logits[1]-logits[0]).item(),'p_tls':logits.softmax(0)[1].item(),'attention':att.cpu()})
    return torch.stack(vectors),details

def diagnose(records,bags,slides,device):
    model=old.strict_model(BASE/'seed_42/best.pt',device);z,details=representations(model,records,bags,device)
    oldfn=read(b.REPO/'reports/diagnostics/binary_abmil_error_forensics_20261130/fn_forensics.csv')
    rejected={(r['slide_id'],int(r['best_candidate_id'])):r for r in oldfn if r['failure_category']=='candidate_exists_binary_rejected'}
    auditrows=read(b.REPO/'reports/diagnostics/joint_fcos_e4_abmil_audit_20261130/candidate_audit.csv')
    ar={(r['WSI_ID'],int(r['Candidate_ID'])):r for r in auditrows}
    target_patches=[];rows=[]
    for idx,(r,d) in enumerate(zip(records,details)):
        key=(r['slide_id'],int(r['candidate_id']));a=ar[key];d=dict(d);att=d.pop('attention');group='uncertain'
        if a['Candidate_Label'] in ['Primary','Secondary']:group='reliable_positive'
        elif a['Overlap_Category']=='background' and a['Uncertain_Flag']=='0':group='geometric_background'
        if key in rejected:
            group='original_73_rejected';gt=slides[key[0]]['_gt_by_id'][int(rejected[key]['gt_id'])];pts=slides[key[0]]['_centers'][b.parse_ids(r['bag_indices'])];poly=Polygon(gt['points']);mask=shapely.covers(poly,shapely.points(pts));d['polygon_attention_mass']=float(att[np.asarray(mask)].sum());d['support_count']=int(mask.sum());d['support_ratio']=float(np.mean(mask))
            target_patches.append({'slide_id':key[0],'candidate_id':key[1],'features':bags[idx],'attention':att,'patch_indices':r['bag_indices'],'embedding':z[idx]})
        rows.append({**d,'group':group,'embedding_row':idx})
    torch.save({'embeddings':z,'details':details,'rejected_bags':target_patches},OUT/'validation_representations.pt')
    write(REPORT/'embedding_diagnostics.csv',rows)
    positive=np.array([i for i,r in enumerate(rows) if r['group']=='reliable_positive']);negative=np.array([i for i,r in enumerate(rows) if r['group']=='geometric_background'])
    zz=F.normalize(z,dim=1)
    if len(positive) and len(negative):
        cp=F.normalize(z[positive].mean(0),dim=0);cn=F.normalize(z[negative].mean(0),dim=0)
        for idx,r in enumerate(rows):r['cosine_to_positive_centroid']=float(zz[idx]@cp);r['cosine_to_background_centroid']=float(zz[idx]@cn)
    write(REPORT/'embedding_diagnostics.csv',rows)
    summary={}
    for group in ['original_73_rejected','reliable_positive','geometric_background']:
        rr=[r for r in rows if r['group']==group]
        summary[group]={'n':len(rr),'margin_mean':float(np.mean([r['margin'] for r in rr])) if rr else None,'p_tls_mean':float(np.mean([r['p_tls'] for r in rr])) if rr else None,'within_margin_1':sum(abs(r['margin'])<=1 for r in rr),'b6_p_ge_037':sum(r['p_tls']>=.37 for r in rr)}
    save(REPORT/'classification_summary.json',summary)
    (REPORT/'classification_diagnosis.md').write_text('# Frozen B6 Seed42 classification diagnosis\n\nAll 73 cases are historical ensemble FN; some may be accepted by B6 Seed42, so membership does not imply this model still rejects them. The existing classifier is a single linear layer on the 256-D attention-pooled encoder output; there is no additional classifier hidden layer. Raw patch features, attention and embeddings remain on HPC. Validation class centroids are descriptive diagnostics only and never used as model inputs or fitted decision rules.\n\n'+json.dumps(summary,indent=2))
    return model,z

def classifier_only(model,ds,records,bags,slides,meta,device):
    dest=OUT/'classifier_only/seed_42';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text())
    # Freeze original B6 encoder/attention; initialize with its actual binary classifier.
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('classifier.'))
    model.eval();emb={}
    with torch.inference_mode():
        for r in ds.rows:
            h=model.encoder(ds.bag(r).to(device));z=(h*model.attention(h).softmax(0)[:,None]).sum(0)
            emb[(r['slide_id'],r['proposal_id'])]=z.cpu()
    opt=torch.optim.AdamW(model.classifier.parameters(),lr=1e-4,weight_decay=1e-4);history=[];best=-1.;stale=0
    b.seed_all(42)
    for epoch in range(1,7):
        rows=old.sample(ds,42000+epoch,'B6_wsi_balanced');losses=[]
        for pos in range(0,len(rows),64):
            rr=rows[pos:pos+64];z=torch.stack([emb[(r['slide_id'],r['proposal_id'])] for r in rr]).to(device)
            loss=F.cross_entropy(model.classifier(z),torch.tensor([r['binary_label'] for r in rr],device=device));opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
        pred,wp,met=evaluate(model,records,bags,slides,meta,device);row={'method':'classifier_only','seed':42,'epoch':epoch,'loss':float(np.mean(losses)),**met};history.append(row)
        if met['f1']>best+1e-6:
            best=met['f1'];stale=0;torch.save({'model':model.state_dict(),'epoch':epoch,'seed':42},dest/'best.pt');save(dest/'best_metrics.json',row);write(dest/'validation_predictions.csv',[{k:v for k,v in r.items() if k!='gt'} for r in pred]);write(dest/'workpoints.csv',wp)
        else:stale+=1
        print('HEAD',json.dumps(row),flush=True)
        if stale>=2:break
    write(dest/'history.csv',history);result=json.loads((dest/'best_metrics.json').read_text());result['checkpoint']=str(dest/'best.pt');save(dest/'result.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:6');parser.add_argument('--repair-wp25',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
    device=b.resolve_device(args.device);train_slides=b.load_slides('train');val_slides=b.load_slides('val');assert len(train_slides)==195 and set(train_slides).isdisjoint(val_slides)
    if args.repair_wp25:
        weak=[r for r in read(REPORT/'weak_positive_manifest.csv') if r['status']=='conservative_weak' and r['source']=='real_fcos_proposal'];config=json.loads((REPORT/'weak_positive_config.json').read_text())
    else:weak,config=audit(train_slides)
    records=b.load_validation_records(val_slides);cache={};bags=[b.load_record_bag(r,val_slides,cache) for r in records];del cache
    meta={(r['slide_id'],int(r['candidate_id'])):[float(r[k]) for k in ['box_x1','box_y1','box_x2','box_y2']] for r in read(b.VAL_MANIFEST)}
    ds=b.BinaryBagDataset(MAN,train_slides)
    if args.repair_wp25:
        result=train(ds,weak,records,bags,val_slides,meta,device,'WP25',42,folder='WP25_recall_guard')
        summary=json.loads((REPORT/'run_summary.json').read_text());summary['results']=[result if r['method']=='WP25' else r for r in summary['results']];summary['selection_repair']='WP25 repeated in independent directory: below-Recall-floor epochs cannot displace a qualified checkpoint; original run preserved.'
        save(REPORT/'run_summary.json',summary)
        head=classifier_only(old.strict_model(BASE/'seed_42/best.pt',device),ds,records,bags,val_slides,meta,device)
        summary['results'].append(head);save(REPORT/'run_summary.json',summary);print('REPAIR_COMPLETED',json.dumps(summary['results']),flush=True);return
    diagnostic_model,_=diagnose(records,bags,val_slides,device)
    save(REPORT/'provenance.json',{'device':args.device,'test_used':False,'manifest_sha256':b.sha256(MAN),'validation_sha256':b.sha256(b.VAL_MANIFEST),'init_sha256':b.sha256(b.REGION_CKPT),'b6_hashes':{str(seed):b.sha256(BASE/f'seed_{seed}/best.pt') for seed in [42,43,44]},'source_sha256':b.sha256(Path(__file__))})
    # Smoke uses actual weighted loss and optimizer, then discards that model.
    smoke=b.load_binary_model(device,b.REGION_CKPT);rows=sampling(ds,weak,42001,'WP25')[:64]
    if weak:rows[0]={**weak[0],'weight':.25}
    opt=torch.optim.AdamW(smoke.parameters(),lr=1e-4);before=smoke.classifier.weight.detach().clone()
    logits=b.ragged_forward(smoke,[ds.bag(r) for r in rows],device);weights=torch.tensor([r['weight'] for r in rows],device=device);loss=(F.cross_entropy(logits,torch.tensor([int(r['binary_label']) for r in rows],device=device),reduction='none')*weights).sum()/weights.sum();loss.backward();opt.step();assert torch.isfinite(loss) and not torch.equal(before,smoke.classifier.weight)
    save(REPORT/'smoke.json',{'status':'PASS','loss':float(loss.detach()),'shape':list(logits.shape),'weighted_loss':True,'weak_in_smoke':sum(r['weight']<1 for r in rows)});del smoke,opt
    results=[train(ds,weak,records,bags,val_slides,meta,device,'B6_control',42)]
    if config['feasible']:
        results.extend(train(ds,weak,records,bags,val_slides,meta,device,mode,42) for mode in ['WP25','WP50'])
    control=results[0];promoted=[]
    for result in results[1:]:
        passed=result['recall']>=.70 and result['f1']>=control['f1']+.005 and result['fp_per_wsi']<=control['fp_per_wsi']*1.05 and result['total_count_mae']<=control['total_count_mae']*1.05 and result['auprc']>=control['auprc']-.01
        if passed:promoted.append(result['method'])
    if promoted:
        winner=max(promoted,key=lambda mode:next(r['f1'] for r in results if r['method']==mode))
        results.extend(train(ds,weak,records,bags,val_slides,meta,device,winner,seed) for seed in [43,44])
    else:results.append(classifier_only(diagnostic_model,ds,records,bags,val_slides,meta,device))
    write(REPORT/'experiment_comparison.csv',results);save(REPORT/'run_summary.json',{'status':'completed','weak_audit':config,'promoted':promoted,'results':results});print('COMPLETED',json.dumps(results),flush=True)

if __name__=='__main__':main()
