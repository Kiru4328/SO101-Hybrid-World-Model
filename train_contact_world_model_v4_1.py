"""V4.1 contact outcome fine-tuning and locked independent evaluation (CPU).
Requires the existing V4 trainer and evaluator in the same folder.
2034 train + nonduplicate 2036 episodes are training only; 2034 validation calibrates.
No MuJoCo needed. Never changes the V4 checkpoint or any dataset.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from train_contact_world_model_v4 import ContactModel, H, THRESH, LOCAL_SCALE
from evaluate_contact_world_model_v4 import read, infer, stats, fmt, truth, qualifies
ROOT=Path(__file__).resolve().parent

def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['model_type']!='contact_prefix_gru_v4' or ck['horizon']!=H: raise ValueError('Incompatible checkpoint')
    w=ck['model_state']; m=ContactModel(*(w[k] for k in ('initial_mean','initial_std','action_mean','action_std')))
    m.load_state_dict(w); m.eval(); return ck,m

def xyz(meta): return np.asarray([e['red_initial_xyz_m'] for e in meta['episodes']],float)
def novel(meta, prior):
    return [i for i,x in enumerate(xyz(meta)) if i!=0 and not np.any(np.linalg.norm(prior-x,axis=1)<1e-8)]

def calibrate(d,ix,p):
    _,_,sb,y=truth(d,ix); lift=sb&(d['phase'][ix]=='lift'); prob=p['loss'][:,-1]
    candidates=[]
    for t in np.arange(1,100)/100:
        a=stats(y[sb],prob[sb]>=t); b=stats(y[lift],prob[lift]>=t)
        if qualifies(a) and b['recall']>=.95:
            margin=a['recall']>=.97 and b['recall']>=.97
            candidates.append((margin,a['specificity'],float(t),a,b))
    if not candidates:
        return .5,False,False
    margin,_,t,_,_=max(candidates,key=lambda x:(x[0],x[1],x[2]))
    return t,True,bool(margin)

def metrics(name,d,ix,p,t):
    f,b,sb,y=truth(d,ix); l=d['next_cube_local'][ix]; l0=d['cube_local'][ix,0]; f0=d['jaw_forces'][ix,0]
    pred=p['loss'][:,-1]>=t; phases=d['phase'][ix]; lift=sb&(phases=='lift')
    risk=stats(y[sb],pred[sb]); lm=stats(y[lift],pred[lift]); bi=stats(b,p['bilateral']>=.5)
    lines=[name,f'Branches {len(ix)}; initially bilateral {sb.sum()}; loss threshold {t:.2f}',fmt('Bilateral',bi),fmt('Any contact loss',risk)]
    for phase in sorted(set(phases)):
        j=sb&(phases==phase)
        if j.any(): lines.append(fmt('Loss phase '+phase,stats(y[j],pred[j])))
    for h in (0,H-1):
        mae=np.abs(p['forces'][:,h]-f[:,h]).mean(0); base=np.abs(f0-f[:,h]).mean(0)
        le=np.linalg.norm(p['local'][:,h]-l[:,h],axis=-1).mean()*1000; lb=np.linalg.norm(l0-l[:,h],axis=-1).mean()*1000
        lines.extend([f'{h+1}-step force MAE fixed/moving (N): model={mae[0]:.4f}/{mae[1]:.4f}; persistence={base[0]:.4f}/{base[1]:.4f}',f'{h+1}-step relative centre mean error (mm): model={le:.4f}; persistence={lb:.4f}'])
    g=d['group_id'][ix]; labels=d['label'][ix]; aa=[]; rr=[]; missing=0
    for v in np.unique(g):
        j=np.flatnonzero(g==v); hold=j[labels[j]=='hold']
        if len(hold)!=1: missing+=1; continue
        r=int(hold[0]); j=j[j!=r]; aa.extend(j.tolist()); rr.extend([r]*len(j))
    aa=np.asarray(aa,int); rr=np.asarray(rr,int); checks=[]
    for label,u,v,scale in [('force N',f,p['forces'],1),('relative centre mm',l,p['local'],1000)]:
        target=u[aa,-1]-u[rr,-1]; estimate=v[aa,-1]-v[rr,-1]
        e=float(np.sqrt(np.mean((target-estimate)**2))*scale) if len(aa) else float('nan'); z=float(np.sqrt(np.mean(target**2))*scale) if len(aa) else float('nan')
        checks.append(e<z); lines.append(f'Paired {label} effect RMSE: model={e:.4f}; zero-effect={z:.4f}; pairs={len(aa)}')
    lines.append(f'Groups missing unique hold: {missing}')
    gates=dict(loss_support=risk['tp']+risk['fn']>=20 and lm['tp']+lm['fn']>=10,bilateral_BA=bi['balanced_accuracy']>=.90,risk=qualifies(risk),lift_recall=lm['recall']>=.95,fixed_force=mae[0]<=.15,moving_force=mae[1]<=.15,relative_centre=le<=2,paired_effects=all(checks) and missing==0)
    return lines,gates

def train(a):
    ck,model=load(a.base_checkpoint); old,od=read(Path(a.original),ck); dev,dd=read(Path(a.development),ck)
    if old['split']!=ck['split'] or old['seed']==dev['seed']: raise ValueError('Wrong dataset provenance')
    new_ids=novel(dev,xyz(old)); oi=np.flatnonzero(np.isin(od['episode_id'],old['split']['train'])); di=np.flatnonzero(np.isin(dd['episode_id'],new_ids)); va=np.flatnonzero(np.isin(od['episode_id'],old['split']['validation']))
    if not len(oi) or not len(di) or not len(va): raise ValueError('Empty training or validation split')
    d={k:np.concatenate([od[k][oi],dd[k][di],od[k][va]]) for k in od}
    # Ensure distinct group IDs across collections; original train/validation already disjoint.
    d['group_id'][len(oi):len(oi)+len(di)]+=int(od['group_id'].max())+1
    nt=len(oi)+len(di); vi=np.arange(nt,len(d['states'])); tr=np.arange(nt)
    for k,v in d.items():
        if v.dtype.kind in 'fiu' and not np.isfinite(v).all(): raise ValueError(k)
    groups=d['group_id']; bygroup={int(g):np.flatnonzero(groups==g) for g in np.unique(groups)}; holds={}
    for g,ix in bygroup.items():
        h=ix[d['label'][ix]=='hold'];
        if len(h)!=1: raise ValueError(f'Group {g} must have a unique hold')
        holds[g]=int(h[0]);
        for k in ('states','jaw_forces','cube_local','previous_actions'):
            if not np.all(d[k][ix,0]==d[k][h[0],0]): raise ValueError(f'Mismatched start: {g}, {k}')
    def t(k): return torch.from_numpy(d[k].astype(np.float32))
    S=t('states')[:,0]; C=t('actions'); P=t('previous_actions')[:,0]; J=t('jaw_forces')[:,0]; L=t('cube_local')[:,0]
    force=t('next_jaw_forces'); local=t('next_cube_local'); B=(force.min(-1).values>THRESH).float(); start=J.min(-1).values>THRESH; loss_cum=(1-B).cummax(1).values
    logf=torch.log1p(force/THRESH); dl=(local-L[:,None])/LOCAL_SCALE
    lifting=torch.from_numpy(d['phase']=='lift'); time_weight=torch.tensor([1.,1.,1.,1.5,2.])
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1e-4); rng=np.random.default_rng(a.seed)
    def objective(ix):
        r=model(S[ix],J[ix],L[ix],P[ix],C[ix]); e=r[...,3:6]-dl[ix]; ferr=r[...,:2]-logf[ix]
        pf=THRESH*torch.expm1(r[...,:2].clamp(0,8)); raw=(pf-force[ix]).abs()/0.15
        # Direct N-scale force MAE with heavier weight on moving jaw; Euclidean local error in 5-mm units.
        raw=(raw*torch.tensor([1.,1.5])).mean(-1); euclid=torch.linalg.vector_norm(e,dim=-1)
        force_loss=(raw*time_weight).mean(); local_loss=(euclid*time_weight).mean()
        b=F.binary_cross_entropy_with_logits(r[...,2],B[ix]); valid=start[ix]; risk=r.sum()*0
        if valid.any():
            yy=loss_cum[ix][valid]; logits=r[valid,:,6]; ww=1+yy*(.75+lifting[ix][valid,None].float()*.75)
            risk=(F.binary_cross_entropy_with_logits(logits,yy,reduction='none')*ww*time_weight).mean()
            risk=risk+.1*F.relu(torch.sigmoid(logits[:,:-1])-torch.sigmoid(logits[:,1:])).mean()
        pos={int(j):i for i,j in enumerate(ix)}; ref=np.asarray([pos[holds[int(groups[j])]] for j in ix]); mask=np.arange(len(ix))!=ref
        pair=(F.smooth_l1_loss((e-e[ref])[mask],torch.zeros_like(e[mask]))+F.smooth_l1_loss((ferr-ferr[ref])[mask],torch.zeros_like(ferr[mask]))) if mask.any() else r.sum()*0
        return .5*F.smooth_l1_loss(r[...,:2],logf[ix])+ .35*force_loss+local_loss+b+risk+.5*pair
    def evaluate():
        model.eval()
        with torch.no_grad(): return float(objective(vi))
    best=evaluate(); best_ep=0; weights={k:v.detach().clone() for k,v in model.state_dict().items()}; hist=[(0,float('nan'),best)]; tg=np.unique(groups[tr])
    if not np.isfinite(best): raise RuntimeError('Initial loss nonfinite')
    for ep in range(1,a.epochs+1):
        model.train(); order=rng.permutation(tg); total=count=0
        for j in range(0,len(order),8):
            ix=np.concatenate([bygroup[int(g)] for g in order[j:j+8]]); opt.zero_grad(set_to_none=True); err=objective(ix)
            if not torch.isfinite(err): raise RuntimeError('Nonfinite training loss')
            err.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step(); total+=float(err.detach())*len(ix); count+=len(ix)
        v=evaluate(); hist.append((ep,total/count,v))
        if np.isfinite(v) and v<best-1e-6: best=v; best_ep=ep; weights={k:x.detach().clone() for k,x in model.state_dict().items()}
        if ep==1 or ep%5==0: print(f'Epoch {ep:03d}: train={total/count:.5f} validation={v:.5f}',flush=True)
        if ep-best_ep>=15: break
    model.load_state_dict(weights); model.eval(); p=infer(model,od,va); threshold,ok,margin=calibrate(od,va,p)
    lines=['SO-101 V4.1 CONTACT FINE-TUNING - DEVELOPMENT ONLY',f'Training branches original/new development: {len(oi)}/{len(di)}',f'Original training episodes {old["split"]["train"]}; added seed {dev["seed"]} episodes {new_ids}',f'Original validation episodes {old["split"]["validation"]}; original test not used in training or threshold selection.',f'Best epoch {best_ep}; validation objective {best:.6f}; initial {hist[0][2]:.6f}',f'Locked risk threshold {threshold:.2f}; calibration feasible {ok}; 97% recall margin feasible {margin}', 'Seed 2036 is now TRAINING data, no longer independent for V4.1. Original normalization kept frozen.']
    m,g=metrics('ORIGINAL VALIDATION',od,va,p,threshold); lines+=m
    _,base=load(a.base_checkpoint); m,_=metrics('V4 ORIGINAL VALIDATION (threshold 0.50)',od,va,infer(base,od,va),.5); lines+=m
    lines+=['Validation checks: '+str({k:bool(v) for k,v in g.items()}),'Fresh independent evaluation is required. Rejected branches and first-grasp acquisition not validated.']
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    ck.update(model_state=weights,best_epoch=best_ep,revision='v4_1',risk_threshold=threshold,calibration_feasible=ok,calibration_margin=margin,prior_layouts=np.concatenate([xyz(old),xyz(dev)]).tolist(),prior_seeds=[int(old['seed']),int(dev['seed'])],training_added_episodes=new_ids)
    torch.save(ck,out/'contact_world_model.pt')
    with (out/'loss_history.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','training_loss','validation_loss']); w.writerows(hist)
    report='\n'.join(lines)+'\n'; (out/'training_report_v4_1.txt').write_text(report,encoding='utf-8'); print(report)

def evaluate_fresh(a):
    ck,model=load(Path(a.output)/'contact_world_model.pt'); oldck,base=load(a.base_checkpoint)
    if ck.get('revision')!='v4_1': raise ValueError('Expected V4.1')
    meta,d=read(Path(a.fresh_data),ck)
    if meta['seed'] in ck['prior_seeds']: raise ValueError('Previously used seed')
    ids=novel(meta,np.asarray(ck['prior_layouts'])); ix=np.flatnonzero(np.isin(d['episode_id'],ids)); threshold=ck['risk_threshold']
    lines=['SO-101 V4.1 FROZEN FRESH CONTACT VALIDATION',f'Seed {meta["seed"]}; included episodes {ids}; calibration feasible {ck["calibration_feasible"]}; locked threshold {threshold:.2f}',f'Rejected branches excluded: {sum(r["episode"] in ids for r in meta["rejected"])}','No weights or thresholds changed.']
    m,g=metrics('V4.1',d,ix,infer(model,d,ix),threshold); lines+=m
    m,_=metrics('V4 (threshold 0.50)',d,ix,infer(base,d,ix),.5); lines+=m
    g['validation_calibration']=ck['calibration_feasible']; risk=all(g[k] for k in ('validation_calibration','loss_support','bilateral_BA','risk','lift_recall'))
    lines+=['GATES']+[f'{k}: {"PASS" if v else "REVIEW"}' for k,v in g.items()]+[f'Risk gate: {"PASS" if risk else "REVIEW"}',f'Full contact prediction gate: {"PASS" if all(g.values()) else "REVIEW"}','No contact control, collision safety, first-grasp acquisition or hardware claim. Branches are correlated within episodes.']
    out=Path(a.eval_output); out.mkdir(parents=True,exist_ok=False); report='\n'.join(lines)+'\n'; (out/'fresh_contact_evaluation_report.txt').write_text(report,encoding='utf-8'); print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--original',default=str(ROOT/'data/contact_branches_2034')); p.add_argument('--development',default=str(ROOT/'data/contact_branches_fresh_2036')); p.add_argument('--base-checkpoint',default=str(ROOT/'checkpoints/contact_world_model_v4/contact_world_model.pt')); p.add_argument('--output',default=str(ROOT/'checkpoints/contact_world_model_v4_1')); p.add_argument('--fresh-data',default=str(ROOT/'data/contact_branches_fresh_2037')); p.add_argument('--eval-output',default=str(ROOT/'data/contact_validation_v4_1_2037')); p.add_argument('--epochs',type=int,default=60); p.add_argument('--seed',type=int,default=2037); p.add_argument('--threads',type=int,default=4); p.add_argument('--evaluate',action='store_true'); a=p.parse_args()
    if a.epochs<1 or a.threads<1: p.error('Positive epochs/threads required')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    if not a.evaluate and Path(a.output).exists(): raise SystemExit('Output exists; choose another --output')
    if a.evaluate and Path(a.eval_output).exists(): raise SystemExit('Evaluation output exists; choose another --eval-output')
    (evaluate_fresh if a.evaluate else train)(a)
