"""Freeze V4, choose a risk threshold on original validation episodes only,
then evaluate fresh contact branches. Does not train or change physics.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from train_contact_world_model_v4 import ContactModel, H, THRESH, LOCAL_SCALE
ROOT=Path(__file__).resolve().parent

def read(folder, ck):
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    if meta['interface']!=ck['interface'] or meta['horizon']!=H or not np.isclose(meta['force_threshold_N'],THRESH):
        raise ValueError('Dataset/checkpoint interface mismatch')
    with np.load(folder/'contact_branches.npz',allow_pickle=False) as z:
        d={k:z[k] for k in ('states','actions','previous_actions','jaw_forces','next_jaw_forces','cube_local','next_cube_local','group_id','episode_id','phase','label')}
    n=len(d['states'])
    for k,w in [('states',64),('actions',6),('previous_actions',6),('jaw_forces',2),('next_jaw_forces',2),('cube_local',3),('next_cube_local',3)]:
        if d[k].shape!=(n,H,w) or not np.isfinite(d[k]).all(): raise ValueError(f'Invalid {k}')
    for k in ('group_id','episode_id','phase','label'):
        if d[k].shape!=(n,): raise ValueError(f'Invalid {k}')
    if min(d['jaw_forces'].min(),d['next_jaw_forces'].min())<0: raise ValueError('Negative force')
    return meta,d

def infer(model,d,ix):
    out={}
    with torch.inference_mode():
        for i in range(0,len(ix),512):
            j=ix[i:i+512]
            def t(k): return torch.as_tensor(d[k][j],dtype=torch.float32)
            p=model.predict(t('states')[:,0],t('jaw_forces')[:,0],t('cube_local')[:,0],t('previous_actions')[:,0],t('actions'))
            for k,v in p.items(): out.setdefault(k,[]).append(v.numpy())
    if not out: raise ValueError('No branches in evaluation')
    out={k:np.concatenate(v) for k,v in out.items()}
    if not all(np.isfinite(v).all() for v in out.values()): raise ValueError('Nonfinite predictions')
    return out

def stats(y,p):
    y=np.asarray(y,bool); p=np.asarray(p,bool)
    tp=int((y&p).sum()); tn=int((~y&~p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum())
    def div(a,b): return a/b if b else float('nan')
    r=div(tp,tp+fn); s=div(tn,tn+fp)
    return dict(n=int(y.size),tp=tp,tn=tn,fp=fp,fn=fn,recall=r,specificity=s,precision=div(tp,tp+fp),balanced_accuracy=(r+s)/2)

def qualifies(m):
    return m['recall']>=.95 and m['precision']>=.85 and m['balanced_accuracy']>=.90

def fmt(name,m):
    return (f"{name}: n={m['n']} TP/TN/FP/FN={m['tp']}/{m['tn']}/{m['fp']}/{m['fn']}; "
            f"recall={m['recall']:.4f}; precision={m['precision']:.4f}; specificity={m['specificity']:.4f}; balanced_accuracy={m['balanced_accuracy']:.4f}")

def truth(d,ix):
    f=d['next_jaw_forces'][ix]; b=f.min(-1)>THRESH
    start=d['jaw_forces'][ix,0].min(-1)>THRESH
    return f,b,start,~b.all(1)

def calibrate(y,p):
    # Fixed grid; choose highest specificity, then highest threshold among feasible settings.
    candidates=[]
    for k in range(1,100):
        t=k/100; m=stats(y,p>=t)
        if qualifies(m): candidates.append((m['specificity'],t,m))
    if not candidates: return .5,False,stats(y,p>=.5)
    _,t,m=max(candidates,key=lambda x:(x[0],x[1])); return t,True,m

def main(args):
    torch.set_num_threads(4)
    out=Path(args.output)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose another --output')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if ck['model_type']!='contact_prefix_gru_v4' or ck['horizon']!=H or not np.isclose(ck['force_threshold_N'],THRESH) or not np.isclose(ck['local_scale_m'],LOCAL_SCALE): raise ValueError('Unexpected model')
    w=ck['model_state']; model=ContactModel(*(w[k] for k in ('initial_mean','initial_std','action_mean','action_std')))
    model.load_state_dict(w); model.eval()
    old,od=read(Path(args.calibration_data),ck)
    if old['split']!=ck['split']: raise ValueError('Original split mismatch')
    vi=np.flatnonzero(np.isin(od['episode_id'],ck['split']['validation']))
    vp=infer(model,od,vi); _,_,sb,loss=truth(od,vi)
    threshold,cal_ok,cal=calibrate(loss[sb],vp['loss'][sb,-1])
    lines=['SO-101 V4 FROZEN CONTACT VALIDATION', 'No weight updates. Risk threshold selected using original validation episodes only.',f"Calibration episodes: {ck['split']['validation']}; branches: {len(vi)}",fmt('Validation risk at 0.50',stats(loss[sb],vp['loss'][sb,-1]>=.5)),f'Locked risk threshold: {threshold:.2f}; calibration feasible: {cal_ok}',fmt('Validation risk at locked threshold',cal)]
    # Persist decision before opening fresh arrays. No fresh threshold search.
    out.mkdir(parents=True,exist_ok=False)
    (out/'risk_calibration.json').write_text(json.dumps(dict(threshold=threshold,feasible=cal_ok,validation_episodes=ck['split']['validation'],method='fixed grid 0.01..0.99, maximize specificity among recall>=.95 precision>=.85 BA>=.90',fallback='0.50 if infeasible',model_type=ck['model_type']),indent=2),encoding='utf-8')
    fresh,d=read(Path(args.fresh_data),ck)
    if fresh['seed']==old['seed']: raise ValueError('Fresh data must use a different seed')
    oldxyz=np.asarray([e['red_initial_xyz_m'] for e in old['episodes']])
    # Episode index equals collector loop index. Exclude repeated nominal baseline and any duplicate original layout.
    excluded=[i for i,e in enumerate(fresh['episodes']) if i==0 or np.any(np.linalg.norm(oldxyz-np.asarray(e['red_initial_xyz_m']),axis=1)<1e-8)]
    ix=np.flatnonzero(~np.isin(d['episode_id'],excluded))
    p=infer(model,d,ix); f,b,sb,loss=truth(d,ix); l=d['next_cube_local'][ix]; l0=d['cube_local'][ix,0]; f0=d['jaw_forces'][ix,0]
    phases=d['phase'][ix]; risk=p['loss'][:,-1]>=threshold; base_risk=p['loss'][:,-1]>=.5
    lines+=['',f"Fresh seed: {fresh['seed']}; excluded episode IDs: {excluded}",f'Fresh episodes with complete branches: {np.unique(d["episode_id"][ix]).tolist()}; branches: {len(ix)}; initially bilateral: {int(sb.sum())}',f'Fresh rejected branches (nonexcluded episodes): {sum(r["episode"] not in excluded for r in fresh["rejected"])} (not included in prediction metrics)', 'All predictions finite.',fmt('Bilateral all-step',stats(b,p['bilateral']>=.5)),fmt('Risk at 0.50 (diagnostic)',stats(loss[sb],base_risk[sb])),fmt('Risk at locked threshold',stats(loss[sb],risk[sb]))]
    m=stats(loss[sb],risk[sb]); bi=stats(b,p['bilateral']>=.5)
    for phase in sorted(set(phases)):
        j=sb&(phases==phase)
        if j.any(): lines.append(fmt('Locked risk phase '+phase,stats(loss[j],risk[j])))
    for h in (0,H-1):
        mae=np.abs(p['forces'][:,h]-f[:,h]).mean(0); fm=np.abs(f0-f[:,h]).mean(0)
        le=np.linalg.norm(p['local'][:,h]-l[:,h],axis=-1).mean()*1000; lm=np.linalg.norm(l0-l[:,h],axis=-1).mean()*1000
        lines += [f'{h+1}-step force MAE fixed/moving (N): V4={mae[0]:.4f}/{mae[1]:.4f}; persistence={fm[0]:.4f}/{fm[1]:.4f}',f'{h+1}-step relative centre mean Euclidean error (mm): V4={le:.4f}; persistence={lm:.4f}']
    # Compare alternatives only against a completed hold from their own identical start.
    g=d['group_id'][ix]; labels=d['label'][ix]; aa=[]; rr=[]; missing=0
    for v in np.unique(g):
        j=np.flatnonzero(g==v); hold=j[labels[j]=='hold']
        if len(hold)!=1: missing+=1; continue
        r=int(hold[0]); j=j[j!=r]
        aa.extend(j.tolist()); rr.extend([r]*len(j))
    aa=np.asarray(aa,int); rr=np.asarray(rr,int); pair_ok=False
    if len(aa):
        checks=[]
        for name,y,z,scale in [('force (N)',f,p['forces'],1),('relative centre (mm)',l,p['local'],1000)]:
            t=y[aa,-1]-y[rr,-1]; q=z[aa,-1]-z[rr,-1]
            err=float(np.sqrt(np.mean((t-q)**2))*scale); zero=float(np.sqrt(np.mean(t**2))*scale)
            checks.append(err<zero); lines.append(f'Paired terminal {name} effect component RMSE: V4={err:.4f}; zero-effect={zero:.4f}; pairs={len(aa)}')
        pair_ok=all(checks)
    lines.append(f'Groups without unique completed hold: {missing}')
    lift=sb&(phases=='lift'); lift_m=stats(loss[lift],risk[lift]); support=m['tp']+m['fn']>=20 and lift_m['tp']+lift_m['fn']>=10
    checks={'validation_calibration':cal_ok,'fresh_loss_support':support,'fresh_bilateral_BA':bi['balanced_accuracy']>=.90,'fresh_risk_metrics':qualifies(m),'fresh_lift_recall':lift_m['recall']>=.95,'five_step_fixed_force':mae[0]<=.15,'five_step_moving_force':mae[1]<=.15,'five_step_relative_centre':le<=2,'paired_action_effects':pair_ok}
    lines+=['','PROVISIONAL GATES']+[f'{k}: {"PASS" if v else "REVIEW"}' for k,v in checks.items()]
    lines+=['Risk gate: '+('PASS' if all(checks[k] for k in ('validation_calibration','fresh_loss_support','fresh_bilateral_BA','fresh_risk_metrics','fresh_lift_recall')) else 'REVIEW'),'Full contact prediction gate: '+('PASS' if all(checks.values()) else 'REVIEW'),'Threshold changes classification only, not force or relative-position regression. Complete branch distribution only; no collision safety, first-grasp acquisition, closed-loop MPC or hardware claim. Fresh branches share episodes; counts are not independent trials.']
    report='\n'.join(lines)+'\n'; (out/'fresh_contact_evaluation_report.txt').write_text(report,encoding='utf-8'); print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration-data',default=str(ROOT/'data/contact_branches_2034'))
    p.add_argument('--fresh-data',default=str(ROOT/'data/contact_branches_fresh_2036'))
    p.add_argument('--checkpoint',default=str(ROOT/'checkpoints/contact_world_model_v4/contact_world_model.pt'))
    p.add_argument('--output',default=str(ROOT/'data/contact_validation_v4_2036'))
    main(p.parse_args())
