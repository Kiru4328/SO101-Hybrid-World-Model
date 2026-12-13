"""Offline counterfactual grip-action selection on recorded MuJoCo branches.
No physics needed; all planned actions are considered, including rejected branches.
V4/V4.1 select using initial observations only. Outcomes are scored afterwards.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from train_contact_world_model_v4 import H, THRESH
from train_contact_world_model_v4_1 import load, novel
from evaluate_contact_world_model_v4 import read
ROOT=Path(__file__).resolve().parent
PHASES=('lift','lift_hold','transfer')
DRIFT=.005
FORCE=15.


def candidates(prev,lo,hi,sign):
    # Exact labels and ramps from collect_contact_branches.branch_sequences.
    labels=[f'arm2_{sign:+d}',f'mixed_{sign:+d}_-1',f'mixed_{sign:+d}_+1']
    ramp=np.zeros((3,6)); ramp[:,1]=sign*.3; ramp[:,5]=[0,-.25,.25]
    actions=np.clip(prev[None,None,:]+np.arange(1,H+1)[None,:,None]*np.deg2rad(ramp)[:,None,:],lo,hi)
    return labels,actions.astype(np.float32)


def select(model,threshold,s,f,l,prev,actions):
    n=len(actions)
    def t(x): return torch.as_tensor(x,dtype=torch.float32)
    with torch.inference_mode():
        p={k:v.cpu().numpy() for k,v in model.predict(t(np.tile(s,(n,1))),t(np.tile(f,(n,1))),t(np.tile(l,(n,1))),t(np.tile(prev,(n,1))),t(actions)).items()}
    if not all(np.isfinite(v).all() for v in p.values()): raise RuntimeError('Nonfinite prediction')
    risk=p['loss'][:,-1]; drift=np.linalg.norm(p['local']-l[None,None,:],axis=-1).max(1); peak=p['forces'].max((1,2))
    feasible=(risk<threshold)&(p['bilateral']>=.5).all(1)&(drift<=DRIFT)&(peak<=FORCE)&(p['forces']>THRESH).all((1,2))
    # First choose the lowest predicted loss risk, then drift, then smaller jaw adjustment.
    order=np.lexsort((np.arange(n),drift,risk))
    forced=int(order[0]); valid=order[feasible[order]]
    selected=int(valid[0]) if len(valid) else -1
    return selected,forced,risk,drift,peak,feasible


def run(a):
    torch.set_num_threads(a.threads)
    ck,m=load(Path(a.checkpoint)); old,b=load(Path(a.base_checkpoint))
    if ck.get('revision')!='v4_1' or not ck.get('calibration_feasible'): raise ValueError('Expected calibrated V4.1')
    threshold=float(ck['risk_threshold']); meta,d=read(Path(a.dataset),ck)
    if meta['seed'] in ck['prior_seeds']: raise ValueError('Training seed not allowed')
    ids=novel(meta,np.asarray(ck['prior_layouts'])); included=set(ids)
    lo=np.asarray(meta['interface']['action_low_rad']); hi=np.asarray(meta['interface']['action_high_rad'])
    rows=[]; skipped=0; group_count=0
    rejected={(int(r['group']),r['label']):r['reason'] for r in meta['rejected']}
    for group in sorted(set(d['group_id'].tolist())):
        ix=np.flatnonzero(d['group_id']==group)
        ep=int(d['episode_id'][ix[0]]); phase=str(d['phase'][ix[0]])
        if ep not in included or phase not in PHASES: continue
        h=ix[d['label'][ix]=='hold']
        if len(h)!=1: raise ValueError(f'Group {group} lacks unique hold')
        j=int(h[0]); s=d['states'][j,0]; f=d['jaw_forces'][j,0]; l=d['cube_local'][j,0]; prev=d['previous_actions'][j,0]
        if f.min()<=THRESH: skipped+=1; continue
        for k in ('states','jaw_forces','cube_local','previous_actions'):
            if not np.all(d[k][ix,0]==d[k][j,0]): raise ValueError(f'Initial state mismatch {group}: {k}')
        group_count+=1
        for sign in (-1,1):
            labels,acts=candidates(prev,lo,hi,sign)
            # Model decisions are made before consulting any candidate outcome or rejection.
            ps={'V4':select(b,.5,s,f,l,prev,acts),'V4.1':select(m,threshold,s,f,l,prev,acts)}
            actual=[]
            for k,label in enumerate(labels):
                z=ix[d['label'][ix]==label]; rej=rejected.get((int(group),label))
                if len(z)==1 and rej is None:
                    z=int(z[0]);
                    if not np.allclose(d['actions'][z],acts[k],atol=3e-7,rtol=0): raise ValueError(f'Command mismatch {group} {label}')
                    af=d['next_jaw_forces'][z]; ad=float(np.linalg.norm(d['next_cube_local'][z]-l,axis=-1).max()); peak=float(af.max()); loss=bool((af<=THRESH).any())
                    actual.append(dict(ok=not loss and ad<=DRIFT and peak<=FORCE,loss=loss,drift_mm=ad*1000,peak_N=peak,reason='contact loss' if loss else 'relative movement' if ad>DRIFT else 'force guard' if peak>FORCE else 'none'))
                elif len(z)==0 and rej is not None:
                    actual.append(dict(ok=False,loss=None,drift_mm=None,peak_N=None,reason='rejected: '+rej))
                else: raise ValueError(f'Missing or duplicate candidate outcome {group} {label}')
            oracle=any(v['ok'] for v in actual)
            for method,choice in [('fixed-jaw',0),('V4',ps['V4'][0]),('V4.1',ps['V4.1'][0])]:
                forced=0 if method=='fixed-jaw' else ps[method][1]; result=actual[choice] if choice>=0 else None
                rows.append(dict(episode=ep,group=int(group),phase=phase,arm_direction=sign,method=method,selected=labels[choice] if choice>=0 else 'ABSTAIN',oracle_feasible=oracle,success=bool(result and result['ok']),executed=choice>=0,reason=result['reason'] if result else 'no predicted feasible action',actual_drift_mm=result['drift_mm'] if result else None,actual_peak_N=result['peak_N'] if result else None,forced_label=labels[forced],forced_success=actual[forced]['ok'],fixed_jaw_success=actual[0]['ok'],predicted_risk=float(ps[method][2][choice]) if method!='fixed-jaw' and choice>=0 else None))
    if not rows: raise ValueError('No eligible groups')
    lines=['SO-101 V4.1 CONTACT ACTION SELECTION - RECORDED BRANCH BENCHMARK',f'Seed {meta["seed"]}; included source episodes {ids}; eligible groups {group_count}; nonbilateral groups skipped {skipped}',f'V4.1 locked threshold {threshold:.2f}; V4 0.50; no training or threshold updates.', 'Two requested shoulder-lift directions per group; all three choices have identical arm commands and differ only by jaw command.', 'Model selects from all three planned actions without observing their recorded outcomes; rejected branches count as unsuccessful if selected.', 'Acceptance of a recorded branch: complete, bilateral at all five sampled steps, relative centre drift <=5 mm, sampled force <=15 N; original collector rejected monitored substep guard violations.', 'Abstention means no action chosen, not a successful stop or a successful trial. No online control or task progress established. Groups/requests correlated within episodes.', 'Seed 2037 was already used for prediction evaluation; selection results are retrospective development, not a new independent benchmark.','']
    def summary(method,subset):
        n=len(subset); ex=sum(r['executed'] for r in subset); good=sum(r['success'] for r in subset); feasible=sum(r['oracle_feasible'] for r in subset); fg=sum(r['oracle_feasible'] and r['executed'] for r in subset); forced=sum(r['forced_success'] for r in subset)
        rescued=sum(r['success'] and not r['fixed_jaw_success'] for r in subset); harmed=sum(r['executed'] and not r['success'] and r['fixed_jaw_success'] for r in subset); withheld=sum(not r['executed'] and r['fixed_jaw_success'] for r in subset)
        rate=lambda x,y:x/y if y else float('nan')
        lines.append(f'{method}: requests={n}; selected={ex}; abstained={n-ex}; successful={good}; unsuccessful selected={ex-good}; success among selected={rate(good,ex):.4f}; success across all requests={rate(good,n):.4f}; oracle feasible={feasible}; selected on oracle-feasible={fg}; successful/oracle-feasible={rate(good,feasible):.4f}; forced-choice successful={forced}; rescued vs fixed jaw={rescued}; harmed vs fixed jaw={harmed}; withheld fixed-jaw successes={withheld}')
        return dict(n=n,ex=ex,good=good,feasible=feasible,rate=rate(good,ex),coverage=rate(good,feasible),rescued=rescued,harmed=harmed)
    stats={}
    for method in ('fixed-jaw','V4','V4.1'):
        subset=[r for r in rows if r['method']==method]; stats[method]=summary(method,subset)
        for phase in PHASES:
            q=[r for r in subset if r['phase']==phase]
            if q: summary('  '+phase,q)
    z=stats['V4.1']; fixed=stats['fixed-jaw']; gates={'selected_success_ge_95pct':z['rate']>=.95,'oracle_feasible_success_ge_80pct':z['coverage']>=.8,'at_least_as_many_total_successes_as_fixed_jaw':z['good']>=fixed['good'],'at_least_30_oracle_feasible_requests':z['feasible']>=30}
    lines+=['','PROVISIONAL ACTION-SELECTION GATE']+[f'{k}: {"PASS" if v else "REVIEW"}' for k,v in gates.items()]+[f'Overall: {"PASS" if all(gates.values()) else "REVIEW"}', 'No claim of closed-loop grip stability, collision safety, acquisition or full pick-and-place.']
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    with (out/'contact_action_trace.csv').open('w',newline='',encoding='utf-8') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report='\n'.join(lines)+'\n'; (out/'contact_action_selection_report.txt').write_text(report,encoding='utf-8'); print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=str(ROOT/'data/contact_branches_fresh_2037')); p.add_argument('--checkpoint',default=str(ROOT/'checkpoints/contact_world_model_v4_1/contact_world_model.pt')); p.add_argument('--base-checkpoint',default=str(ROOT/'checkpoints/contact_world_model_v4/contact_world_model.pt')); p.add_argument('--output',default=str(ROOT/'data/contact_action_selection_v4_1_2037')); p.add_argument('--threads',type=int,default=4); a=p.parse_args()
    if a.threads<1: p.error('Positive threads required')
    if Path(a.output).exists(): p.error('Output exists; choose another --output')
    run(a)
