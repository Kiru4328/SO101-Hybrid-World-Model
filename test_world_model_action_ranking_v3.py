"""Frozen V3 action-ranking test. Fresh local starts, fixed gripper, CPU/headless.
Run alongside the previous V2 ranking script and V3 trainer. No retraining.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import torch
from test_world_model_action_ranking import candidate_sequences, cost_deg, pairwise_agreement, H
from train_action_world_model_v3 import ArmDynamics, NAMES
from train_manipulation_world_model_v2 import Rollout
ROOT=Path(__file__).resolve().parent
METHODS=('V2','V3','target-copy')

def predict(v2,v3,s,acts,qi,vi):
    with torch.inference_mode():
        full=torch.from_numpy(np.repeat(s[None,:],len(acts),axis=0).astype(np.float32))
        arm=full[:,qi+vi].clone()
        a=torch.from_numpy(acts.astype(np.float32))
        for k in range(H): full=v2(full,a[:,k])
        pred=v3.rollout(arm,a[:,:,:5])[:,-1,:]
    return {'V2':full.numpy()[:,qi], 'V3':pred.numpy()[:,:5], 'target-copy':acts[:,-1,:5].copy()}

def main():
    import mujoco
    from common import build_world
    from collect_manipulation_data import LAYOUT,reset_test_scene
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2031)
    p.add_argument('--output',default='data/action_ranking_v3_2031')
    args=p.parse_args(); out=ROOT/args.output
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose a new --output.')
    torch.set_num_threads(4); rng=np.random.default_rng(args.seed)
    c2=torch.load(ROOT/'checkpoints/manipulation_pilot_v2/world_model.pt',map_location='cpu',weights_only=True)
    c3=torch.load(ROOT/'checkpoints/action_world_model_v3/arm_world_model.pt',map_location='cpu',weights_only=True)
    if c3['version']!='v3_arm_specialist' or c3['interface']!=c2['interface'] or c3['joint_names']!=NAMES: raise ValueError('Checkpoint interface mismatch')
    v2=Rollout(c2).eval(); v3=ArmDynamics(c3['input_mean'],c3['input_std']); v3.load_state_dict(c3['model_state']); v3.eval()
    spec=c3['interface']; w=build_world(); m,d=w['model'],w['data']; aid=w['actuator_ids']; lo,hi=w['lo'].copy(),w['hi'].copy()
    qi=list(map(int,w['qpos_adr'][:5])); vi=list(map(int,m.nq+w['dof_adr'][:5]))
    joints=[dict(name=str(m.joint(i).name),type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    if (m.nq!=spec['nq'] or m.nv!=spec['nv'] or joints!=spec['joint_order'] or qi!=c3['qpos_indices'] or vi!=c3['qvel_indices'] or list(map(int,w['qpos_adr']))!=list(c2['robot_qpos_addresses']) or [str(m.actuator(int(i)).name) for i in aid]!=spec['action_names'] or not np.allclose(lo,spec['action_low_rad']) or not np.allclose(hi,spec['action_high_rad']) or w['substeps']!=spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'],1/30)):
        raise RuntimeError('Live MuJoCo and checkpoint interfaces differ')
    robot={m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    objects={m.body(n).id for n in (*LAYOUT,'box')}; table=m.geom('table').id
    def state(dat): return np.r_[dat.qpos,dat.qvel].astype(np.float32)
    def step(dat,ctrl):
        t=float(dat.time); dat.ctrl[aid]=ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,dat); mujoco.mj_forward(m,dat)
            if not np.isfinite(state(dat)).all(): return 'nonfinite state'
            for k in range(dat.ncon):
                c=dat.contact[k]; a,b=int(c.geom1),int(c.geom2)
                if min(a,b)<0 or c.dist>0: continue
                for x,y in ((a,b),(b,a)):
                    if int(m.geom_bodyid[x]) in robot and (y==table or int(m.geom_bodyid[y]) in robot|objects): return f'{m.geom(x).name or x}/{m.geom(y).name or y}'
        if not np.isclose(dat.time-t,1/30,atol=1e-8): return 'unexpected time advance'
        return ''
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    def save(dat):
        x=np.empty(mujoco.mj_stateSize(m,flag)); mujoco.mj_getState(m,dat,x,flag); return x
    def restore(dat,x):
        mujoco.mj_resetData(m,dat); mujoco.mj_setState(m,dat,x,flag); mujoco.mj_forward(m,dat); mujoco.mj_setState(m,dat,x,flag)
    branch=mujoco.MjData(m); waypoint=np.deg2rad([-0.07,-18.29,4.28,93.98,3.63]); original=tuple(LAYOUT['red_cube'])
    goals=np.array([[1.5,0,0,0,0],[0,1.5,0,0,0],[0,0,-1.5,0,0],[0,0,0,1.5,0],[0,0,0,0,-1.5],[0.5,1.5,-1,1,0.5]])
    records=[]; rows=[]; lines=[]; skips=[]
    try:
        for t in range(24):
            frac=(.05,.18,.32,.48)[t//6]; off=rng.uniform(-.008,.008,2); jitter=rng.uniform(-1.5,1.5,5)
            LAYOUT['red_cube']=(original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            reset_test_scene(w); home=d.ctrl[aid].copy(); dest=home.copy(); dest[:5]+=frac*(waypoint-home[:5])+np.deg2rad(jitter); dest=np.clip(dest,lo,hi)
            bad=''
            for ctrl in [home]*30+[home+(i/90)**2*(3-2*i/90)*(dest-home) for i in range(1,91)]+[dest]*24:
                bad=step(d,ctrl)
                if bad: break
            if bad:
                skips.append((t+1,bad)); print(f'Trial {t+1}: initialization rejected: {bad}',flush=True); continue
            s=state(d); initial=save(d); direction=np.deg2rad(goals[t%6]); goal=np.clip(d.qpos[qi]+direction,lo[:5],hi[:5]); labels,acts=candidate_sequences(d.ctrl[aid].copy(),direction,lo,hi)
            pred=predict(v2,v3,s,acts,qi,vi); valid={k:np.isfinite(v).all(axis=1) for k,v in pred.items()}
            costs={k:np.where(valid[k],cost_deg(v,goal),np.inf) for k,v in pred.items()}
            chosen={k:int(np.argmin(costs[k])) if valid[k].any() else -1 for k in METHODS}
            # All selections are frozen before the first physics candidate rollout.
            true=np.full(len(labels),np.inf); actual=np.full((len(labels),5),np.nan); reasons=[]
            for j,seq in enumerate(acts):
                restore(branch,initial)
                if not np.array_equal(state(branch),s): raise RuntimeError('Initial state mismatch')
                bad=''
                for a in seq:
                    bad=step(branch,a)
                    if bad: break
                reasons.append(bad)
                if not bad: actual[j]=branch.qpos[qi]; true[j]=cost_deg(actual[j],goal)
            safe=np.isfinite(true); oracle=int(np.argmin(true)) if safe.any() else -1
            line=f'Trial {t+1:02d} | safe={safe.sum()}/{len(labels)} | physics best={labels[oracle] if oracle>=0 else "none"} | hold={true[0]:.5f} deg'
            r={'hold':float(true[0]),'oracle':float(true[oracle]) if oracle>=0 else np.inf,'safe_candidates':int(safe.sum())}
            for k in METHODS:
                j=chosen[k]; mask=safe&valid[k]; selected=float(true[j]) if j>=0 else np.inf
                regret=selected-r['oracle'] if np.isfinite(r['oracle']) else np.inf
                r[k]=dict(finite=int(valid[k].sum()),safe=bool(j>=0 and safe[j]),cost=selected,regret=regret,agreement=pairwise_agreement(costs[k][mask],true[mask]) if mask.sum()>1 else np.nan,sq=float(np.sum(np.rad2deg(pred[k][mask]-actual[mask])**2)),n=int(mask.sum())*5)
                line+=f' | {k}={labels[j] if j>=0 else "none"} actual={selected:.5f} regret={regret:.5f} rank={r[k]["agreement"]:.3f}'
            records.append(r); lines.append(line); print(line,flush=True)
            for j,label in enumerate(labels): rows.append([t+1,frac,*off,*jitter,label,true[j],reasons[j],j==oracle,*[v for k in METHODS for v in (costs[k][j],j==chosen[k])]])
    finally: LAYOUT['red_cube']=original
    tail=['',f'Initialized trials: {len(records)}/24; skipped: {len(skips)}',f'Total safe physics candidates: {sum(r["safe_candidates"] for r in records)}/{len(records)*26}']
    for t,b in skips: tail.append(f'Skipped {t}: {b}')
    results={}
    for k in METHODS:
        rs=[r[k] for r in records]; finite=sum(v['finite'] for v in rs); safe_n=sum(v['safe'] for v in rs); near=sum(v['safe'] and v['regret']<=.25 for v in rs); better=sum(v['safe'] and np.isfinite(r['hold']) and v['cost']<r['hold']-1e-6 for r,v in zip(records,rs)); ranks=[v['agreement'] for v in rs]; agreement=float(np.mean(ranks)) if ranks else np.nan
        mean_cost=float(np.mean([v['cost'] for v in rs])) if rs else np.nan; regret=float(np.mean([v['regret'] for v in rs])) if rs else np.nan; n=sum(v['n'] for v in rs); rmse=np.sqrt(sum(v['sq'] for v in rs)/n) if n else np.nan
        gate=len(records)==24 and finite==624 and safe_n==24 and near>=20 and better>=20 and agreement>=.70
        results[k]=(gate,mean_cost,regret,rmse)
        tail += ['',k,f'Finite candidates: {finite}/624; selected without monitored contact: {safe_n}/24',f'Near-best (<=0.25 deg regret): {near}/24; beats hold: {better}/24',f'Mean selected actual RMSE: {mean_cost:.6f} deg; mean regret: {regret:.6f} deg',f'Mean pairwise agreement: {agreement:.4f}; pooled terminal prediction RMSE: {rmse:.6f} deg',f'Provisional gate: {"PASS" if gate else "REVIEW"}']
    if records: tail += ['',f'Mean actual hold/oracle RMSE: {np.mean([r["hold"] for r in records]):.6f}/{np.mean([r["oracle"] for r in records]):.6f} deg']
    tail += ['Compare V3 against target-copy: a passed gate does not imply a learned control advantage.', 'No model weights changed. No contact, grasp, closed-loop MPC or physical hardware tested. Only enabled penetrating contact pairs monitored.']
    out.mkdir(parents=True)
    with (out/'candidates.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['trial','path_fraction','red_dx_m','red_dy_m',*[f'jitter_{i+1}_deg' for i in range(5)],'candidate','actual_goal_rmse_deg','contact_or_error','physics_best',*[v for k in METHODS for v in (k+'_predicted_cost',k+'_selected')]]); wr.writerows(rows)
    report='\n'.join(['SO-101 FROZEN V3 FRESH NON-CONTACT ACTION RANKING',f'Seed: {args.seed}; planned trials: 24; candidates per trial: 26','Five control steps (166.67 ms); <=0.6 deg per command step; fixed gripper.', 'Fresh local initializations, four path fractions and six joint goals. All methods select before physics replay.', 'Gate: 624 finite predictions, 24 selected without monitored contact, >=20 near-best, >=20 beat hold, >=0.70 mean agreement.','']+lines+tail)+'\n'
    (out/'action_ranking_report_v3.txt').write_text(report,encoding='utf-8'); print('\n'.join(tail),flush=True); print('Saved:',out)
if __name__=='__main__': main()
