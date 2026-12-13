"""SO-101 V2: frozen five-step candidate-action ranking in non-contact joint space.
Place beside common.py, collect_manipulation_data.py and V2 trainer. CPU/headless.
No retraining, no changes to existing files, no physical robot. Physics is the
reference AFTER the model has selected a candidate, not part of its selection.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from train_manipulation_world_model_v2 import Rollout

ROOT = Path(__file__).resolve().parent
H = 5


def candidate_sequences(ctrl, goal_direction, lo, hi):
    """Absolute actuator targets in radians, five bounded increments, gripper fixed."""
    directions = [np.zeros(5)]
    labels = ['hold']
    for i in range(5):
        for sign in (-1, 1):
            v = np.zeros(5); v[i] = sign
            for amp in (0.3, 0.6):
                directions.append(amp*v)
                labels.append(f'joint{i+1}_{sign:+d}_{amp:.1f}deg_per_step')
    v = goal_direction / max(np.max(np.abs(goal_direction)), 1e-12)
    for amp in (-0.6, 0.15, 0.3, 0.45, 0.6):
        directions.append(amp*v); labels.append(f'goal_direction_{amp:+.2f}deg_per_step')
    d = np.deg2rad(np.array(directions))
    a = np.repeat(ctrl[None,None,:],len(d),axis=0)
    a = np.repeat(a,H,axis=1)
    a[:,:,:5] += d[:,None,:] * np.arange(1,H+1)[None,:,None]
    return labels, np.clip(a,lo,hi)


def cost_deg(q, goal):
    # Terminal mean joint tracking RMSE over the five arm joints; no gripper target.
    return np.rad2deg(np.sqrt(np.mean((q-goal)**2,axis=-1)))


def pairwise_agreement(p, t, eps=1e-6):
    i,j = np.triu_indices(len(p),1)
    diff_t = t[i]-t[j]; diff_p = p[i]-p[j]
    mask = np.abs(diff_t)>eps
    if not np.any(mask): return float('nan')
    return float(np.mean(np.where(np.abs(diff_p[mask])<=eps,0.5,
                                  (diff_p[mask]*diff_t[mask]>0).astype(float))))


def main():
    import mujoco
    from common import build_world
    from collect_manipulation_data import LAYOUT, reset_test_scene
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2028)
    p.add_argument('--output',default='data/action_ranking_v2_2028')
    args=p.parse_args()
    torch.set_num_threads(4)
    rng=np.random.default_rng(args.seed)
    out=ROOT/args.output
    if out.exists(): raise SystemExit(f'Output exists: {out}. Use --output with a new directory.')
    ck=torch.load(ROOT/'checkpoints/manipulation_pilot_v2/world_model.pt',map_location='cpu',weights_only=True)
    net=Rollout(ck).eval()
    w=build_world(); m,d=w['model'],w['data']; aid=w['actuator_ids']; qadr=w['qpos_adr']
    arm=qadr[:5]; lo=w['lo'].copy(); hi=w['hi'].copy()
    spec=ck['interface']
    actual_joints=[dict(name=str(m.joint(i).name),type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    if (m.nq!=spec['nq'] or m.nv!=spec['nv'] or m.nq+m.nv!=ck['state_dim']
        or list(map(int,qadr))!=list(ck['robot_qpos_addresses'])
        or [str(m.actuator(int(i)).name) for i in aid]!=spec['action_names']
        or actual_joints!=spec['joint_order']
        or not np.allclose(lo,spec['action_low_rad']) or not np.allclose(hi,spec['action_high_rad'])
        or w['substeps']!=spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'],1/30)):
        raise RuntimeError('Checkpoint and live MuJoCo interfaces differ.')
    if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)): raise RuntimeError('Invalid control range')
    robot={m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    objects={m.body(n).id for n in (*LAYOUT,'box')}; table=m.geom('table').id
    red=m.body('red_cube').id; rq=int(ck['red_qpos_address'])
    if int(m.jnt_qposadr[m.body_jntadr[red]])!=rq: raise RuntimeError('Red cube state mismatch')
    def state(dat): return np.r_[dat.qpos,dat.qvel].astype(np.float32)
    def collision(dat):
        for k in range(dat.ncon):
            c=dat.contact[k]; g1,g2=int(c.geom1),int(c.geom2)
            if min(g1,g2)<0 or c.dist>0: continue
            for a,b in ((g1,g2),(g2,g1)):
                if int(m.geom_bodyid[a]) in robot and (b==table or int(m.geom_bodyid[b]) in objects|robot):
                    return f'{m.geom(a).name or a}/{m.geom(b).name or b}'
        return ''
    def step(dat,ctrl):
        dat.ctrl[aid]=ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,dat); mujoco.mj_forward(m,dat)
            if not np.isfinite(state(dat)).all(): return 'nonfinite state'
            bad=collision(dat)
            if bad: return bad
        return ''
    # Full integration state includes ctrl, time and solver warm-start information.
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    def save(dat):
        x=np.empty(mujoco.mj_stateSize(m,flag),dtype=np.float64)
        mujoco.mj_getState(m,dat,x,flag); return x
    def restore(dat,x):
        mujoco.mj_resetData(m,dat); mujoco.mj_setState(m,dat,x,flag)
        mujoco.mj_forward(m,dat); mujoco.mj_setState(m,dat,x,flag)
    branch=mujoco.MjData(m)
    # High waypoint is the validated nominal pose, not a model-chosen target.
    waypoint=np.deg2rad([-0.07,-18.29,4.28,93.98,3.63])
    original=tuple(LAYOUT['red_cube']); rows=[]; summaries=[]; lines=[]
    # 12 independent initializations; 3 positions along nominal non-contact path,
    # 4 bounded joint-space goals. These are new candidate-action tests, not
    # demonstrations of full pick-and-place or an independent environment benchmark.
    goals=np.array([[0,1.5,0,0,0],[0,0,-1.5,0,0],[0,0,0,1.5,0],[0.5,1.5,-1.0,1.0,0]])
    try:
        for t in range(12):
            frac=(0.,0.25,0.5)[t//4]; off=rng.uniform(-0.008,0.008,2)
            LAYOUT['red_cube']=(original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            reset_test_scene(w); home=d.ctrl[aid].copy()
            for _ in range(30):
                err=step(d,home)
                if err: raise RuntimeError(f'Trial {t+1} reset contact: {err}')
            dest=home.copy(); dest[:5]+=frac*(waypoint-home[:5]); dest=np.clip(dest,lo,hi)
            for i in range(1,91):
                u=i/90; u=u*u*(3-2*u)
                err=step(d,home+u*(dest-home))
                if err: raise RuntimeError(f'Trial {t+1} initialization contact: {err}')
            for _ in range(24):
                err=step(d,dest)
                if err: raise RuntimeError(f'Trial {t+1} settling contact: {err}')
            s=state(d); initial=save(d); ctrl=d.ctrl[aid].copy()
            direction=np.deg2rad(goals[t%4]); goal=np.clip(d.qpos[arm]+direction,lo[:5],hi[:5])
            labels,actions=candidate_sequences(ctrl,direction,lo,hi)
            with torch.inference_mode():
                pred=torch.from_numpy(np.repeat(s[None,:],len(labels),axis=0))
                for k in range(H): pred=net(pred,torch.from_numpy(actions[:,k,:].astype(np.float32)))
                pred=pred.numpy()
            valid=np.isfinite(pred).all(axis=1)
            pc=np.full(len(labels),np.inf); pc[valid]=cost_deg(pred[valid][:,arm],goal)
            if not valid.any(): raise RuntimeError(f'Trial {t+1}: no finite predictions')
            chosen=int(np.argmin(pc))  # frozen selection BEFORE any reference rollout
            true=np.full(len(labels),np.inf); pe=np.full(len(labels),np.nan); reasons=[]
            for j,seq in enumerate(actions):
                restore(branch,initial); bad=''
                for a in seq:
                    bad=step(branch,a)
                    if bad: break
                reasons.append(bad)
                if not bad:
                    true[j]=cost_deg(branch.qpos[arm],goal)
                    if valid[j]: pe[j]=np.rad2deg(np.sqrt(np.mean((pred[j,arm]-branch.qpos[arm])**2)))
            safe=np.isfinite(true); comparable=safe&valid
            if not safe.any(): raise RuntimeError(f'Trial {t+1}: no collision-free reference candidate')
            oracle=int(np.argmin(true)); regret=float(true[chosen]-true[oracle]); pa=pairwise_agreement(pc[comparable],true[comparable])
            summaries.append(dict(safe=bool(safe[chosen]),all_safe=int(safe.sum()),n=len(labels),finite=int(valid.sum()),regret=regret,pair=pa,chosen=float(true[chosen]),hold=float(true[0]),oracle=float(true[oracle]),prediction=float(pe[chosen])))
            line=(f'Trial {t+1:02d} | path fraction={frac:.2f} | model={labels[chosen]} | '
                  f'physics best={labels[oracle]} | actual RMSE model/hold/best={true[chosen]:.4f}/{true[0]:.4f}/{true[oracle]:.4f} deg | '
                  f'regret={regret:.4f} deg | ranking agreement={pa:.3f} | safe candidates={safe.sum()}/{len(labels)} | selected contact={reasons[chosen] or "none"}')
            print(line,flush=True); lines.append(line)
            for j,name in enumerate(labels): rows.append([t+1,frac,*off.tolist(),name,pc[j],true[j],pe[j],reasons[j],j==chosen,j==oracle])
    finally:
        LAYOUT['red_cube']=original
    n=len(summaries); safe_n=sum(s['safe'] for s in summaries)
    regrets=np.array([s['regret'] for s in summaries]); pa=np.array([s['pair'] for s in summaries])
    good=sum(s['safe'] and s['regret']<=0.25 for s in summaries)
    better=sum(s['safe'] and np.isfinite(s['hold']) and s['chosen']<s['hold']-1e-6 for s in summaries)
    finite_n=sum(s['finite'] for s in summaries); total=sum(s['n'] for s in summaries)
    agreement=float(np.mean(pa[np.isfinite(pa)])) if np.isfinite(pa).any() else float('nan')
    # Provisional gate, not a certified safety/performance specification.
    passed=(safe_n==n and finite_n==total and good>=10 and better>=10 and agreement>=0.70)
    header=['SO-101 FROZEN V2: NON-CONTACT ACTION RANKING',f'Seed: {args.seed}; trials: {n}; candidates per trial: {summaries[0]["n"]}',
            'Five control steps (0.1667 s); bounded increments <=0.6 deg per step; gripper command held fixed.',
            'Objective: terminal five-arm-joint RMSE to a small numerical joint goal.',
            'Model selected before reference physics. Each physics candidate begins from the same integration state.',
            'Only enabled penetrating contact pairs monitored, at each physics substep. No guarantee of general collision safety.',
            'No model weights updated. No action executed on physical hardware. No closed-loop MPC or grasp tested.', '']
    tail=['',f'Finite predicted candidates: {finite_n}/{total}',f'Selected collision-free candidates: {safe_n}/{n}',
          f'Chosen within 0.25 deg of best tested physics candidate: {good}/{n}',f'Chosen improves over hold: {better}/{n}',
          f'Mean regret (deg): {np.mean(regrets):.4f}',f'Mean pairwise ranking agreement (trial average): {agreement:.4f}',
          f'Mean actual terminal RMSE (deg), model/hold/oracle: {np.mean([s["chosen"] for s in summaries]):.4f}/{np.mean([s["hold"] for s in summaries]):.4f}/{np.mean([s["oracle"] for s in summaries]):.4f}',
          'Gate: all selected safe and all predictions finite, >=10/12 near-best, >=10/12 improve over hold, mean agreement >=0.70.',
          ('PASS' if passed else 'REVIEW')+': provisional non-contact candidate ranking gate.',
          'The oracle is best among the tested candidates only. This is not proof of generalization to arbitrary actions, contact, or autonomous pick-and-place.']
    out.mkdir(parents=True)
    with (out/'candidates.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['trial','path_fraction','red_dx_m','red_dy_m','candidate','predicted_goal_rmse_deg','actual_goal_rmse_deg','prediction_joint_rmse_deg','contact_or_error','model_selected','physics_best']); wr.writerows(rows)
    report='\n'.join(header+lines+tail)+'\n'; (out/'action_ranking_report.txt').write_text(report,encoding='utf-8'); print('\n'.join(tail),flush=True); print('Saved:',out)

if __name__=='__main__': main()
