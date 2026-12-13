"""Collect local non-contact counterfactual action sequences for SO-101.
Run beside common.py, collect_manipulation_data.py and test_world_model_action_ranking.py.
Existing checkpoints and datasets are read-only. No physical hardware.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from test_world_model_action_ranking import candidate_sequences, H
from train_manipulation_world_model_v2 import Rollout

ROOT = Path(__file__).resolve().parent


def sequences(ctrl, lo, hi, rng):
    direction = rng.uniform(-1, 1, 5)
    labels, a = candidate_sequences(ctrl, direction, lo, hi)
    # Additional simultaneous joint ramps, independent of a particular target.
    ramps = rng.uniform(-0.6, 0.6, (12, 5))
    b = np.repeat(ctrl[None, None, :], len(ramps), axis=0)
    b = np.repeat(b, H, axis=1)
    b[:, :, :5] += np.deg2rad(ramps)[:, None, :] * np.arange(1, H + 1)[None, :, None]
    return labels + [f'mixed_{i:02d}' for i in range(len(ramps))], np.concatenate((a, np.clip(b, lo, hi)))


def main():
    import mujoco
    from common import build_world
    from collect_manipulation_data import LAYOUT, reset_test_scene
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups', type=int, default=48)
    p.add_argument('--seed', type=int, default=2029)
    p.add_argument('--output', default='data/action_branches_2029')
    args = p.parse_args()
    if not 12 <= args.groups <= 200: p.error('--groups must be 12 to 200')
    out = ROOT / args.output
    if out.exists(): raise SystemExit(f'Output exists: {out}; use a new --output directory.')
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    ck = torch.load(ROOT/'checkpoints/manipulation_pilot_v2/world_model.pt', map_location='cpu', weights_only=True)
    net = Rollout(ck).eval()
    w = build_world(); m, d = w['model'], w['data']; aid = w['actuator_ids']; arm = w['qpos_adr'][:5]
    lo, hi = w['lo'].copy(), w['hi'].copy(); spec = ck['interface']
    joints = [dict(name=str(m.joint(i).name), type=int(m.jnt_type[i]), qpos_address=int(m.jnt_qposadr[i]), qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    if (m.nq != spec['nq'] or m.nv != spec['nv'] or m.nq+m.nv != ck['state_dim'] or joints != spec['joint_order']
        or list(map(int,w['qpos_adr'])) != list(ck['robot_qpos_addresses'])
        or [str(m.actuator(int(i)).name) for i in aid] != spec['action_names']
        or not np.allclose(lo,spec['action_low_rad']) or not np.allclose(hi,spec['action_high_rad'])
        or w['substeps'] != spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'], 1/30)):
        raise RuntimeError('Live model and V2 checkpoint interface differ.')
    robot = {m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    objects = {m.body(n).id for n in (*LAYOUT,'box')}; table = m.geom('table').id
    red = m.body('red_cube').id; rq = int(ck['red_qpos_address'])
    if int(m.jnt_qposadr[m.body_jntadr[red]]) != rq: raise RuntimeError('Red cube address mismatch')
    def state(dat): return np.r_[dat.qpos, dat.qvel].astype(np.float32)
    def collision(dat):
        for k in range(dat.ncon):
            c = dat.contact[k]; g1,g2 = int(c.geom1),int(c.geom2)
            if min(g1,g2)<0 or c.dist>0: continue
            for a,b in ((g1,g2),(g2,g1)):
                if int(m.geom_bodyid[a]) in robot and (b==table or int(m.geom_bodyid[b]) in objects|robot):
                    return f'{m.geom(a).name or a}/{m.geom(b).name or b}'
        return ''
    def step(dat, ctrl):
        t = float(dat.time); dat.ctrl[aid] = ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,dat); mujoco.mj_forward(m,dat)
            if not np.isfinite(state(dat)).all(): return 'nonfinite state'
            reason = collision(dat)
            if reason: return reason
        if not np.isclose(dat.time-t, 1/30, atol=1e-8): return 'unexpected step duration'
        return ''
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    def save(dat):
        x = np.empty(mujoco.mj_stateSize(m,flag)); mujoco.mj_getState(m,dat,x,flag); return x
    def restore(dat,x):
        mujoco.mj_resetData(m,dat); mujoco.mj_setState(m,dat,x,flag)
        mujoco.mj_forward(m,dat); mujoco.mj_setState(m,dat,x,flag)
    branch = mujoco.MjData(m)
    waypoint = np.deg2rad([-0.07,-18.29,4.28,93.98,3.63])
    original = tuple(LAYOUT['red_cube']); groups=[]; records=[]; rejected=[]; skips=[]; diagnostics=[]
    try:
        for g in range(args.groups):
            frac = float(rng.uniform(0,0.55)); off = rng.uniform(-0.008,0.008,2)
            jitter = rng.uniform(-2,2,5)
            LAYOUT['red_cube'] = (original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            reset_test_scene(w); home = d.ctrl[aid].copy()
            dest = home.copy(); dest[:5] += frac*(waypoint-home[:5])+np.deg2rad(jitter); dest=np.clip(dest,lo,hi)
            reason = ''
            for ctrl in [home]*30 + [home+(i/90)**2*(3-2*i/90)*(dest-home) for i in range(1,91)] + [dest]*24:
                reason = step(d,ctrl)
                if reason: break
            if reason:
                skips.append(dict(group=g,reason=reason)); print(f'Group {g:03d}: skipped initialization: {reason}',flush=True); continue
            s0=state(d); initial=save(d); ctrl=d.ctrl[aid].copy()
            labels, acts=sequences(ctrl,lo,hi,rng)
            with torch.inference_mode():
                pred=torch.from_numpy(np.repeat(s0[None,:],len(labels),axis=0))
                for k in range(H): pred=net(pred,torch.from_numpy(acts[:,k,:].astype(np.float32)))
                pred=pred.numpy()
            endpoints={}; group_n=0
            for j,(label,seq) in enumerate(zip(labels,acts)):
                restore(branch,initial)
                if not np.array_equal(state(branch),s0): raise RuntimeError('Branch initial state mismatch')
                before=[]; after=[]; reason=''
                for a in seq:
                    before.append(state(branch)); reason=step(branch,a)
                    if reason: break
                    after.append(state(branch))
                if reason:
                    rejected.append(dict(group=g,label=label,reason=reason,completed_steps=len(after))); continue
                x,y=np.stack(before),np.stack(after)
                records.append((g,label,ctrl.astype(np.float32),x,seq.astype(np.float32),y)); group_n+=1
                endpoints[j]=y[-1,arm].copy()
            # Compare paired action effects relative to hold, not absolute pose errors.
            if 0 in endpoints and np.isfinite(pred[0]).all():
                for j in endpoints:
                    if j and np.isfinite(pred[j]).all():
                        actual=np.rad2deg(endpoints[j]-endpoints[0]); predicted=np.rad2deg(pred[j,arm]-pred[0,arm])
                        diagnostics.append((g,labels[j],actual,predicted))
            groups.append(dict(group=g,path_fraction=frac,red_offset_m=off.tolist(),joint_jitter_deg=jitter.tolist(),complete_branches=group_n))
            print(f'Group {g:03d}: {group_n}/{len(labels)} complete non-contact branches',flush=True)
    finally:
        LAYOUT['red_cube']=original
    usable=sorted({r[0] for r in records})
    if len(usable)<3: raise RuntimeError('Too few usable groups; no dataset saved.')
    gids,labels,previous,x,a,y=zip(*records)
    data=dict(group_id=np.asarray(gids,dtype=np.int32),candidate=np.asarray(labels),initial_ctrl=np.stack(previous),states=np.stack(x),actions=np.stack(a),next_states=np.stack(y))
    if not all(np.isfinite(data[k]).all() for k in ('initial_ctrl','states','actions','next_states')): raise RuntimeError('Nonfinite collected data')
    if not np.array_equal(data['states'][:,1:],data['next_states'][:,:-1]): raise RuntimeError('Nonconsecutive transitions')
    delta=np.diff(np.concatenate((data['initial_ctrl'][:,None,:],data['actions']),axis=1),axis=1)
    if np.max(np.abs(delta)) > np.deg2rad(0.6001) or np.max(np.abs(delta[:,:,5]))>1e-7: raise RuntimeError('Action bounds violated')
    # Entire restored starting-state groups remain together; no branch leakage.
    split_rng=np.random.default_rng(args.seed+10000); shuffled=split_rng.permutation(usable).tolist(); n=max(1,len(usable)//6)
    splits=dict(train=sorted(shuffled[2*n:]),validation=sorted(shuffled[:n]),test=sorted(shuffled[n:2*n]))
    out.mkdir(parents=True)
    np.savez_compressed(out/'branches.npz',**data)
    (out/'metadata.json').write_text(json.dumps(dict(seed=args.seed,interface=spec,horizon=H,groups=groups,skipped=skips,rejected=rejected,split=splits),indent=2),encoding='utf-8')
    lines=['SO-101 NON-CONTACT BRANCH DATASET',f'Seed: {args.seed}',f'Initial groups requested/usable: {args.groups}/{len(usable)}',f'Skipped initializations: {len(skips)}',f'Candidate branches planned per initialized group: 38',f'Complete branches: {len(records)}',f'Rejected branches: {len(rejected)}',f'Complete transitions: {len(records)*H}',f'State shape: {data["states"].shape}',f'Action shape: {data["actions"].shape}',f'Next state shape: {data["next_states"].shape}',f'Maximum command increment: {np.rad2deg(np.max(np.abs(delta))):.4f} deg', 'All complete branches finite and temporally consecutive: True', 'Gripper fixed throughout each branch: True',f'Group split: {splits}', f'Split branch counts: { {k:int(np.isin(data["group_id"],v).sum()) for k,v in splits.items()} }','', 'PAIRED ACTION-EFFECT AUDIT (V2 frozen; relative to hold from identical state)']
    if diagnostics:
        gg,ll,actual,predicted=zip(*diagnostics); actual=np.stack(actual); predicted=np.stack(predicted)
        np.savez_compressed(out/'v2_action_effect_audit.npz',group_id=np.asarray(gg),candidate=np.asarray(ll),actual_deg=actual,predicted_deg=predicted)
        lines += [f'Comparable pairs: {len(actual)}', f'V2 paired terminal joint effect RMSE: {np.sqrt(np.mean((actual-predicted)**2)):.4f} deg',f'Zero-effect baseline RMSE: {np.sqrt(np.mean(actual**2)):.4f} deg']
        for k,name in enumerate(spec['action_names'][:5]):
            mask=np.abs(actual[:,k])>0.1
            sign=np.mean(np.sign(actual[mask,k])==np.sign(predicted[mask,k])) if mask.any() else float('nan')
            lines.append(f'{name}: meaningful effect pairs={mask.sum()}, sign agreement={sign:.3f}, effect RMSE={np.sqrt(np.mean((actual[:,k]-predicted[:,k])**2)):.4f} deg')
    else: lines.append('No comparable finite pairs; inspect before training.')
    if skips or rejected: lines += ['', 'REJECTION REASONS:'] + [str(v) for v in skips+rejected][:30]
    lines += ['', 'Only complete non-contact sequences included. Rejected branches are documented separately.', 'All split groups are new local initializations; V2 audit is diagnostic, not a fresh final benchmark for a future trained model.', 'No model weights changed, no grasp/contact prediction or MPC performance established.']
    report='\n'.join(lines)+'\n'; (out/'branch_dataset_report.txt').write_text(report,encoding='utf-8'); print(report,flush=True)

if __name__=='__main__': main()
