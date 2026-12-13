"""Closed-loop five-step joint MPC, frozen V3 vs target-copy. Simulation only."""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
from train_action_world_model_v3 import ArmDynamics, NAMES
from test_world_model_action_ranking import candidate_sequences, cost_deg, H
ROOT=Path(__file__).resolve().parent
METHODS=('V3','target-copy')

def candidates(ctrl, goal, lo, hi):
    # The original 26 branches plus 4 goal-limited ramps. Absolute radians.
    labels, a=candidate_sequences(ctrl,goal-ctrl[:5],lo,hi)
    extra=[]
    for speed in (.15,.3,.45,.6):
        s=np.repeat(ctrl[None,:],H,axis=0)
        delta=goal-ctrl[:5]
        s[:,:5]+=np.sign(delta)*np.minimum(np.abs(delta),np.deg2rad(speed)*np.arange(1,H+1)[:,None])
        extra.append(np.clip(s,lo,hi)); labels.append(f'goal_stop_{speed:.2f}')
    a=np.concatenate((a,np.stack(extra)),axis=0)
    if np.max(np.abs(np.diff(np.concatenate((np.repeat(ctrl[None,None,:],len(a),axis=0),a),axis=1),axis=1)))>np.deg2rad(.600001): raise RuntimeError('command increment exceeded')
    return labels,a

def choose(model, method, qv, ctrl, goal, lo, hi):
    labels,a=candidates(ctrl,goal,lo,hi)
    if method=='V3':
        with torch.inference_mode():
            x=torch.as_tensor(np.repeat(qv[None,:],len(a),axis=0),dtype=torch.float32)
            pred=model.rollout(x,torch.as_tensor(a[:,:,:5],dtype=torch.float32)).numpy()
        terminal=pred[:,-1,:5]; valid=np.isfinite(pred).all(axis=(1,2))
    else:
        terminal=a[:,-1,:5]; valid=np.isfinite(terminal).all(axis=1)
    score=cost_deg(terminal,goal)
    # Tie-break tiny numerical differences in favour of less command travel.
    effort=np.sqrt(np.mean(np.rad2deg(a[:,:,:5]-ctrl[:5])**2,axis=(1,2)))
    score=score+1e-5*effort
    if not valid.all() or not np.isfinite(score).all(): raise RuntimeError('nonfinite candidate')
    j=int(np.argmin(score)); return a[j,0].copy(),labels[j],float(cost_deg(terminal[j],goal)),len(a)

def main():
    import mujoco
    from common import build_world
    from collect_manipulation_data import LAYOUT, reset_test_scene
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2032); p.add_argument('--trials',type=int,default=12)
    p.add_argument('--output',default='data/joint_mpc_v3_2032'); p.add_argument('--visual',action='store_true')
    args=p.parse_args(); out=ROOT/args.output
    if not 1<=args.trials<=12: p.error('trials must be 1..12')
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose another --output.')
    out.mkdir(parents=True); torch.set_num_threads(4); rng=np.random.default_rng(args.seed)
    ck=torch.load(ROOT/'checkpoints/action_world_model_v3/arm_world_model.pt',map_location='cpu',weights_only=True)
    if ck['version']!='v3_arm_specialist' or ck['joint_names']!=NAMES: raise RuntimeError('Wrong V3 checkpoint')
    model=ArmDynamics(ck['input_mean'],ck['input_std']); model.load_state_dict(ck['model_state']); model.eval()
    w=build_world(); m,d=w['model'],w['data']; aid=w['actuator_ids']; lo,hi=w['lo'].copy(),w['hi'].copy()
    qi=list(map(int,w['qpos_adr'][:5])); vi=list(map(int,m.nq+w['dof_adr'][:5])); dof=w['dof_adr'][:5]
    spec=ck['interface']; joints=[dict(name=str(m.joint(i).name),type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    if (m.nq!=spec['nq'] or m.nv!=spec['nv'] or joints!=spec['joint_order'] or qi!=ck['qpos_indices'] or vi!=ck['qvel_indices'] or [str(m.actuator(int(i)).name) for i in aid]!=spec['action_names'] or not np.allclose(lo,spec['action_low_rad']) or not np.allclose(hi,spec['action_high_rad']) or w['substeps']!=spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'],1/30)):
        raise RuntimeError('Live MuJoCo/checkpoint interface mismatch')
    robot={m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    objects={m.body(n).id for n in (*LAYOUT,'box')}; table=m.geom('table').id
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    def save():
        x=np.empty(mujoco.mj_stateSize(m,flag)); mujoco.mj_getState(m,d,x,flag); return x
    def restore(x):
        mujoco.mj_resetData(m,d); mujoco.mj_setState(m,d,x,flag); mujoco.mj_forward(m,d); mujoco.mj_setState(m,d,x,flag)
    def qv(): return np.r_[d.qpos[qi],d.qvel[dof]].astype(np.float32)
    viewer=None
    if args.visual:
        import mujoco.viewer
        viewer=mujoco.viewer.launch_passive(m,d)
    def step(ctrl):
        t=float(d.time); d.ctrl[aid]=ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
            if not np.isfinite(np.r_[d.qpos,d.qvel]).all(): return 'nonfinite physics'
            for k in range(d.ncon):
                c=d.contact[k]; a,b=int(c.geom1),int(c.geom2)
                if min(a,b)<0 or c.dist>0: continue
                for x,y in ((a,b),(b,a)):
                    if int(m.geom_bodyid[x]) in robot and (y==table or int(m.geom_bodyid[y]) in robot|objects): return f'penetrating contact {m.geom(x).name or x}/{m.geom(y).name or y}'
        if not np.isclose(d.time-t,1/30,atol=1e-8): return 'unexpected time advance'
        if viewer:
            if not viewer.is_running(): return 'viewer closed'
            viewer.sync(); time.sleep(1/30)
        return ''
    waypoint=np.deg2rad([-0.07,-18.29,4.28,93.98,3.63]); original=tuple(LAYOUT['red_cube'])
    # Small multi-joint goals near the training path, not full-workspace claims.
    offsets=np.array([[6,-3,2,0,1],[-4,5,-3,2,-2],[3,-2,5,-4,3],[-5,2,1,5,-4],[2,4,-5,-3,5],[-3,-5,4,2,-3]],float)
    rows=[]; records=[]; lines=[]; skips=[]
    try:
        for t in range(args.trials):
            frac=(.10,.28,.43)[t%3]; off=rng.uniform(-.008,.008,2); jitter=rng.uniform(-1.5,1.5,5)
            LAYOUT['red_cube']=(original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            reset_test_scene(w); home=d.ctrl[aid].copy(); dest=home.copy(); dest[:5]+=frac*(waypoint-home[:5])+np.deg2rad(jitter); dest=np.clip(dest,lo,hi)
            bad=''
            for ctrl in [home]*30+[home+(i/90)**2*(3-2*i/90)*(dest-home) for i in range(1,91)]+[dest]*24:
                bad=step(ctrl)
                if bad: break
            if bad:
                skips.append((t+1,bad)); print('Initialization rejected:',t+1,bad,flush=True); continue
            initial=save(); initial_q=qv(); goal=np.clip(d.qpos[qi]+np.deg2rad(offsets[t%6]+rng.uniform(-.4,.4,5)),lo[:5],hi[:5]); start_err=float(cost_deg(d.qpos[qi],goal))
            for method in METHODS:
                restore(initial)
                if not np.array_equal(qv(),initial_q): raise RuntimeError('Starting state mismatch')
                consecutive=0; lat=[]; errors=[]; maxes=[]; finite=0; failure=''; final_error=start_err; peak_vel=float('nan')
                for k in range(1,91):
                    tick=time.perf_counter()
                    try: a,label,pred,n=choose(model,method,qv(),d.ctrl[aid].copy(),goal,lo,hi)
                    except RuntimeError as exc: failure=str(exc); break
                    lat.append((time.perf_counter()-tick)*1000); finite+=n
                    failure=step(a)
                    final_error=float(cost_deg(d.qpos[qi],goal)); maxerr=float(np.max(np.abs(np.rad2deg(d.qpos[qi]-goal)))); peak_vel=float(np.max(np.abs(np.rad2deg(d.qvel[dof]))))
                    errors.append(final_error); maxes.append(maxerr)
                    consecutive=consecutive+1 if not failure and final_error<=.15 and maxerr<=.30 and peak_vel<=2.0 else 0
                    rows.append([t+1,method,k,float(d.time),label,pred,final_error,maxerr,peak_vel,lat[-1],consecutive,failure,*np.rad2deg(goal),*np.rad2deg(d.qpos[qi]),*np.rad2deg(a)])
                    if failure or consecutive>=15: break
                success=not failure and consecutive>=15
                result=dict(trial=t+1,method=method,success=success,steps=len(errors),final=final_error,start=start_err,mean=float(np.mean(errors)) if errors else np.nan,lat=lat,finite=finite,reason=failure or ('' if success else 'timeout'))
                records.append(result)
                line=f'Trial {t+1:02d} | {method} | {"PASS" if success else "FAIL"} | start/final RMSE {start_err:.4f}/{final_error:.4f} deg | executed steps {len(errors)} | stable {consecutive}/15 | mean tracking error {result["mean"]:.4f} deg | reason {result["reason"] or "none"}'
                lines.append(line); print(line,flush=True)
    finally:
        LAYOUT['red_cube']=original
        if viewer: viewer.close()
    tail=[f'Initialized trials: {args.trials-len(skips)}/{args.trials}']+[f'Skipped {t}: {b}' for t,b in skips]
    for method in METHODS:
        r=[x for x in records if x['method']==method]; latency=np.array([v for x in r for v in x['lat']]); count=sum(x['success'] for x in r)
        tail += [method,f'Success: {count}/{args.trials}; failed or skipped: {args.trials-count}',f'Finite candidates evaluated: {sum(x["finite"] for x in r)}', f'Mean final joint RMSE across attempted trials: {np.mean([x["final"] for x in r]) if r else np.nan:.6f} deg',f'Mean simulated duration (successful trials only, including hold): {np.mean([x["steps"]/30 for x in r if x["success"]]) if count else np.nan:.4f} s',f'Planning latency mean/p95: {latency.mean() if len(latency) else np.nan:.3f}/{np.percentile(latency,95) if len(latency) else np.nan:.3f} ms',f'Planning latency <=33.33 ms: {int((latency<=1000/30).sum())}/{len(latency)}','Gate: '+('PASS' if count==args.trials and args.trials==12 else 'REVIEW (partial or failed trials)'),'']
    head=['SO-101 CLOSED-LOOP NON-CONTACT JOINT MPC V3',f'Seed {args.seed}; {args.trials} paired trials; 30 candidates per control step; H=5; max increment 0.6 deg.', 'Replan at 30 Hz simulation time, execute only first command. No physics candidate replay or model weight updates.', 'Acceptance: 15 consecutive samples with joint RMSE <=0.15 deg, max joint error <=0.30 deg, max joint speed <=2 deg/s, within 90 steps; no monitored penetrating contacts. Full gate requires 12/12.','Latency measures candidate generation and scoring only, not full wall-clock loop. No contact or hardware validation.','']
    (out/'joint_mpc_report.txt').write_text('\n'.join(head+lines+['']+tail)+'\n',encoding='utf-8')
    with (out/'joint_mpc_trace.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['trial','method','step','sim_time_s','candidate','predicted_terminal_rmse_deg','actual_current_rmse_deg','max_error_deg','max_speed_deg_s','plan_ms','stable_samples','failure',*[f'goal_{n}_deg' for n in NAMES],*[f'actual_{n}_deg' for n in NAMES],*[f'command_{i+1}_deg' for i in range(6)]]); wr.writerows(rows)
    print('\n'.join(tail)); print('Saved:',out)

if __name__=='__main__': main()
