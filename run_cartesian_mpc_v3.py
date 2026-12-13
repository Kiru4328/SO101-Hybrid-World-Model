"""Local Cartesian position MPC: V3 vs target-copy; SO-101 MuJoCo only.
Uses analytical kinematics for scoring, never physics rollouts for selection.
Run beside the earlier training/collection/MPC scripts. No new dependencies.
"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import torch
from train_action_world_model_v3 import ArmDynamics, NAMES
from run_joint_mpc_v3 import candidates, H
ROOT=Path(__file__).resolve().parent
METHODS=('V3','target-copy')

def local_joint_goal(q, J, error, lo, hi):
    # Damped position Jacobian inverse; only the Cartesian target enters the planner.
    delta=J.T@np.linalg.solve(J@J.T+0.015**2*np.eye(3),error)
    delta*=min(1.,np.deg2rad(3.)/max(np.max(np.abs(delta)),1e-12))
    return np.clip(q+delta,lo,hi)

def select(model, method, qv, ctrl, goal, pos, J, lo, hi, fk):
    qgoal=local_joint_goal(qv[:5].astype(float),J,goal-pos,lo[:5],hi[:5])
    labels,a=candidates(ctrl,qgoal,lo,hi)
    if method=='V3':
        with torch.inference_mode():
            s=torch.as_tensor(np.repeat(qv[None,:],len(a),axis=0),dtype=torch.float32)
            pred=model.rollout(s,torch.as_tensor(a[:,:,:5],dtype=torch.float32)).numpy()
        if not np.isfinite(pred).all(): raise RuntimeError('nonfinite neural prediction')
        terminal=pred[:,-1,:5]
    else: terminal=a[:,-1,:5]
    xyz=np.stack([fk(q) for q in terminal])
    err=np.linalg.norm(xyz-goal,axis=1)*1000
    effort=np.sqrt(np.mean(np.rad2deg(a[:,:,:5]-ctrl[:5])**2,axis=(1,2)))
    # Small tolerance deadband and movement penalty to discourage terminal chatter.
    score=np.maximum(0.,err-.35)+.03*effort
    if not np.isfinite(score).all(): raise RuntimeError('nonfinite candidate score')
    j=int(np.argmin(score))
    return a[j,0].copy(),labels[j],float(err[j]),len(a)

def main():
    import mujoco
    from common import build_world
    from collect_manipulation_data import LAYOUT, reset_test_scene
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=2033); p.add_argument('--trials',type=int,default=12)
    p.add_argument('--output',default='data/cartesian_mpc_v3_2033'); p.add_argument('--visual',action='store_true')
    args=p.parse_args(); out=ROOT/args.output
    if not 1<=args.trials<=12: p.error('trials must be 1..12')
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose another --output.')
    torch.set_num_threads(4); rng=np.random.default_rng(args.seed)
    ck=torch.load(ROOT/'checkpoints/action_world_model_v3/arm_world_model.pt',map_location='cpu',weights_only=True)
    if ck['version']!='v3_arm_specialist' or ck['joint_names']!=NAMES: raise RuntimeError('Wrong V3 checkpoint')
    model=ArmDynamics(ck['input_mean'],ck['input_std']); model.load_state_dict(ck['model_state']); model.eval()
    w=build_world(); m,d=w['model'],w['data']; aid=w['actuator_ids']; lo,hi=w['lo'].copy(),w['hi'].copy()
    qi=list(map(int,w['qpos_adr'][:5])); dof=w['dof_adr'][:5]; vi=list(map(int,m.nq+dof))
    spec=ck['interface']; joints=[dict(name=str(m.joint(i).name),type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    if (m.nq!=spec['nq'] or m.nv!=spec['nv'] or joints!=spec['joint_order'] or qi!=ck['qpos_indices'] or vi!=ck['qvel_indices'] or [str(m.actuator(int(i)).name) for i in aid]!=spec['action_names'] or not np.allclose(lo,spec['action_low_rad']) or not np.allclose(hi,spec['action_high_rad']) or w['substeps']!=spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'],1/30)):
        raise RuntimeError('Live MuJoCo/checkpoint interface mismatch')
    robot={m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    objects={m.body(n).id for n in (*LAYOUT,'box')}; table=m.geom('table').id
    site=m.site('gripperframe').id; scratch=mujoco.MjData(m)
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    def save():
        x=np.empty(mujoco.mj_stateSize(m,flag)); mujoco.mj_getState(m,d,x,flag); return x
    def restore(x):
        mujoco.mj_resetData(m,d); mujoco.mj_setState(m,d,x,flag); mujoco.mj_forward(m,d); mujoco.mj_setState(m,d,x,flag)
    def qv(): return np.r_[d.qpos[qi],d.qvel[dof]].astype(np.float32)
    def fk(q):
        scratch.qpos[:]=d.qpos; scratch.qpos[qi]=q
        mujoco.mj_kinematics(m,scratch)
        return scratch.site_xpos[site].copy()
    def jac():
        jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv)); mujoco.mj_jacSite(m,d,jp,jr,site); return jp[:,dof]
    viewer=None
    if args.visual:
        from mujoco import viewer as mjviewer
        viewer=mjviewer.launch_passive(m,d)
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
    offsets=np.array([[6,-3,2,0,1],[-4,5,-3,2,-2],[3,-2,5,-4,3],[-5,2,1,5,-4],[2,4,-5,-3,5],[-3,-5,4,2,-3]],float)
    rows=[]; records=[]; lines=[]; skips=[]; out.mkdir(parents=True)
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
                skips.append((t+1,bad)); continue
            initial=save(); initial_q=qv(); start=d.site_xpos[site].copy(); red0=d.xpos[m.body('red_cube').id].copy()
            if not np.allclose(fk(d.qpos[qi]),start,atol=1e-8): raise RuntimeError('FK does not match current site position')
            # Generate a locally reachable target via FK of a bounded configuration.
            # Discard that joint configuration: the planner receives ONLY Cartesian goal.
            goal=fk(np.clip(d.qpos[qi]+np.deg2rad(offsets[t%6]+rng.uniform(-.4,.4,5)),lo[:5],hi[:5]))
            start_err=float(np.linalg.norm(start-goal)*1000)
            if start_err<3.: skips.append((t+1,'target displacement below 3 mm')); continue
            for method in METHODS:
                restore(initial)
                if not np.array_equal(qv(),initial_q): raise RuntimeError('Starting state mismatch')
                consecutive=0; lat=[]; loop=[]; errors=[]; finite=0; failure=''; final_error=start_err; drift=0.
                for k in range(1,121):
                    tick=time.perf_counter()
                    try: a,label,pred,n=select(model,method,qv(),d.ctrl[aid].copy(),goal,d.site_xpos[site].copy(),jac(),lo,hi,fk)
                    except (RuntimeError,np.linalg.LinAlgError) as exc: failure=str(exc); break
                    lat.append((time.perf_counter()-tick)*1000); finite+=n
                    failure=step(a)
                    pos=d.site_xpos[site].copy(); final_error=float(np.linalg.norm(pos-goal)*1000)
                    speed=float(np.linalg.norm(jac()@d.qvel[dof])*1000)
                    max_joint_speed=float(np.max(np.abs(np.rad2deg(d.qvel[dof]))))
                    drift=max(drift,float(np.linalg.norm(d.xpos[m.body('red_cube').id]-red0)*1000))
                    if drift>1.0: failure=failure or 'red cube moved >1 mm'
                    errors.append(final_error)
                    consecutive=consecutive+1 if not failure and final_error<=1.0 and speed<=5.0 and max_joint_speed<=2.0 else 0
                    loop.append((time.perf_counter()-tick)*1000)
                    rows.append([t+1,method,k,float(d.time),label,pred,final_error,speed,max_joint_speed,drift,lat[-1],loop[-1],consecutive,failure,*goal,*pos,*np.rad2deg(d.qpos[qi]),*np.rad2deg(a)])
                    if failure or consecutive>=15: break
                success=not failure and consecutive>=15
                r=dict(trial=t+1,method=method,success=success,steps=len(errors),final=final_error,start=start_err,mean=float(np.mean(errors)) if errors else np.nan,lat=lat,loop=loop,finite=finite,reason=failure or ('' if success else 'timeout'))
                records.append(r)
                line=f'Trial {t+1:02d} | {method} | {"PASS" if success else "FAIL"} | goal XYZ (m) {np.round(goal,5)} | start/final error {start_err:.3f}/{final_error:.3f} mm | steps {len(errors)} | stable {consecutive}/15 | max red drift {drift:.3f} mm | reason {r["reason"] or "none"}'
                lines.append(line); print(line,flush=True)
    finally:
        LAYOUT['red_cube']=original
        if viewer: viewer.close()
    tail=[f'Initialized trials: {args.trials-len(skips)}/{args.trials}']+[f'Skipped {t}: {b}' for t,b in skips]
    for method in METHODS:
        r=[x for x in records if x['method']==method]; latency=np.array([v for x in r for v in x['lat']]); full=np.array([v for x in r for v in x['loop']]); count=sum(x['success'] for x in r)
        tail += [method,f'Success: {count}/{args.trials}; failed or skipped: {args.trials-count}',f'Finite candidates evaluated: {sum(x["finite"] for x in r)}',f'Mean final position error across attempted trials: {np.mean([x["final"] for x in r]) if r else np.nan:.6f} mm',f'Mean simulated duration (successful trials only, including hold): {np.mean([x["steps"]/30 for x in r if x["success"]]) if count else np.nan:.4f} s',f'Planning latency mean/p95: {latency.mean() if len(latency) else np.nan:.3f}/{np.percentile(latency,95) if len(latency) else np.nan:.3f} ms',f'Planning latency <=33.33 ms: {int((latency<=1000/30).sum())}/{len(latency)}',f'Measured control-cycle wall time mean/p95 (includes visual sleep if enabled): {full.mean() if len(full) else np.nan:.3f}/{np.percentile(full,95) if len(full) else np.nan:.3f} ms',f'Control cycles <=33.33 ms: {int((full<=1000/30).sum())}/{len(full)}','Task gate: '+('PASS' if count==args.trials and args.trials==12 else 'REVIEW (partial or failed trials)'),'']
    head=['SO-101 CLOSED-LOOP LOCAL CARTESIAN POSITION MPC',f'Seed {args.seed}; {args.trials} paired trials; 30 candidates, H=5, 0.6 deg/step max.', 'Goal: gripperframe XYZ only; no orientation target. Goals constructed by FK of small joint perturbations, not provided as joint goals to planner. Shared damped Jacobian candidate direction; V3 or target-copy scores using FK, no candidate physics rollouts.', 'Acceptance: 15 consecutive samples with position error <=1 mm, tool speed <=5 mm/s, max joint speed <=2 deg/s within 120 steps; red drift <=1 mm and no monitored penetrating contacts. Full task gate requires 12/12.', 'Latency: planning includes Jacobian and candidate FK; control cycle includes physics and measurements, excludes report writing/initialization and viewer overhead when headless. No hard real-time, grasp, contact or hardware claim.','']
    (out/'cartesian_mpc_report.txt').write_text('\n'.join(head+lines+['']+tail)+'\n',encoding='utf-8')
    with (out/'cartesian_mpc_trace.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['trial','method','step','sim_time_s','candidate','predicted_terminal_error_mm','actual_error_mm','tool_speed_mm_s','max_joint_speed_deg_s','red_drift_mm','plan_ms','control_cycle_ms','stable_samples','failure',*[f'goal_{x}_m' for x in 'xyz'],*[f'actual_{x}_m' for x in 'xyz'],*[f'actual_{n}_deg' for n in NAMES],*[f'command_{i+1}_deg' for i in range(6)]]); wr.writerows(rows)
    print('\n'.join(tail)); print('Saved:',out)

if __name__=='__main__': main()
