"""Phase 20B: hybrid V3 non-contact path MPC + V4.1 live jaw MPC. Simulation only.
Preserves validated IK orientation, grasp acquisition, loaded arm path and release.
Run next to the existing scripts. No datasets or checkpoints modified.
"""
from pathlib import Path
import argparse
import json
import csv
import torch
from train_contact_world_model_v4_1 import load
from train_action_world_model_v3 import ArmDynamics, NAMES
from test_contact_action_selection_v4_1 import select
import time
import numpy as np
import mujoco
import mujoco.viewer
from common import build_world

REPORT = Path(__file__).resolve().with_name('place_report.txt')
# Proposed test layout, metres, on the table at z=0. Red stays at its original pose.
LAYOUT = {
    'red_cube': (0.23, 0.00, 0.015),
    'green_cube': (0.29, -0.07, 0.015),
    'blue_cube': (0.35, -0.07, 0.015),
    'yellow_cube': (0.41, -0.07, 0.015),
}
UP = np.array([0., 0., 1.])
POS_TOL = 0.004  # metres
ANGLE_TOL = 5.0  # deviation from the selected approach axis, degrees
MAX_TILT = 45.0  # approach only; not a grasp acceptance criterion


# Provisional simulation supervisor: measured force, not neural prediction.
# The original 15 N substep abort remains unchanged.
FORCE_ENTER = 1.2
FORCE_EXIT = 0.8

def supervisor_active(latched, forces):
    f = np.asarray(forces, dtype=float)
    if f.shape != (2,) or not np.isfinite(f).all():
        raise RuntimeError('Invalid measured jaw force')
    return bool(max(f) > FORCE_EXIT if latched else max(f) >= FORCE_ENTER)

def relief_command(previous, anchor, lo, hi, forces):
    lower = max(lo, anchor-np.deg2rad(2.))
    upper = min(hi, anchor+np.deg2rad(2.))
    delta = np.deg2rad(np.clip(.5*(max(forces)-.6), 0., .25))
    return float(np.clip(previous+delta,lower,upper))

ARM_STEP = np.deg2rad(.6)
ARM_CORRIDOR = np.deg2rad(.4)


def arm_candidates(prev, ref, lo, hi):
    """25 bounded five-step plans in a tube around the reference joint path."""
    prev=np.asarray(prev,float); ref=np.asarray(ref,float)
    if prev.shape!=(5,) or ref.shape!=(5,5): raise ValueError('arm shape mismatch')
    variants=[(g,np.zeros(5)) for g in (1.,.5,.75,1.25,1.5)]
    for i in range(5):
        for b in (-.16,-.08,.08,.16):
            bias=np.zeros(5); bias[i]=np.deg2rad(b); variants.append((1.,bias))
    plans=[]
    for gain,bias in variants:
        a=[]; last=prev.copy()
        for r in ref:
            last=np.clip(last+np.clip(gain*(r+bias-last),-ARM_STEP,ARM_STEP),lo,hi)
            a.append(last.copy())
        plans.append(a)
    a=np.asarray(plans)
    if np.max(np.abs(np.diff(np.concatenate([np.broadcast_to(prev,(len(a),1,5)),a],axis=1),axis=1)))>ARM_STEP+1e-10: raise RuntimeError('Arm increment exceeded')
    valid=(np.abs(a-ref[None,:,:])<=ARM_CORRIDOR+1e-10).all((1,2))
    return a,valid


def choose_arm(model, mode, qv, prev, ref, lo, hi):
    a,valid=arm_candidates(prev,ref,lo,hi)
    if mode=='V3':
        with torch.inference_mode():
            pred=model.rollout(torch.as_tensor(np.repeat(qv[None,:],len(a),axis=0),dtype=torch.float32),torch.as_tensor(a,dtype=torch.float32)).cpu().numpy()
        if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite V3 prediction')
        q=pred[:,:,:5]
    elif mode=='target-copy': q=a
    else: raise ValueError('Unknown arm planner')
    e=np.rad2deg(q-ref[None,:,:]); effort=np.rad2deg(a-ref[None,:,:])
    score=np.sqrt(np.mean(e**2,axis=(1,2)))+.5*np.sqrt(np.mean(e[:,-1]**2,axis=1))+.02*np.sqrt(np.mean(effort**2,axis=(1,2)))
    if not np.isfinite(score).all() or not valid.any(): raise RuntimeError('No valid finite arm candidate inside reference corridor')
    j=int(np.argmin(np.where(valid,score,np.inf)))
    return a[j,0].copy(),j,float(score[j]),int(valid.sum())


def verify_interfaces(w, arm_ck, contact_ck):
    m=w['model']; aid=w['actuator_ids']; qi=list(map(int,w['qpos_adr'][:5])); vi=list(map(int,m.nq+w['dof_adr'][:5]))
    order=[dict(name=str(m.joint(i).name),type=int(m.jnt_type[i]),qpos_address=int(m.jnt_qposadr[i]),qvel_address=int(m.jnt_dofadr[i])) for i in range(m.njnt)]
    for ck in (arm_ck,contact_ck):
        spec=ck['interface']
        if (m.nq!=spec['nq'] or m.nv!=spec['nv'] or order!=spec['joint_order'] or [str(m.actuator(int(i)).name) for i in aid]!=spec['action_names'] or not np.allclose(w['lo'],spec['action_low_rad']) or not np.allclose(w['hi'],spec['action_high_rad']) or w['substeps']!=spec['substeps'] or not np.isclose(m.opt.timestep*w['substeps'],1/30)):
            raise RuntimeError('Live MuJoCo/checkpoint interface mismatch')
    if qi!=arm_ck['qpos_indices'] or vi!=arm_ck['qvel_indices']: raise RuntimeError('Arm checkpoint address mismatch')


def reset_test_scene(w):
    """Reset objects by free-joint state before physics; never teleport during motion."""
    w['reset']()
    m, d = w['model'], w['data']
    for name, xyz in LAYOUT.items():
        b = m.body(name).id
        j = int(m.body_jntadr[b])
        if m.body_jntnum[b] != 1 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError(f'{name} does not have the expected free joint')
        q, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        d.qpos[q:q+7] = [*xyz, 1., 0., 0., 0.]
        d.qvel[v:v+6] = 0.
    mujoco.mj_forward(m, d)


def collect_episode(episode_id, report_path, policy):
    log = []
    rows = []
    phase = 'settle'
    def emit(message):
        nonlocal phase
        msg = str(message)
        log.append(msg)
        # Controller log markers define phase labels for dataset diagnostics.
        marker = msg.strip()
        for prefix, label in (
            ('High approach:', 'high_approach'),
            ('Pre-grasp approach:', 'pregrasp'),
            ('PASS: non-contact approach', 'grasp_setup'),
            ('Grasp alignment', 'grasp_alignment'),
            ('Closing gripper gradually', 'close'),
            ('PASS: stable bilateral', 'lift'),
            ('Holding cube', 'lift_hold'),
            ('TRANSFER AND PLACEMENT TEST', 'transfer'),
            ('PASS: transfer above container', 'release_retreat'),
        ):
            if marker.startswith(prefix):
                phase = label
                break
    w = build_world()
    verify_interfaces(w,policy['arm_ck'],policy['contact_ck'])
    m, d = w['model'], w['data']
    qadr = w['qpos_adr']; aid = w['actuator_ids']
    arm_adr = qadr[:5]
    jids = w['joint_ids'][:5]
    low = np.maximum(w['lo'][:5], m.jnt_range[jids, 0]) + 1e-5
    high = np.minimum(w['hi'][:5], m.jnt_range[jids, 1]) - 1e-5
    site = m.site('gripperframe').id
    grip = m.body('gripper').id
    red = m.body('red_cube').id
    box = m.body('box').id
    robot_bodies = {m.body(n).id for n in ('base','shoulder','upper_arm','lower_arm','wrist','gripper','camera_mount','moving_jaw_so101_v1')}
    obstacle_bodies = {m.body(n).id for n in LAYOUT} | {box}
    table = m.geom('table').id
    scratch = mujoco.MjData(m)
    pose_offset = np.zeros(3)
    allow_red_jaws = False
    fixed_pad = m.geom('fixed_jaw_box4').id
    moving_pad = m.geom('moving_jaw_box2').id
    fixed_jaw = {i for i in range(m.ngeom) if (m.geom(i).name or '').startswith('fixed_jaw_')}
    moving_jaw = {i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == m.body('moving_jaw_so101_v1').id and (m.geom_contype[i] or m.geom_conaffinity[i])}
    # The fixed finger mesh is a collision mesh on the gripper body; allow it
    # only if it matches the reported geometry type and local position.
    for i in range(m.ngeom):
        if (int(m.geom_bodyid[i]) == grip and int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and (m.geom_contype[i] or m.geom_conaffinity[i])
            and np.linalg.norm(m.geom_pos[i]-[-0.0217,-0.00021,-0.05838])<0.001):
            fixed_jaw.add(i)
    observed_self = set()
    lift_monitor = None

    def pose(data):
        # The jaws extend along the gripper body's local -Z axis.
        # Pointing local +Z upward therefore points the jaws downward.
        R = data.xmat[grip].reshape(3,3)
        return data.site_xpos[site].copy() + R @ pose_offset, R[:,2].copy()

    def errors(data, target, axis=UP):
        p, z = pose(data)
        return float(np.linalg.norm(p-target)), float(np.degrees(np.arccos(np.clip(z @ axis,-1.,1.))))

    def solve_ik(target, axis, start):
        # Optimize only the scratch state; never teleport the live arm.
        scratch.qpos[:] = d.qpos
        scratch.qvel[:] = 0.
        scratch.ctrl[:] = d.ctrl
        def feature(q):
            scratch.qpos[arm_adr] = q
            mujoco.mj_forward(m, scratch)
            p,z = pose(scratch)
            return np.r_[p, 0.045*z]
        goal = np.r_[target, 0.045*axis]
        best = None
        rng = np.random.default_rng(18)
        seeds = [start.copy(), np.clip(np.deg2rad([0,-25,25,75,0]),low,high)]
        seeds += [np.clip(start + rng.normal(0,0.60,5),low,high) for _ in range(5)]
        for seed in seeds:
            q = np.clip(seed, low, high)
            for _ in range(160):
                f = feature(q); e = goal-f
                cost = float(e @ e)
                pe, ae = errors(scratch,target,axis)
                if best is None or cost < best[0]: best = (cost,q.copy())
                if pe <= 0.0015 and ae <= 2.5:
                    return q, pe, ae
                J = np.empty((6,5))
                for k in range(5):
                    pert = q.copy(); pert[k] = min(high[k],q[k]+1e-5)
                    if pert[k] == q[k]: pert[k] = max(low[k],q[k]-1e-5)
                    J[:,k] = (feature(pert)-f)/(pert[k]-q[k])
                gradient = J.T @ e
                # Freeze saturated joints only when the gradient points outside
                # their feasible range; the other joints can continue moving.
                free = ~(((q <= low+1e-6) & (gradient < 0)) | ((q >= high-1e-6) & (gradient > 0)))
                if not np.any(free): break
                Jf=J[:,free]
                dq=np.zeros(5)
                dq[free]=np.linalg.solve(Jf.T@Jf+0.002**2*np.eye(np.sum(free)),Jf.T@e)
                dq=np.clip(dq,-0.18,0.18)
                accepted=False
                # Fall back to projected gradient if the bounded GN step stalls.
                gradstep=gradient / max(np.linalg.norm(gradient),1e-12)*0.08
                for direction in (dq, gradstep):
                    for scale in (1.,0.5,0.25,0.1,0.03):
                        trial=np.clip(q+scale*direction,low,high)
                        r=goal-feature(trial)
                        if float(r@r) < cost-1e-13:
                            q=trial; accepted=True; break
                    if accepted: break
                if not accepted: break
        q=best[1]; feature(q)
        pe,ae=errors(scratch,target,axis)
        return q,pe,ae

    def choose_approach(target, start):
        # First try vertical. If needed tilt the tool's +Z axis toward
        # the base, so the jaws point outward/downward, as in the home pose.
        radial=target.copy(); radial[2]=0.
        radial/=max(np.linalg.norm(radial),1e-12)
        for tilt in (0.,10.,20.,30.,40.,45.):
            rad=np.deg2rad(tilt)
            axis=np.cos(rad)*UP-np.sin(rad)*radial
            q,pe,ae=solve_ik(target,axis,start)
            scratch.qpos[arm_adr]=q
            mujoco.mj_forward(m,scratch)
            _,vertical=errors(scratch,target)
            emit(f'Candidate tilt {tilt:.0f} deg: position error {pe*1000:.2f} mm; axis error {ae:.2f} deg; actual tilt {vertical:.2f} deg; wrist flex {np.rad2deg(q[3]):.2f} deg')
            if pe<=POS_TOL and ae<=ANGLE_TOL and vertical<=MAX_TILT:
                # Endpoint collision check before commanding the actual arm.
                bad=contacts(scratch)
                if bad:
                    emit(f'Candidate rejected: endpoint contacts {bad}')
                    continue
                return q,axis,tilt
        raise RuntimeError('No feasible non-contact approach candidate within position and orientation limits')

    def contacts(data=None):
        if data is None: data=d
        bad = set()
        for i in range(data.ncon):
            c=data.contact[i]; g1,g2=int(c.geom1),int(c.geom2)
            if g1<0 or g2<0 or c.dist>0: continue
            if int(m.geom_bodyid[g1]) in robot_bodies and int(m.geom_bodyid[g2]) in robot_bodies:
                if data is d:
                    observed_self.add((m.geom(g1).name or str(g1),m.geom(g2).name or str(g2)))
            for rg,og in ((g1,g2),(g2,g1)):
                if allow_red_jaws and int(m.geom_bodyid[og]) == red and rg in (fixed_jaw | moving_jaw):
                    continue
                if int(m.geom_bodyid[rg]) in robot_bodies and (og==table or int(m.geom_bodyid[og]) in obstacle_bodies):
                    bad.add((m.geom(rg).name or str(rg),m.geom(og).name or str(og)))
        return sorted(bad)

    def snapshot():
        return np.r_[d.qpos.copy(), d.qvel.copy()].astype(np.float32)

    def jaw_forces():
        fsum = np.zeros(2, dtype=np.float32)
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            g1,g2 = int(c.geom1),int(c.geom2)
            if min(g1,g2)<0:
                continue
            for rg,og in ((g1,g2),(g2,g1)):
                if int(m.geom_bodyid[og]) != red:
                    continue
                group = 0 if rg in fixed_jaw else 1 if rg in moving_jaw else -1
                if group >= 0:
                    f = np.zeros(6)
                    mujoco.mj_contactForce(m,d,k,f)
                    fsum[group] += max(0.,float(f[0]))
        return fsum

    grip_anchor = None
    relief_latched = False
    grip_phases = ('lift','lift_hold','transfer')
    def step_control(ctrl, viewer, arm_plan=None):
        nonlocal grip_anchor, relief_latched
        ctrl = np.asarray(ctrl, dtype=float).copy()
        active = phase in grip_phases
        if active:
            prev = d.ctrl[aid].copy()
            if grip_anchor is None: grip_anchor = float(prev[5])
            future = np.repeat(ctrl[None,:5], 5, axis=0) if arm_plan is None else np.asarray(arm_plan)
            if not np.allclose(future[0], ctrl[:5]): raise RuntimeError('Future plan first command mismatch')
            if np.max(np.abs(np.diff(np.vstack([prev[:5],future]),axis=0)))>np.deg2rad(.30001):
                raise RuntimeError('Arm command outside local 0.3 deg/step bound')
            f=jaw_forces(); local=d.xmat[grip].reshape(3,3).T@(d.xpos[red]-d.xpos[grip])
            start=time.perf_counter()
            # The conventional comparator is unchanged. Only model-based jaws
            # receive the measured-force supervisor. Never suppress an original guard.
            if policy['model'] is not None:
                if min(f)<=.05: raise RuntimeError('Learned selector: non-bilateral starting state; abstain')
                relief_latched = supervisor_active(relief_latched, f)
            if policy['model'] is not None and relief_latched:
                ctrl[5]=relief_command(prev[5],grip_anchor,w['lo'][5],w['hi'][5],f)
                policy['trace'].append(dict(episode=episode_id,method=policy['name'],phase=phase,time_s=float(d.time),choice=0,jaw_before_deg=float(np.rad2deg(prev[5])),jaw_command_deg=float(np.rad2deg(ctrl[5])),risk=None,force_fixed_N=float(f[0]),force_moving_N=float(f[1]),planning_ms=(time.perf_counter()-start)*1000))
                source='force-relief'
            elif policy.get('force_feedback',False):
                source='force-feedback'
                # Comparator: bounded proportional jaw feedback, not a trained model.
                # Lower jaw angle closes on this specific geometry (verified below).
                # A 0.6 N target is an engineering choice, not a hardware rating.
                jaw_lo=max(w['lo'][5],grip_anchor-np.deg2rad(2.))
                jaw_hi=min(w['hi'][5],grip_anchor+np.deg2rad(2.))
                delta=np.deg2rad(np.clip(0.5*(float(min(f))-.6),-.25,.25))
                ctrl[5]=np.clip(prev[5]+delta,jaw_lo,jaw_hi)
                policy['trace'].append(dict(episode=episode_id,method=policy['name'],phase=phase,time_s=float(d.time),choice=0,jaw_before_deg=float(np.rad2deg(prev[5])),jaw_command_deg=float(np.rad2deg(ctrl[5])),risk=None,force_fixed_N=float(f[0]),force_moving_N=float(f[1]),planning_ms=(time.perf_counter()-start)*1000))
            elif policy['model'] is not None:
                source='learned'
                if min(f)<=.05: raise RuntimeError('Learned selector: non-bilateral starting state; abstain')
                acts=np.repeat(prev[None,None,:],15,axis=0).reshape(3,5,6)
                acts[:,:,:5]=future[None,:,:]
                jaw_lo=max(w['lo'][5],grip_anchor-np.deg2rad(2.))
                jaw_hi=min(w['hi'][5],grip_anchor+np.deg2rad(2.))
                acts[:,:,5]=np.clip(prev[5]+np.arange(1,6)[None,:]*np.deg2rad(np.array([0,-.25,.25]))[:,None],jaw_lo,jaw_hi)
                chosen,_,risk,drift,peak,feasible=select(policy['model'],policy['threshold'],snapshot(),f,local,prev,acts.astype(np.float32))
                latency=(time.perf_counter()-start)*1000
                policy['trace'].append(dict(episode=episode_id,method=policy['name'],phase=phase,time_s=float(d.time),choice=int(chosen),jaw_before_deg=float(np.rad2deg(prev[5])),jaw_command_deg=float(np.rad2deg(acts[chosen,0,5])) if chosen>=0 else None,risk=float(risk[chosen]) if chosen>=0 else None,force_fixed_N=float(f[0]),force_moving_N=float(f[1]),planning_ms=latency))
                if chosen<0:
                    policy['trace'][-1].update(source='abstain',substep_peak_fixed_N=0.,substep_peak_moving_N=0.)
                    raise RuntimeError('Learned selector abstained: no predicted feasible jaw command')
                ctrl[5]=acts[chosen,0,5]
            else:
                source='fixed'
                ctrl[5]=grip_anchor
                policy['trace'].append(dict(episode=episode_id,method=policy['name'],phase=phase,time_s=float(d.time),choice=0,jaw_before_deg=float(np.rad2deg(prev[5])),jaw_command_deg=float(np.rad2deg(ctrl[5])),risk=None,force_fixed_N=float(f[0]),force_moving_N=float(f[1]),planning_ms=0.))

        if active:
            policy['trace'][-1].update(source=source,substep_peak_fixed_N=0.,substep_peak_moving_N=0.)
        before = snapshot()
        red_before = d.xpos[red].copy()
        t0 = float(d.time)
        d.ctrl[aid] = ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d)
            bad=contacts()
            if bad: raise RuntimeError(f'Unexpected robot/table or object contact: {bad}')
            if active:
                sf=jaw_forces()
                row=policy['trace'][-1]
                for key,val in zip(('substep_peak_fixed_N','substep_peak_moving_N'),sf):
                    row[key]=max(row[key],float(val))
                if observed_self or max(sf)>15.:
                    raise RuntimeError('Retention substep guard: self-contact or force above 15 N')
        # Only full 30 Hz control intervals are recorded. Partial intervals
        # stopped by a collision guard are excluded, and the episode is failed.
        after = snapshot()
        actual_action = d.ctrl[aid].copy().astype(np.float32)
        if not (np.isfinite(before).all() and np.isfinite(after).all() and np.isfinite(actual_action).all()):
            raise RuntimeError('Non-finite transition')
        if not np.isclose(float(d.time)-t0, 1/30, atol=1e-8):
            raise RuntimeError('Unexpected transition duration')
        rows.append((before, actual_action, after, red_before.astype(np.float32),
                     d.xpos[red].copy().astype(np.float32), jaw_forces(), t0, phase))
        if lift_monitor is not None:
            lift_monitor()
        if viewer is not None:
            viewer.sync()
            time.sleep(1/30)
            if not viewer.is_running(): raise RuntimeError('Viewer closed before test finished')

    def move(q, viewer):
        start=d.ctrl[aid].copy(); dest=start.copy(); dest[:5]=q
        # Smooth interpolation with bounded joint target rate (approx. 25 deg/s max).
        active=phase in grip_phases
        # Arm MPC is deliberately limited to non-contact moves.
        use_arm = phase in ('high_approach','pregrasp','grasp_alignment','release_retreat') and not allow_red_jaws
        speed=9. if active or use_arm else 25.
        steps=max(45,int(np.ceil(1.5*np.max(np.abs(dest-start))/np.deg2rad(speed)*30)))
        t=np.arange(1,steps+1)/steps; u=t*t*(3-2*t)
        commands=np.concatenate([start[None,:]+u[:,None]*(dest-start)[None,:],np.repeat(dest[None,:],24,axis=0)],axis=0)
        padded=np.concatenate([commands,np.repeat(dest[None,:],4,axis=0)],axis=0)
        for i, command in enumerate(commands):
            if use_arm:
                if min(jaw_forces())>.05 or max(jaw_forces())>.05:
                    raise RuntimeError('Unexpected jaw contact in non-contact arm MPC')
                tick=time.perf_counter(); prev=d.ctrl[aid].copy()
                qv=np.r_[d.qpos[arm_adr],d.qvel[w['dof_adr'][:5]]].astype(np.float32)
                refs=padded[i:i+5,:5]
                arm,idx,score,nvalid=choose_arm(policy['arm_model'],policy['arm_mode'],qv,prev[:5],refs,low,high)
                lat=(time.perf_counter()-tick)*1000
                command=command.copy(); command[:5]=arm
                step_control(command,viewer)
                actual_error=float(np.max(np.abs(np.rad2deg(d.qpos[arm_adr]-refs[0]))))
                policy['arm_trace'].append(dict(episode=episode_id,method=policy['name'],phase=phase,time_s=float(d.time),candidate=idx,valid_candidates=nvalid,score_deg=score,max_reference_joint_error_deg=actual_error,command_reference_max_deg=float(np.max(np.abs(np.rad2deg(arm-refs[0])))),planning_ms=lat))
                if actual_error>1.0 or observed_self: raise RuntimeError('Non-contact arm tracking corridor exceeded or self-contact')
            else:
                step_control(command,viewer,padded[i:i+5,:5] if active else None)

    def grasp(initial_red, viewer):
        nonlocal allow_red_jaws, lift_monitor
        # Measure pad separation from the actual geometry, not a guessed angle.
        # The reference point is defined in the rigid gripper frame using the
        # pad centres at a nominal gap. This is a candidate, not a calibrated TCP.
        scratch.qpos[:] = d.qpos
        scratch.qvel[:] = 0.
        scratch.ctrl[:] = d.ctrl
        gj = int(w['joint_ids'][5])
        gl = max(float(w['lo'][5]), float(m.jnt_range[gj,0])) + 1e-5
        gh = min(float(w['hi'][5]), float(m.jnt_range[gj,1])) - 1e-5
        def sample(angle):
            scratch.qpos[qadr[5]] = angle
            mujoco.mj_forward(m,scratch)
            R = scratch.xmat[grip].reshape(3,3)
            a = R.T @ (scratch.geom_xpos[fixed_pad]-scratch.site_xpos[site])
            b = R.T @ (scratch.geom_xpos[moving_pad]-scratch.site_xpos[site])
            return abs(float(b[0]-a[0])), (a+b)/2
        angles = np.linspace(gl,gh,441)
        gaps = np.array([sample(a)[0] for a in angles])
        # Select an opening on the same continuous branch as the current jaw.
        # SO-101's moving jaw is hinged; only horizontal pad separation is used
        # here. True grasp success is evaluated by physical contacts below.
        ref_idx = int(np.argmin(abs(gaps-0.034)))
        ref = float(angles[ref_idx]); gap, offset = sample(ref)
        if abs(gap-0.034)>0.003: raise RuntimeError('No suitable nominal pad separation found')
        direction = 1 if gaps[-1]>gaps[0] else -1
        open_candidates = [i for i in range(len(angles)) if (i-ref_idx)*direction>0 and gaps[i]>=0.045]
        if not open_candidates: raise RuntimeError('No measured opening of 45 mm on closing branch')
        open_idx = min(open_candidates,key=lambda i:abs(i-ref_idx))
        opened=float(angles[open_idx])
        closed=gl if direction>0 else gh
        if policy.get('force_feedback',False) and direction!=1: raise RuntimeError('Unexpected closing direction for force comparator')
        emit(f'Nominal pad-centre separation: {gap*1000:.2f} mm at {np.rad2deg(ref):.2f} deg')
        emit(f'Opening target: {np.rad2deg(opened):.2f} deg; projected separation {gaps[open_idx]*1000:.2f} mm')
        emit(f'Pinch reference offset from gripperframe (local metres): {np.round(offset,5)}')
        emit(f'Closing direction: toward {np.rad2deg(closed):.2f} deg')
        def jaw_move(target, speed=25.):
            ctrl=d.ctrl[aid].copy(); start=float(ctrl[5])
            count=max(1,int(np.ceil(abs(target-start)/np.deg2rad(speed)*30)))
            for i in range(1,count+1):
                ctrl[5]=start+(target-start)*i/count
                step_control(ctrl,viewer)
        jaw_move(opened)
        for _ in range(12): step_control(d.ctrl[aid].copy(),viewer)
        emit(f'Measured open angle: {np.rad2deg(d.qpos[qadr[5]]):.2f} deg')
        pose_offset[:] = offset
        # Reuse the validated vertical axis and descend in small Cartesian
        # waypoints. No relaxed orientation is permitted during grasp approach.
        for height in (0.045,0.025,0.010,0.0):
            target=initial_red+height*UP
            q,pe,ae=solve_ik(target,UP,d.qpos[arm_adr].copy())
            emit(f'Grasp alignment +{height*1000:.0f} mm: IK error {pe*1000:.2f} mm; tilt {ae:.2f} deg')
            if pe>0.002 or ae>3.: raise RuntimeError('Vertical grasp pose did not converge')
            # Final approach may make gentle intended jaw contact. All other
            # robot/table and robot/object contacts remain forbidden.
            allow_red_jaws = height == 0.
            bad=contacts(scratch)
            if bad: raise RuntimeError(f'Grasp endpoint contacts: {bad}')
            move(q,viewer)
            pe,ae=errors(d,target,UP)
            shift=float(np.linalg.norm(d.xpos[red]-initial_red))
            emit(f'Actual alignment error {pe*1000:.2f} mm; tilt {ae:.2f} deg; cube displacement {shift*1000:.2f} mm')
            if pe>0.003 or ae>5. or shift>0.003: raise RuntimeError('Grasp alignment acceptance not met')
        allow_red_jaws=True
        def forces():
            f=mujoco_contact_forces()
            return f
        def mujoco_contact_forces():
            sums=[0.,0.]; names=set()
            for i in range(d.ncon):
                c=d.contact[i]
                if c.efc_address<0: continue
                g1,g2=int(c.geom1),int(c.geom2)
                if g1<0 or g2<0: continue
                for rg,og in ((g1,g2),(g2,g1)):
                    if int(m.geom_bodyid[og])!=red: continue
                    group=0 if rg in fixed_jaw else 1 if rg in moving_jaw else -1
                    if group<0: continue
                    v=np.zeros(6); mujoco.mj_contactForce(m,d,i,v)
                    sums[group]+=max(0.,float(v[0]))
                    if v[0]>0.01: names.add(m.geom(rg).name or str(rg))
            return sums,names
        emit('Closing gripper gradually; lifting only after verified bilateral contact.')
        ctrl=d.ctrl[aid].copy()
        start=float(ctrl[5]); delta=abs(closed-start)
        n=max(1,int(np.ceil(delta/np.deg2rad(12.)*30)))
        stable=0
        for i in range(1,n+1):
            ctrl[5]=start+(closed-start)*i/n
            step_control(ctrl,viewer)
            (ff,mf),names=forces()
            shift=float(np.linalg.norm(d.xpos[red]-initial_red))
            if shift>0.008: raise RuntimeError(f'Cube displaced {shift*1000:.2f} mm during closing')
            if max(ff,mf)>15.: raise RuntimeError('Jaw normal-force monitoring threshold exceeded (15 N)')
            if min(ff,mf)>0.05:
                # Stop increasing closure at bilateral contact; hold the target.
                stable=0
                for _ in range(30):
                    step_control(ctrl,viewer)
                    (ff,mf),names=forces()
                    shift=float(np.linalg.norm(d.xpos[red]-initial_red))
                    if shift>0.008 or max(ff,mf)>15.: raise RuntimeError('Cube displacement or force threshold exceeded during hold')
                    stable=stable+1 if min(ff,mf)>0.05 else 0
                if stable>=15: break
        (ff,mf),names=forces()
        emit(f'Final gripper command: {np.rad2deg(ctrl[5]):.2f} deg; actual: {np.rad2deg(d.qpos[qadr[5]]):.2f} deg')
        emit(f'Fixed jaw normal contact force: {ff:.4f} N; moving jaw: {mf:.4f} N')
        emit(f'Contact geoms: {sorted(names)}')
        emit(f'Consecutive bilateral contact samples: {stable} (30 Hz)')
        emit(f'Red cube displacement: {np.linalg.norm(d.xpos[red]-initial_red)*1000:.2f} mm')
        emit(f'Detected penetrating robot self-contact pairs (enabled collision pairs only): {sorted(observed_self)}')
        if stable<15: raise RuntimeError('Stable bilateral jaw contact not established')
        emit('PASS: stable bilateral jaw contact on tabletop. Starting lift validation.')
        # Do not change the validated gripper command or friction parameters.
        # Lift the rigid gripper reference, with cube motion governed by physics.
        if observed_self:
            raise RuntimeError('Enabled robot self-contact detected before lift')
        cube_geoms = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == red and int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_BOX)]
        if len(cube_geoms) != 1:
            raise RuntimeError('Expected exactly one box geometry for red cube')
        cg = cube_geoms[0]
        start_cube = d.xpos[red].copy()
        start_tip = pose(d)[0].copy()
        def cube_local():
            R = d.xmat[grip].reshape(3,3)
            return R.T @ (d.xpos[red] - d.xpos[grip])
        reference_local = cube_local()
        def clearance():
            R = d.geom_xmat[cg].reshape(3,3)
            table_R = d.geom_xmat[table].reshape(3,3)
            # This test layout uses a horizontal table with world +Z normal.
            if abs(table_R[2,2] - 1.) > 1e-5:
                raise RuntimeError('Table is not horizontal as expected')
            top = d.geom_xpos[table,2] + m.geom_size[table,2]
            return float(d.geom_xpos[cg,2] - np.abs(R[2,:]) @ m.geom_size[cg] - top)
        def supported_by_table():
            for k in range(d.ncon):
                c = d.contact[k]
                if {int(c.geom1),int(c.geom2)} != {cg,table}: continue
                if c.efc_address >= 0:
                    f = np.zeros(6); mujoco.mj_contactForce(m,d,k,f)
                    if f[0] > 0.01: return True
                if c.dist <= 0: return True
            return False
        lost = 0; max_slip = 0.; min_force = np.array([np.inf,np.inf]); max_force = np.zeros(2)
        samples = 0; holding = False; hold_samples = 0; min_hold_clearance = np.inf
        def monitor():
            nonlocal lost,max_slip,min_force,max_force,samples,hold_samples,min_hold_clearance
            ff,mf = forces()[0]
            f = np.array([ff,mf]); min_force=np.minimum(min_force,f); max_force=np.maximum(max_force,f)
            samples += 1
            slip=float(np.linalg.norm(cube_local()-reference_local)); max_slip=max(max_slip,slip)
            lost=lost+1 if min(ff,mf)<=0.05 else 0
            if observed_self: raise RuntimeError('Enabled robot self-contact detected during lift')
            if lost>=5: raise RuntimeError('Bilateral jaw contact lost for five consecutive control samples')
            if slip>0.005: raise RuntimeError(f'Cube slipped {slip*1000:.2f} mm relative to gripper')
            if max(ff,mf)>15.: raise RuntimeError('Jaw normal-force monitoring threshold exceeded (15 N)')
            if holding:
                gap=clearance(); min_hold_clearance=min(min_hold_clearance,gap)
                if gap<0.040 or supported_by_table(): raise RuntimeError('Cube not clear of tabletop during hold')
                if min(ff,mf)<=0.05: raise RuntimeError('Bilateral contact lost during final hold')
                hold_samples+=1
        lift_monitor = monitor
        emit(f'Lift start cube position (m): {np.round(start_cube,5)}')
        try:
            for height in (0.010,0.025,0.050):
                target=start_tip+height*UP
                q,pe,ae=solve_ik(target,UP,d.qpos[arm_adr].copy())
                emit(f'Lift target +{height*1000:.0f} mm: IK error {pe*1000:.2f} mm; tilt {ae:.2f} deg')
                if pe>0.002 or ae>3.: raise RuntimeError('Lift IK tolerance not met')
                bad=contacts(scratch)
                if bad: raise RuntimeError(f'Lift endpoint contacts: {bad}')
                move(q,viewer)
                pe,ae=errors(d,target,UP)
                rise=float(d.xpos[red,2]-start_cube[2]); gap=clearance()
                ff,mf=forces()[0]
                emit(f'Measured tip error {pe*1000:.2f} mm; tilt {ae:.2f} deg; cube rise {rise*1000:.2f} mm; table clearance {gap*1000:.2f} mm; jaw forces {ff:.4f}, {mf:.4f} N')
                if pe>0.003 or ae>5.: raise RuntimeError('Measured lift pose outside tolerance')
                if rise<height-0.005 or min(ff,mf)<=0.05: raise RuntimeError('Cube did not follow gripper at waypoint')
            holding=True
            emit('Holding cube for 1.0 simulated second.')
            for _ in range(30): step_control(d.ctrl[aid].copy(),viewer)
            rise=float(d.xpos[red,2]-start_cube[2])
            emit(f'Final cube rise: {rise*1000:.2f} mm')
            emit(f'Minimum clearance during hold: {min_hold_clearance*1000:.2f} mm')
            emit(f'Continuous bilateral hold samples: {hold_samples} (30 Hz)')
            if rise<0.045 or hold_samples!=30: raise RuntimeError('Final lift or retention criterion not met')
            emit('PASS: physical 50 mm lift and one-second retention validated. Transfer and placement not yet validated.')
        finally:
            lift_monitor=None
            emit(f'Lift samples monitored: {samples}')
            emit(f'Maximum cube slip relative to gripper: {max_slip*1000:.2f} mm')
            if samples:
                emit(f'Jaw normal-force range during lift (N), fixed: {min_force[0]:.4f} to {max_force[0]:.4f}; moving: {min_force[1]:.4f} to {max_force[1]:.4f}')

        # Continue from the validated lift, preserving grip target and physics.
        emit('\nTRANSFER AND PLACEMENT TEST')
        box_geoms = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == box
                     and int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_BOX)]
        if len(box_geoms) != 5:
            raise RuntimeError('Expected container floor and four walls')
        floor_geom = min(box_geoms, key=lambda i: float(m.geom_size[i,2]))
        walls = [i for i in box_geoms if i != floor_geom]
        rim = max(float(d.geom_xpos[i,2] + np.abs(d.geom_xmat[i].reshape(3,3)[2]) @ m.geom_size[i]) for i in walls)
        box_R = d.xmat[box].reshape(3,3).copy()
        box_origin = d.xpos[box].copy()
        if not np.allclose(box_R, np.eye(3), atol=1e-5):
            raise RuntimeError('Expected axis-aligned container for this test')
        inner = np.full(2,np.inf)
        for i in walls:
            p = box_R.T @ (d.geom_xpos[i]-box_origin)
            axis = int(np.argmax(np.abs(p[:2])))
            extent = np.abs((box_R.T @ d.geom_xmat[i].reshape(3,3))[axis]) @ m.geom_size[i]
            inner[axis] = min(inner[axis], abs(p[axis])-extent)
        if not np.all(np.isfinite(inner)) or np.min(inner)<=0:
            raise RuntimeError('Invalid container interior geometry')
        emit(f'Container centre (m): {np.round(box_origin,5)}; inner half-widths (mm): {np.round(inner*1000,2)}; rim height (mm): {rim*1000:.2f}')
        transfer_start = pose(d)[0].copy()
        # Use measured cube/tool offset to aim the cube, not just the TCP.
        shift_xy = box_origin[:2] - d.xpos[red,:2]
        transfer_min_clearance = np.inf
        transfer_max_slip = 0.
        transfer_count = 0
        def transfer_monitor():
            nonlocal transfer_min_clearance, transfer_max_slip, transfer_count
            transfer_count += 1
            ff,mf = forces()[0]
            slip = float(np.linalg.norm(cube_local()-reference_local))
            transfer_max_slip=max(transfer_max_slip,slip)
            R = d.geom_xmat[cg].reshape(3,3)
            bottom = float(d.geom_xpos[cg,2] - np.abs(R[2]) @ m.geom_size[cg])
            transfer_min_clearance=min(transfer_min_clearance,bottom-rim)
            if min(ff,mf)<=0.05 or max(ff,mf)>15.:
                raise RuntimeError('Jaw force outside retention threshold during transfer')
            if slip>0.005: raise RuntimeError('Cube slipped more than 5 mm during transfer')
            if bottom-rim<0.005: raise RuntimeError('Cube clearance above container rim below 5 mm')
            if observed_self: raise RuntimeError('Enabled penetrating robot self-contact during transfer')
            for k in range(d.ncon):
                c=d.contact[k]; g1,g2=int(c.geom1),int(c.geom2)
                if cg in (g1,g2) and (g1 in box_geoms or g2 in box_geoms) and c.dist<=0:
                    raise RuntimeError('Cube contacted container during transfer')
        lift_monitor=transfer_monitor
        try:
            for fraction in np.linspace(0.125,1.,8):
                target=transfer_start.copy(); target[:2]+=fraction*shift_xy
                q,pe,ae=solve_ik(target,UP,d.qpos[arm_adr].copy())
                emit(f'Transfer {fraction*100:.1f}%: IK error {pe*1000:.2f} mm; tilt {ae:.2f} deg')
                if pe>0.002 or ae>3.: raise RuntimeError('Transfer IK tolerance not met')
                bad=contacts(scratch)
                if bad: raise RuntimeError(f'Transfer endpoint contacts: {bad}')
                move(q,viewer)
                pe,ae=errors(d,target,UP)
                emit(f'Measured tip error {pe*1000:.2f} mm; tilt {ae:.2f} deg; cube centre {np.round(d.xpos[red],5)}')
                if pe>0.003 or ae>5.: raise RuntimeError('Measured transfer pose outside tolerance')
            for _ in range(15): step_control(d.ctrl[aid].copy(),viewer)
        finally:
            lift_monitor=None
            emit(f'Transfer samples: {transfer_count}; minimum cube clearance over rim: {transfer_min_clearance*1000:.2f} mm; maximum slip: {transfer_max_slip*1000:.2f} mm')
        xyerr=float(np.linalg.norm(d.xpos[red,:2]-box_origin[:2]))
        emit(f'Cube horizontal centre error before release: {xyerr*1000:.2f} mm')
        if xyerr>0.008: raise RuntimeError('Cube not centred above container')
        emit('PASS: transfer above container completed. Opening jaws and allowing gravity to place cube.')
        # Open without changing the arm target. The cube is never attached to the arm.
        jaw_move(opened, speed=12.)
        for _ in range(60): step_control(d.ctrl[aid].copy(),viewer)
        def placement_metrics():
            centre=box_R.T @ (d.geom_xpos[cg]-box_origin)
            R=box_R.T @ d.geom_xmat[cg].reshape(3,3)
            extent=np.abs(R) @ m.geom_size[cg]
            margin=inner-np.abs(centre[:2])-extent[:2]
            floor_top=float(d.geom_xpos[floor_geom,2]+m.geom_size[floor_geom,2])
            bottom=float(d.geom_xpos[cg,2]-extent[2])
            top=float(d.geom_xpos[cg,2]+extent[2])
            supported=False
            for k in range(d.ncon):
                c=d.contact[k]
                if {int(c.geom1),int(c.geom2)}=={cg,floor_geom} and c.efc_address>=0:
                    f=np.zeros(6); mujoco.mj_contactForce(m,d,k,f)
                    supported |= bool(f[0]>0.01)
            j=int(m.body_jntadr[red]); v=int(m.jnt_dofadr[j]); speed=float(np.linalg.norm(d.qvel[v:v+3])); angular=float(np.linalg.norm(d.qvel[v+3:v+6]))
            jaw_contact=any(cg in (int(d.contact[k].geom1),int(d.contact[k].geom2)) and
                ((int(d.contact[k].geom1) in fixed_jaw|moving_jaw) or (int(d.contact[k].geom2) in fixed_jaw|moving_jaw))
                and d.contact[k].dist<=0 for k in range(d.ncon))
            ok=bool(np.min(margin)>=0.002 and abs(bottom-floor_top)<=0.002 and top<=rim+0.002 and supported and speed<=0.005 and angular<=0.1 and not jaw_contact)
            return ok,margin,bottom-floor_top,supported,speed,angular,jaw_contact
        ok,*metrics=placement_metrics()
        if not ok: raise RuntimeError(f'Initial placement checks failed: {metrics}')
        # Withdraw straight upward in small increments, checking all monitored robot contacts.
        allow_red_jaws=False
        retreat_start=pose(d)[0].copy()
        for dz in (0.01,0.02,0.03):
            target=retreat_start+dz*UP
            q,axis,tilt=choose_approach(target,d.qpos[arm_adr].copy())
            move(q,viewer)
            pe,ae=errors(d,target,axis)
            if pe>POS_TOL or ae>ANGLE_TOL: raise RuntimeError('Retreat measured pose outside tolerance')
        stable=0
        for _ in range(30):
            step_control(d.ctrl[aid].copy(),viewer)
            ok,*metrics=placement_metrics()
            stable=stable+1 if ok else 0
        ok,margin,gap,supported,speed,angular,jaw_contact=placement_metrics()
        emit(f'Final cube centre (m): {np.round(d.xpos[red],5)}')
        emit(f'Interior wall clearance X/Y (mm): {np.round(margin*1000,2)}')
        emit(f'Cube bottom relative to container floor (mm): {gap*1000:.3f}; floor support: {supported}')
        emit(f'Final linear speed: {speed*1000:.3f} mm/s; angular speed: {angular:.4f} rad/s; jaw contact: {jaw_contact}')
        emit(f'Consecutive stable placement samples after retreat: {stable} (30 Hz)')
        if not ok or stable!=30 or observed_self: raise RuntimeError('Final placement or enabled self-contact check failed')
        emit('PASS: complete physical pick, lift, transfer, release and stable placement after retreat validated for this trial.')

    def run(viewer):
        # Let objects settle without moving the robot's home targets.
        for _ in range(30): step_control(d.ctrl[aid].copy(),viewer)
        emit('SETTLED OBJECT POSITIONS (metres)')
        for name in (*LAYOUT,'box'):
            emit(f'{name}: {np.round(d.xpos[m.body(name).id],5)}')
        pts=np.array([d.xpos[m.body(n).id].copy() for n in LAYOUT])
        separation=min(np.linalg.norm(pts[i,:2]-pts[j,:2]) for i in range(4) for j in range(i))
        emit(f'Minimum horizontal cube separation: {separation*1000:.1f} mm')
        if separation<0.043: raise RuntimeError('Cubes too close for this test layout')
        initial_red=d.xpos[red].copy()
        emit(f'Home gripperframe: {np.round(pose(d)[0],5)}')
        # Two non-contact waypoints above the red cube. No closing/lifting yet.
        for label,height in [('High approach',0.100),('Pre-grasp approach',0.060)]:
            target=initial_red + np.array([0.,0.,height])
            emit(f'\n{label}: target={np.round(target,5)}')
            q,axis,tilt=choose_approach(target,d.qpos[arm_adr].copy())
            emit(f'Selected planned tilt: {tilt:.1f} deg')
            emit(f'IK joint targets (deg): {np.round(np.rad2deg(q),2)}')
            move(q,viewer)
            pe,ae=errors(d,target,axis)
            _,vertical=errors(d,target)
            emit(f'Actual gripperframe: {np.round(pose(d)[0],5)}')
            emit(f'Measured position error: {pe*1000:.2f} mm; axis error: {ae:.2f} deg; tilt from vertical: {vertical:.2f} deg')
            if pe>POS_TOL or ae>ANGLE_TOL or vertical>MAX_TILT: raise RuntimeError('Measured approach tolerance not met')
            shift=np.linalg.norm(d.xpos[red]-initial_red)
            emit(f'Red cube displacement at waypoint: {shift*1000:.2f} mm')
            if shift>0.003: raise RuntimeError('Red cube moved unexpectedly')
        emit('PASS: non-contact approach completed. Starting grasp setup.')
        grasp(initial_red, viewer)


    success = False
    error = ''
    viewer=None
    try:
        reset_test_scene(w)
        if policy.get('visual',False): viewer=mujoco.viewer.launch_passive(m,d)
        run(viewer)
        success = True
        if viewer is not None:
            until=time.perf_counter()+2.0
            while viewer.is_running() and time.perf_counter()<until:
                viewer.sync(); time.sleep(.03)
    except Exception as exc:
        error = str(exc)
        emit(f'FAIL: {exc}')
    finally:
        if viewer is not None: viewer.close()
        emit(f'Detected robot self-contact pairs (enabled collision pairs only): {sorted(observed_self)}')
        report_path.write_text('\n'.join(log)+'\n', encoding='utf-8')

    meta = {
        'episode_id': int(episode_id), 'success': success, 'failure_reason': error,
        'red_initial_xyz_m': list(LAYOUT['red_cube']), 'transitions': len(rows),
        'grasp_ok': any(x.startswith('PASS: stable bilateral') for x in log),
        'lift_ok': any(x.startswith('PASS: physical 50 mm') for x in log),
        'transfer_ok': any(x.startswith('PASS: transfer above') for x in log),
    }
    spec = {
        'nq': int(m.nq), 'nv': int(m.nv), 'state_dim': int(m.nq+m.nv),
        'action_names': [str(m.actuator(int(i)).name) for i in aid],
        'action_low_rad': w['lo'].tolist(), 'action_high_rad': w['hi'].tolist(),
        'state_layout': 'MuJoCo qpos followed by qvel, model joint order; raw SI units/radians; free-joint quaternions wxyz',
        'joint_order': [{'name': str(m.joint(i).name), 'type': int(m.jnt_type[i]),
                         'qpos_address': int(m.jnt_qposadr[i]), 'qvel_address': int(m.jnt_dofadr[i])}
                        for i in range(m.njnt)],
        'action_units': 'absolute actuator position targets, radians (including gripper)',
        'dt_seconds': 1/30, 'substeps': int(w['substeps']),
        'force_columns': ['fixed_jaw_normal_N', 'moving_jaw_normal_N'],
        'terminal_note': 'last recorded full interval per episode; not necessarily successful; no partial collision-aborted intervals recorded',
    }
    if not rows:
        return None, meta, spec
    states, actions, next_states, red_xyz, next_red_xyz, forces, ts, phases = zip(*rows)
    n = len(rows)
    terminal = np.zeros(n, dtype=bool); terminal[-1] = True
    batch = dict(states=np.stack(states), actions=np.stack(actions), next_states=np.stack(next_states),
                 red_xyz=np.stack(red_xyz), next_red_xyz=np.stack(next_red_xyz),
                 next_jaw_forces=np.stack(forces), time_s=np.asarray(ts, dtype=np.float64),
                 phase=np.asarray(phases), episode_id=np.full(n, episode_id, dtype=np.int32),
                 step_id=np.arange(n, dtype=np.int32), episode_success=np.full(n, success, dtype=bool),
                 terminal=terminal)
    return batch, meta, spec



def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episodes',type=int,default=12)
    ap.add_argument('--seed',type=int,default=2039)
    ap.add_argument('--output',default='data/hybrid_force_supervised_2039')
    ap.add_argument('--method',choices=('all','hybrid','target-copy','force-feedback'),default='all')
    ap.add_argument('--visual',action='store_true')
    args=ap.parse_args()
    if not 1<=args.episodes<=50: ap.error('episodes must be 1..50')
    if args.visual and (args.episodes!=1 or args.method=='all'): ap.error('Visual mode requires --episodes 1 and a single --method')
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parent
    ck,contact=load(root/'checkpoints/contact_world_model_v4_1/contact_world_model.pt')
    arm_ck=torch.load(root/'checkpoints/action_world_model_v3/arm_world_model.pt',map_location='cpu',weights_only=True)
    if ck.get('revision')!='v4_1' or not ck.get('calibration_feasible') or not np.isclose(ck['risk_threshold'],.08): raise RuntimeError('Expected frozen calibrated V4.1')
    if arm_ck['version']!='v3_arm_specialist' or arm_ck['joint_names']!=NAMES: raise RuntimeError('Wrong V3 checkpoint')
    if args.seed in ck['prior_seeds'] or args.seed in (2037,2038): raise RuntimeError('Use a new seed')
    arm=ArmDynamics(arm_ck['input_mean'],arm_ck['input_std']); arm.load_state_dict(arm_ck['model_state']); arm.eval()
    # Validate both checkpoint interfaces before creating results.
    verify_interfaces(build_world(),arm_ck,ck)
    out=root/args.output; out.mkdir(parents=True,exist_ok=False)
    methods={'hybrid':('V3',contact,False),'target-copy':('target-copy',contact,False),'force-feedback':('V3',None,True)}
    if args.method!='all': methods={args.method:methods[args.method]}
    rng=np.random.default_rng(args.seed); original=LAYOUT['red_cube']; results=[]; trace=[]; arm_trace=[]
    try:
        for ep in range(args.episodes):
            off=np.zeros(2) if ep==0 else rng.uniform(-.008,.008,2)
            LAYOUT['red_cube']=(original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            for name,(mode,model,force) in methods.items():
                policy=dict(name=name,model=model,threshold=float(ck['risk_threshold']),trace=[],arm_trace=[],arm_model=arm,arm_mode=mode,force_feedback=force,arm_ck=arm_ck,contact_ck=ck,visual=args.visual)
                _,meta,_=collect_episode(ep,out/f'episode_{ep:03d}_{name}.txt',policy)
                trace.extend(policy['trace']); arm_trace.extend(policy['arm_trace']); meta['method']=name
                meta['abstentions']=sum(r['choice']<0 for r in policy['trace'])+int('non-bilateral starting state' in meta['failure_reason'])
                meta['retention_decisions']=len(policy['trace']); meta['arm_decisions']=len(policy['arm_trace'])
                meta['learned_jaw_decisions']=sum(r['source']=='learned' for r in policy['trace'])
                meta['force_relief_decisions']=sum(r['source']=='force-relief' for r in policy['trace'])
                meta['retention_peak_N']=max([max(r['substep_peak_fixed_N'],r['substep_peak_moving_N']) for r in policy['trace']],default=0.)
                results.append(meta)
                print(f'Episode {ep:02d} {name}: {"PASS" if meta["success"] else "FAIL"} | {meta["failure_reason"]}',flush=True)
    finally: LAYOUT['red_cube']=original
    lines=['SO-101 FORCE-SUPERVISED HYBRID V3 / V4.1 LIVE PICK-AND-PLACE',f'Seed {args.seed}; {args.episodes} paired layouts including nominal 0; methods {list(methods)}.',
        'V3 or target-copy selects five-step non-contact arm commands around orientation-aware IK reference paths, 25 candidates, 0.6 deg maximum command step, 0.4 deg command corridor. Abort if actual reference joint error exceeds 1 deg.',
        'V3 used only for non-contact approach/alignment/retreat moves. Final contact approach, grasp acquisition, loaded arm IK and intentional release remain programmed.',
        'V4.1 selects jaw commands during lift, hold and transfer; 3 candidates, 0.25 deg jaw step, +/-2 deg anchor range, same 0.3 deg loaded arm step bound, original 15 N guard.',
        'Both learned-jaw methods use measured-force relief at >=1.2 N on either jaw; latched until both <=0.8 N. Relief only opens, bounded 0.25 deg/step and original +/-2 deg anchor. Thresholds are provisional simulation settings, chosen after inspecting seed 2039 failures.',
        'Comparator target-copy uses the same arm candidates and supervised V4.1 jaw. Force-feedback uses V3 arm and the original bounded proportional grip feedback (0.6 N target, gain 0.5 deg/N per step).',
        'Seed 2039 is a development replay, not independent. A fresh seed is required after tuning. Learned decisions and overrides are counted separately.',
        'No physics candidate rollout for selection or model updates. Original physical acceptance checks retained. Abstention aborts; not a validated safe stop. Only enabled contact pairs monitored.',
        'Planning times exclude physics and rendering. This is phase-based hybrid control, not learned contact-loaded arm or first-grasp acquisition.']
    for r in results:
        lines.append(f'{r["episode_id"]:02d} {r["method"]}: {"PASS" if r["success"] else "FAIL"} | grasp={r["grasp_ok"]} lift={r["lift_ok"]} transfer={r["transfer_ok"]} | arm decisions={r["arm_decisions"]} jaw decisions={r["retention_decisions"]} abstentions={r["abstentions"]} | {r["failure_reason"]}')
    stats={}
    for name in methods:
        rr=[r for r in results if r['method']==name]; a=[r for r in rr if r['episode_id']!=0]; n=len(a); good=sum(r['success'] for r in a); nominal=rr[0]['success']
        ar=[r for r in arm_trace if r['method']==name]; jr=[r for r in trace if r['method']==name]
        def latency(rows):
            v=[r['planning_ms'] for r in rows]; return f'{np.mean(v):.3f}/{np.percentile(v,95):.3f}' if v else 'n/a'
        lines.append(f'{name}: nominal={nominal}; randomized grasp/lift/transfer/place={sum(r["grasp_ok"] for r in a)}/{sum(r["lift_ok"] for r in a)}/{sum(r["transfer_ok"] for r in a)}/{good} of {n}; arm/jaw decisions={len(ar)}/{len(jr)}; max measured arm reference error deg={max([r["max_reference_joint_error_deg"] for r in ar],default=float("nan")):.4f}; arm mean/p95 ms={latency(ar)}; jaw mean/p95 ms={latency(jr)}; abstentions={sum(r["abstentions"] for r in rr)}')
        lines.append(f'  learned jaw decisions={sum(r["learned_jaw_decisions"] for r in rr)}; force-relief decisions={sum(r["force_relief_decisions"] for r in rr)}; max measured retention substep force={max(r["retention_peak_N"] for r in rr):.4f} N')
        for r in rr:
            lines.append(f'  episode {r["episode_id"]:02d}: learned={r["learned_jaw_decisions"]}; relief={r["force_relief_decisions"]}; peak={r["retention_peak_N"]:.4f} N')
        stats[name]=(good,n,nominal)
    if 'hybrid' in stats:
        good,n,nominal=stats['hybrid']
        h=[r for r in results if r['method']=='hybrid' and r['success']]
        gates={'nominal_pass':nominal,'at_least_10_random_layouts':n>=10,'random_success_ge_80pct':n>0 and good/n>=.8,'both_models_used_in_every_success':bool(h) and all(r['arm_decisions']>0 and r['learned_jaw_decisions']>0 for r in h)}
        if 'target-copy' in stats: gates['no_more_than_one_fewer_success_than_target_copy']=good>=stats['target-copy'][0]-1
        gates['all_hybrid_retention_peaks_within_original_guard']=all(r['retention_peak_N']<=15. for r in results if r['method']=='hybrid')
        lines+=['PROVISIONAL HYBRID GATE']+[f'{k}: {"PASS" if v else "REVIEW"}' for k,v in gates.items()]+[f'Overall: {"PASS" if all(gates.values()) and args.method=="all" else "REVIEW (partial benchmark or failed criteria)"}']
    (out/'hybrid_mpc_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('\n'.join(lines))
    (out/'episode_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for filename,rows in [('arm_mpc_trace.csv',arm_trace),('jaw_mpc_trace.csv',trace)]:
        if rows:
            with (out/filename).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

if __name__=='__main__': main()
