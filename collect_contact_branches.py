"""Phase 19A: contact-aware branching from validated manipulation trajectories.
Independent scratch physics branches; original live controller unchanged.
"""
from pathlib import Path
import argparse
import json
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


def collect_episode(episode_id, report_path, collector):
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

    def step_control(ctrl, viewer):
        before = snapshot()
        red_before = d.xpos[red].copy()
        t0 = float(d.time)
        d.ctrl[aid] = ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d)
            bad=contacts()
            if bad: raise RuntimeError(f'Unexpected robot/table or object contact: {bad}')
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
        collector.capture(w, phase, episode_id, fixed_jaw, moving_jaw, allow_red_jaws, robot_bodies, obstacle_bodies, table, red, grip)
        if lift_monitor is not None:
            lift_monitor()
        if viewer is not None:
            viewer.sync()
            time.sleep(1/30)
            if not viewer.is_running(): raise RuntimeError('Viewer closed before test finished')

    def move(q, viewer):
        start=d.ctrl[aid].copy(); dest=start.copy(); dest[:5]=q
        # Smooth interpolation with bounded joint target rate (approx. 25 deg/s max).
        steps=max(45,int(np.ceil(1.5*np.max(np.abs(dest-start))/np.deg2rad(25)*30)))
        for i in range(1,steps+1):
            t=i/steps; u=t*t*(3-2*t)
            step_control(start+u*(dest-start),viewer)
        for _ in range(24): step_control(dest,viewer)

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
    try:
        reset_test_scene(w)
        run(None)
        success = True
    except Exception as exc:
        error = str(exc)
        emit(f'FAIL: {exc}')
    finally:
        emit(f'Detected robot self-contact pairs (enabled collision pairs only): {sorted(observed_self)}')
        report_path.write_text('\n'.join(log)+'\n', encoding='utf-8')

    meta = {
        'episode_id': int(episode_id), 'success': success, 'failure_reason': error,
        'red_initial_xyz_m': list(LAYOUT['red_cube']), 'transitions': len(rows),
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


H = 5
SCHEDULE = {'close': (1,12,24,40,55,70), 'lift': (1,30,70,120,180),
            'lift_hold': (1,15), 'transfer': (1,100,250,400,550),
            'release_retreat': (1,10,25,50,100)}


def branch_sequences(ctrl, lo, hi):
    ramps = [('hold', np.zeros(6))]
    for amount in (0.1,0.25,0.4):
        for sign in (-1,1):
            r=np.zeros(6); r[5]=sign*amount; ramps.append((f'jaw_{sign:+d}_{amount}',r))
    for j in range(4):
        for sign in (-1,1):
            r=np.zeros(6); r[j]=sign*0.3; ramps.append((f'arm{j+1}_{sign:+d}',r))
    for arm_sign in (-1,1):
        for jaw_sign in (-1,1):
            r=np.zeros(6); r[1]=arm_sign*0.3; r[5]=jaw_sign*0.25
            ramps.append((f'mixed_{arm_sign:+d}_{jaw_sign:+d}',r))
    return [(name,np.clip(ctrl+np.arange(1,H+1)[:,None]*np.deg2rad(r),lo,hi)) for name,r in ramps]


class ContactBranches:
    def __init__(self):
        self.rows=[]; self.rejected=[]; self.groups=[]; self.counts={}; self.episode=None

    def capture(self, w, phase, episode, fixed, moving, allow, robot, objects, table, red, grip):
        if episode!=self.episode:
            self.episode=episode; self.counts={}
        self.counts[phase]=self.counts.get(phase,0)+1
        k=self.counts[phase]
        if k not in SCHEDULE.get(phase,()) or not allow: return
        m,d=w['model'],w['data']; aid=w['actuator_ids']; flag=mujoco.mjtState.mjSTATE_INTEGRATION
        def save(dat):
            x=np.empty(mujoco.mj_stateSize(m,flag)); mujoco.mj_getState(m,dat,x,flag); return x
        initial=save(d); base=d.ctrl[aid].copy(); branch=mujoco.MjData(m)
        def observe(dat):
            state=np.r_[dat.qpos,dat.qvel].astype(np.float32)
            force=np.zeros(2,dtype=np.float32)
            for i in range(dat.ncon):
                c=dat.contact[i]; a,b=int(c.geom1),int(c.geom2)
                if min(a,b)<0 or c.efc_address<0: continue
                for rg,og in ((a,b),(b,a)):
                    if int(m.geom_bodyid[og])!=red: continue
                    j=0 if rg in fixed else 1 if rg in moving else -1
                    if j>=0:
                        f=np.zeros(6); mujoco.mj_contactForce(m,dat,i,f); force[j]+=max(0.,f[0])
            local=dat.xmat[grip].reshape(3,3).T@(dat.xpos[red]-dat.xpos[grip])
            return state,force,local.astype(np.float32),dat.xpos[red].copy().astype(np.float32)
        def collision(dat):
            for i in range(dat.ncon):
                c=dat.contact[i]; a,b=int(c.geom1),int(c.geom2)
                if min(a,b)<0 or c.dist>0: continue
                for rg,og in ((a,b),(b,a)):
                    if allow and int(m.geom_bodyid[og])==red and rg in (fixed|moving): continue
                    if int(m.geom_bodyid[rg]) in robot and (og==table or int(m.geom_bodyid[og]) in (robot|objects)):
                        return f'{m.geom(rg).name or rg}/{m.geom(og).name or og}'
            return ''
        group=len(self.groups); s0,f0,l0,p0=observe(d)
        self.groups.append(dict(group=group,episode=episode,phase=phase,phase_step=k,time_s=float(d.time),initial_force_N=f0.tolist()))
        for label, commands in branch_sequences(base,w['lo'],w['hi']):
            mujoco.mj_resetData(m,branch); mujoco.mj_setState(m,branch,initial,flag)
            mujoco.mj_forward(m,branch); mujoco.mj_setState(m,branch,initial,flag)
            reason=''; steps=[]; prev=base.copy()
            if not np.array_equal(save(branch),initial): raise RuntimeError('Branch restore mismatch')
            for command in commands:
                s,f,l,p=observe(branch); t=float(branch.time); branch.ctrl[aid]=command
                for _ in range(w['substeps']):
                    mujoco.mj_step(m,branch); mujoco.mj_forward(m,branch)
                    reason=collision(branch)
                    if reason: reason='unintended contact: '+reason; break
                    bs,bf,bl,bp=observe(branch)
                    if not all(np.isfinite(a).all() for a in (bs,bf,bl,bp)):
                        reason='nonfinite observation'; break
                    if max(bf)>15.: reason='jaw force above 15 N'; break
                if reason: break
                sn,fn,ln,pn=observe(branch)
                if not np.isclose(branch.time-t,1/30,atol=1e-8): reason='unexpected step duration'; break
                steps.append(dict(states=s,actions=command.astype(np.float32),previous_actions=prev.astype(np.float32),next_states=sn,
                    jaw_forces=f,next_jaw_forces=fn,cube_local=l,next_cube_local=ln,red_xyz=p,next_red_xyz=pn))
                prev=command.copy()
            if reason or len(steps)!=H:
                self.rejected.append(dict(group=group,episode=episode,phase=phase,label=label,reason=reason,complete_steps=len(steps)))
                continue
            entry={key:np.stack([x[key] for x in steps]) for key in steps[0]}
            entry.update(group_id=group,episode_id=episode,phase=phase,label=label)
            self.rows.append(entry)
        if not np.array_equal(save(d),initial): raise RuntimeError('Live controller state modified during branching')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=12); p.add_argument('--seed',type=int,default=2034)
    p.add_argument('--output',default='data/contact_branches_2034'); args=p.parse_args()
    if not 1<=args.episodes<=100: p.error('episodes must be 1 to 100')
    out=Path(__file__).resolve().parent/args.output
    if out.exists(): p.error(f'Output exists: {out}; choose a new --output')
    out.mkdir(parents=True); rng=np.random.default_rng(args.seed); collector=ContactBranches(); original=LAYOUT['red_cube']; metas=[]; spec=None
    try:
        for ep in range(args.episodes):
            off=np.zeros(2) if ep==0 else rng.uniform(-.008,.008,2)
            LAYOUT['red_cube']=(original[0]+float(off[0]),original[1]+float(off[1]),original[2])
            batch,meta,spec_ep=collect_episode(ep,out/f'episode_{ep:03d}.txt',collector)
            if spec is not None and spec!=spec_ep: raise RuntimeError('Interface changed')
            spec=spec_ep; metas.append(meta)
            print(f'Episode {ep+1}/{args.episodes}: controller {"PASS" if meta["success"] else "FAIL"}; branch groups {len(collector.groups)}, completed {len(collector.rows)}, rejected {len(collector.rejected)}',flush=True)
            if not meta['success']: print('  '+meta['failure_reason'],flush=True)
            if ep==0 and not meta['success']: print('Nominal baseline failed; stopping.',flush=True); break
    finally:
        LAYOUT['red_cube']=original
    lines=['SO-101 CONTACT BRANCH DATASET',f'Seed: {args.seed}',f'Controller episodes attempted: {len(metas)}/{args.episodes}; successful: {sum(x["success"] for x in metas)}',f'Starting-state groups: {len(collector.groups)}',f'Planned candidates per group: 19; horizon: {H}; frequency: 30 Hz',f'Complete branches: {len(collector.rows)}; rejected: {len(collector.rejected)}',f'Complete transitions: {len(collector.rows)*H}']
    split={}
    if collector.rows:
        arrays={k:np.stack([r[k] for r in collector.rows]) for k in collector.rows[0]}
        np.savez_compressed(out/'contact_branches.npz',**arrays)
        numeric=('states','actions','previous_actions','next_states','jaw_forces','next_jaw_forces','cube_local','next_cube_local','red_xyz','next_red_xyz')
        finite=all(np.isfinite(arrays[k]).all() for k in numeric)
        consecutive=all(np.array_equal(arrays[a][:,1:],arrays[b][:,:-1]) for a,b in [('states','next_states'),('jaw_forces','next_jaw_forces'),('cube_local','next_cube_local'),('previous_actions','actions')])
        initial_same=True
        for g in np.unique(arrays['group_id']):
            sel=arrays['group_id']==g
            initial_same &= all(np.all(arrays[k][sel,0]==arrays[k][sel,0][0]) for k in ('states','jaw_forces','cube_local','previous_actions'))
        f=arrays['next_jaw_forces']; before=arrays['jaw_forces']; bilateral=np.min(f,axis=-1)>.05; start_bilateral=np.min(before[:,0],axis=-1)>.05
        lost=start_bilateral & ~bilateral.all(axis=1); acquired=~start_bilateral & bilateral.any(axis=1)
        drift=np.linalg.norm(arrays['next_cube_local']-arrays['cube_local'][:,0:1],axis=-1)*1000
        lines += [f'State shape: {arrays["states"].shape}; action shape: {arrays["actions"].shape}',f'All numeric values finite: {finite}; consecutive transitions: {consecutive}; identical observed branch initial states: {initial_same}',f'After-step bilateral samples: {int(bilateral.sum())}/{bilateral.size}',f'Branches starting bilateral: {int(start_bilateral.sum())}; with any later loss: {int(lost.sum())}; initially not bilateral with acquisition: {int(acquired.sum())}',f'After-step force ranges N fixed/moving: {f[:,:,0].min():.4f}..{f[:,:,0].max():.4f} / {f[:,:,1].min():.4f}..{f[:,:,1].max():.4f}',f'Branches starting bilateral with >5 mm relative centre change: {int((start_bilateral & (drift.max(axis=1)>5)).sum())}','Relative centre change is a geometric measurement, not always physical slip (especially release).','Phase coverage:']
        for phase in SCHEDULE:
            mask=arrays['phase']==phase
            lines.append(f'  {phase}: groups={sum(g["phase"]==phase for g in collector.groups)}, branches={int(mask.sum())}, bilateral samples={int(bilateral[mask].sum())}, loss branches={int(lost[mask].sum())}, acquisition branches={int(acquired[mask].sum())}')
        # Keep all branches and snapshots from the same original controller episode together.
        eps=np.unique(arrays['episode_id']); eps=np.random.default_rng(args.seed+1).permutation(eps)
        if len(eps)>=3:
            nv=max(1,len(eps)//6); nt=max(1,len(eps)//6)
            split={'train':sorted(map(int,eps[:len(eps)-nv-nt])),'validation':sorted(map(int,eps[len(eps)-nv-nt:len(eps)-nt])),'test':sorted(map(int,eps[-nt:]))}
            for name,ids in split.items():
                mask=np.isin(arrays['episode_id'],ids); lines.append(f'{name}: episodes={ids}; branches={int(mask.sum())}; bilateral-start losses={int(lost[mask].sum())}; acquisitions={int(acquired[mask].sum())}')
        else: lines.append('Too few independent source episodes for three-way split.')
        lines.append(f'Hold branches: {int((arrays["label"]=="hold").sum())}')
    else: lines.append('No complete branches; investigate controller logs.')
    lines += ['Rejected branches excluded from training arrays; see metadata for reasons. Force guard is a simulation threshold, not hardware rating.','No learned contact model, MPC or physical hardware evaluated in this phase.']
    (out/'metadata.json').write_text(json.dumps(dict(seed=args.seed,interface=spec,episodes=metas,groups=collector.groups,rejected=collector.rejected,split=split,horizon=H,force_threshold_N=.05),indent=2),encoding='utf-8')
    summary='\n'.join(lines)+'\n'; (out/'contact_branch_report.txt').write_text(summary,encoding='utf-8'); print(summary,flush=True)

if __name__=='__main__': main()
