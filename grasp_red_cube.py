"""Phase 8B: approach, geometric jaw alignment and physical grasp test.
Place beside the existing common.py. No additional dependencies or model edits.
No welds, object teleportation during movement, or lifting. Test actual jaw contacts.
"""
from pathlib import Path
import time
import numpy as np
import mujoco
import mujoco.viewer
from common import build_world

REPORT = Path(__file__).resolve().with_name('grasp_report.txt')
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


def main():
    log = []
    def emit(message):
        log.append(str(message)); print(message, flush=True)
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

    def step_control(ctrl, viewer):
        d.ctrl[aid] = ctrl
        for _ in range(w['substeps']):
            mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d)
            bad=contacts()
            if bad: raise RuntimeError(f'Unexpected robot/table or object contact: {bad}')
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
        nonlocal allow_red_jaws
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
        emit('Closing gripper gradually; no lifting in this test.')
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
        emit('PASS: stable bilateral jaw contact on tabletop. Lift retention and complete pick-and-place not validated.')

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


    reset_test_scene(w)
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--headless',action='store_true'); args=p.parse_args()
    try:
        if args.headless: run(None)
        else:
            with mujoco.viewer.launch_passive(m,d) as viewer:
                viewer.cam.lookat[:]=[0.20,0.025,0.10]; viewer.cam.distance=0.85
                viewer.cam.azimuth=135; viewer.cam.elevation=-30
                viewer.sync()
                try: run(viewer)
                except Exception as exc: emit(f'FAIL: {exc}')
                REPORT.write_text('\n'.join(log)+'\n',encoding='utf-8')
                print('Close the viewer to exit. Final state held for inspection.',flush=True)
                while viewer.is_running(): viewer.sync(); time.sleep(0.05)
    except Exception as exc: emit(f'FAIL: {exc}')
    finally:
        emit(f'Detected robot self-contact pairs (enabled collision pairs only): {sorted(observed_self)}')
        REPORT.write_text('\n'.join(log)+'\n',encoding='utf-8')
        print(f'Report saved to: {REPORT}',flush=True)

if __name__=='__main__': main()
