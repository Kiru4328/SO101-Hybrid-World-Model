"""SO-101 single-actuator movement test (simulation only)."""
import time
import numpy as np
import mujoco
import mujoco.viewer
from common import build_world


def main():
    w = build_world()
    w['reset']()
    model, data = w['model'], w['data']
    ids, qadr = w['actuator_ids'], w['qpos_adr']
    lo, hi = w['lo'], w['hi']
    home = data.ctrl[ids].copy()
    names = w['joint_names']
    substeps = w['substeps']
    fps = 30
    steps_per_joint = 120
    print('Testing one actuator at a time; close viewer to stop.', flush=True)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Allow the robot to settle at its initial targets.
        for _ in range(fps):
            if not viewer.is_running():
                return
            tick = time.perf_counter()
            with viewer.lock():
                data.ctrl[ids] = home
                mujoco.mj_step(model, data, nstep=substeps)
            viewer.sync()
            time.sleep(max(0, 1/fps - (time.perf_counter()-tick)))
        for i, name in enumerate(names):
            if not viewer.is_running():
                return
            with viewer.lock():
                initial = float(data.qpos[qadr[i]])
            up, down = hi[i]-home[i], home[i]-lo[i]
            direction = 1 if up >= down else -1
            room = max(up, down)
            # Small arm movements (up to 10 degrees); modest gripper travel.
            amplitude = min(np.deg2rad(10), 0.8*room) if i < 5 else min(0.25*(hi[i]-lo[i]), 0.8*room)
            peak = 0.0
            print(f'\nTesting {i+1}/{len(names)}: {name}', flush=True)
            for step in range(steps_per_joint+1):
                if not viewer.is_running():
                    return
                tick = time.perf_counter()
                fraction = np.sin(np.pi*step/steps_per_joint)**2
                target = home.copy()
                target[i] += direction*amplitude*fraction
                with viewer.lock():
                    data.ctrl[ids] = np.clip(target, lo, hi)
                    mujoco.mj_step(model, data, nstep=substeps)
                    actual = float(data.qpos[qadr[i]])
                peak = max(peak, abs(actual-initial))
                viewer.sync()
                time.sleep(max(0, 1/fps - (time.perf_counter()-tick)))
            print(f'Commanded peak change: {np.rad2deg(amplitude):.2f} deg; measured max change: {np.rad2deg(peak):.2f} deg', flush=True)
        print('\nAll six control sequences finished. Close the viewer to exit.', flush=True)
        while viewer.is_running():
            tick = time.perf_counter()
            with viewer.lock():
                data.ctrl[ids] = home
                mujoco.mj_step(model, data, nstep=substeps)
            viewer.sync()
            time.sleep(max(0, 1/fps - (time.perf_counter()-tick)))


if __name__ == '__main__':
    main()
