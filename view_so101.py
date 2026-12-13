import time
import numpy as np
import mujoco
import mujoco.viewer

from common import build_world

world = build_world()
model = world["model"]
data = world["data"]
actuator_ids = world["actuator_ids"]
to_ctrl = world["to_ctrl"]
home = world["home"]
substeps = world["substeps"]

world["reset"]()
print("SO-101 MuJoCo scene loaded.")
print("A small shoulder-pan movement will run. Close the viewer to exit.")

start = time.perf_counter()
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        tick = time.perf_counter()

        target = home.copy()
        elapsed = time.perf_counter() - start
        target[0] = 12.0 * np.sin(0.7 * elapsed)  # small shoulder-pan motion

        data.ctrl[actuator_ids] = to_ctrl(target)
        mujoco.mj_step(model, data, nstep=substeps)
        viewer.sync()

        remaining = (1.0 / 30.0) - (time.perf_counter() - tick)
        if remaining > 0:
            time.sleep(remaining)

print("Viewer closed.")
