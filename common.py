from pathlib import Path
import sys
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent
ENV_DIR = ROOT / "assets" / "so101-tabletop-mujoco"

if not (ENV_DIR / "env.py").is_file():
    raise FileNotFoundError(
        f"Missing {ENV_DIR / 'env.py'}. Run: python download_assets.py"
    )

# Import the official LeRobot environment module so we reuse its exact
# SO-101 MJCF assembly function, joint names, home pose and scene assets.
sys.path.insert(0, str(ENV_DIR))
import env as so101_env  # noqa: E402


def build_world():
    model = so101_env.build_model(ENV_DIR / so101_env.SCENE_FILE, ENV_DIR)
    data = mujoco.MjData(model)

    joint_ids = np.array(
        [model.joint(name).id for name in so101_env.JOINTS], dtype=int
    )
    actuator_ids = np.array(
        [model.actuator(name).id for name in so101_env.JOINTS], dtype=int
    )
    qpos_adr = model.jnt_qposadr[joint_ids].copy()
    dof_adr = model.jnt_dofadr[joint_ids].copy()
    lo, hi = model.actuator_ctrlrange[actuator_ids].T.copy()

    if np.any(hi <= lo):
        raise RuntimeError("One or more SO-101 actuators have invalid control ranges.")

    body_names = (*so101_env.CUBE_BODIES, so101_env.BOX_BODY)
    body_ids = np.array(
        [model.body(name).id for name in body_names], dtype=int
    )

    # The LeRobot environment runs at 30 control steps per second.
    fps = 30
    substeps = max(1, round(1.0 / (fps * model.opt.timestep)))
    model.opt.timestep = 1.0 / (fps * substeps)

    def to_ctrl(values):
        """LeRobot convention: five arm joints in degrees, gripper 0..100."""
        values = np.asarray(values, dtype=np.float64)
        ctrl = np.deg2rad(values)
        ctrl[5] = lo[5] + values[5] / 100.0 * (hi[5] - lo[5])
        return np.clip(ctrl, lo, hi)

    def reset():
        mujoco.mj_resetData(model, data)
        home = np.asarray(so101_env.HOME, dtype=np.float64)
        ctrl = to_ctrl(home)
        data.qpos[qpos_adr] = ctrl
        data.ctrl[actuator_ids] = ctrl
        mujoco.mj_forward(model, data)

    def get_state():
        # State-only representation: no camera frames or generated video.
        robot_q = data.qpos[qpos_adr].copy()
        robot_qd = data.qvel[dof_adr].copy()
        object_pos = data.xpos[body_ids].reshape(-1).copy()
        object_quat = data.xquat[body_ids].reshape(-1).copy()
        object_spatial_velocity = data.cvel[body_ids].reshape(-1).copy()
        return np.concatenate(
            [robot_q, robot_qd, object_pos, object_quat, object_spatial_velocity]
        ).astype(np.float32)

    return {
        "model": model,
        "data": data,
        "joint_ids": joint_ids,
        "actuator_ids": actuator_ids,
        "qpos_adr": qpos_adr,
        "dof_adr": dof_adr,
        "body_ids": body_ids,
        "lo": lo,
        "hi": hi,
        "substeps": substeps,
        "to_ctrl": to_ctrl,
        "reset": reset,
        "get_state": get_state,
        "home": np.asarray(so101_env.HOME, dtype=np.float64),
        "joint_names": so101_env.JOINTS,
        "body_names": body_names,
    }
