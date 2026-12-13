from pathlib import Path
import numpy as np
import mujoco

from common import build_world

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "so101_transitions.npz"
OUT.parent.mkdir(parents=True, exist_ok=True)

world = build_world()
model = world["model"]
data = world["data"]
actuator_ids = world["actuator_ids"]
lo, hi = world["lo"], world["hi"]
to_ctrl = world["to_ctrl"]
reset = world["reset"]
get_state = world["get_state"]
home = world["home"]
substeps = world["substeps"]

rng = np.random.default_rng(42)

states = []
actions = []
next_states = []

episodes = 12
steps_per_episode = 250
hold_steps = 10

print(f"Collecting {episodes * steps_per_episode} transitions on CPU...")
for episode in range(episodes):
    reset()
    target = home.copy()

    for step in range(steps_per_episode):
        # Change the target every 10 control frames to produce smooth-ish motion.
        if step % hold_steps == 0:
            delta = rng.uniform(
                low=np.array([-20, -15, -20, -25, -25, -25], dtype=float),
                high=np.array([20, 15, 20, 25, 25, 25], dtype=float),
            )
            target = home + delta
            target[5] = rng.uniform(5.0, 65.0)  # gripper opening, 0..100

        ctrl = to_ctrl(target)
        action_norm = (2.0 * (ctrl - lo) / (hi - lo) - 1.0).astype(np.float32)

        state = get_state()
        data.ctrl[actuator_ids] = ctrl
        mujoco.mj_step(model, data, nstep=substeps)
        next_state = get_state()

        states.append(state)
        actions.append(action_norm)
        next_states.append(next_state)

    print(f"Episode {episode + 1}/{episodes} complete")

np.savez_compressed(
    OUT,
    states=np.asarray(states, dtype=np.float32),
    actions=np.asarray(actions, dtype=np.float32),
    next_states=np.asarray(next_states, dtype=np.float32),
)
print(f"Saved dataset: {OUT}")
print(f"Transitions: {len(states)}")
print(f"State dimension: {states[0].shape[0]}")
print(f"Action dimension: {actions[0].shape[0]}")
