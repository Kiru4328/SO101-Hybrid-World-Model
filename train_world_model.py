from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "so101_transitions.npz"
OUT = ROOT / "checkpoints" / "so101_state_world_model.pt"
OUT.parent.mkdir(parents=True, exist_ok=True)

if not DATA.is_file():
    raise FileNotFoundError("Run python collect_data.py first.")

torch.set_num_threads(4)
torch.manual_seed(42)

loaded = np.load(DATA)
states = loaded["states"]
actions = loaded["actions"]
next_states = loaded["next_states"]

# Learn state deltas: s(t+1) - s(t), conditioned on current state and action.
x = np.concatenate([states, actions], axis=1).astype(np.float32)
y = (next_states - states).astype(np.float32)

rng = np.random.default_rng(42)
indices = rng.permutation(len(x))
split = max(1, int(0.9 * len(indices)))
train_idx, val_idx = indices[:split], indices[split:]

x_mean = x[train_idx].mean(axis=0)
x_std = x[train_idx].std(axis=0) + 1e-6
y_mean = y[train_idx].mean(axis=0)
y_std = y[train_idx].std(axis=0) + 1e-6

x_train = torch.from_numpy((x[train_idx] - x_mean) / x_std)
y_train = torch.from_numpy((y[train_idx] - y_mean) / y_std)
x_val = torch.from_numpy((x[val_idx] - x_mean) / x_std) if len(val_idx) else None
y_val = torch.from_numpy((y[val_idx] - y_mean) / y_std) if len(val_idx) else None

state_dim = states.shape[1]
action_dim = actions.shape[1]
input_dim = state_dim + action_dim
hidden_dim = 128

model = nn.Sequential(
    nn.Linear(input_dim, hidden_dim),
    nn.SiLU(),
    nn.Linear(hidden_dim, hidden_dim),
    nn.SiLU(),
    nn.Linear(hidden_dim, state_dim),
).cpu()

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = nn.MSELoss()

epochs = 100
batch_size = 128

print(f"Training small CPU World Model: {len(train_idx)} train / {len(val_idx)} validation")
for epoch in range(1, epochs + 1):
    permutation = torch.randperm(len(x_train))
    model.train()
    for start in range(0, len(permutation), batch_size):
        ids = permutation[start : start + batch_size]
        prediction = model(x_train[ids])
        loss = loss_fn(prediction, y_train[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if epoch == 1 or epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            if x_val is not None and len(x_val):
                val_loss = loss_fn(model(x_val), y_val).item()
                print(f"Epoch {epoch:03d}/{epochs} | normalized validation MSE: {val_loss:.6f}")
            else:
                print(f"Epoch {epoch:03d}/{epochs} complete")

checkpoint = {
    "model_state_dict": model.state_dict(),
    "x_mean": torch.tensor(x_mean, dtype=torch.float32),
    "x_std": torch.tensor(x_std, dtype=torch.float32),
    "y_mean": torch.tensor(y_mean, dtype=torch.float32),
    "y_std": torch.tensor(y_std, dtype=torch.float32),
    "state_dim": int(state_dim),
    "action_dim": int(action_dim),
    "hidden_dim": int(hidden_dim),
    "val_indices": torch.tensor(val_idx, dtype=torch.int64),
    "description": "State-only one-step SO-101 MuJoCo dynamics model; not a task policy.",
}
torch.save(checkpoint, OUT)
print(f"Saved trained World Model: {OUT}")
