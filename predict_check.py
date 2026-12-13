from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "so101_transitions.npz"
CKPT = ROOT / "checkpoints" / "so101_state_world_model.pt"

torch.set_num_threads(4)
checkpoint = torch.load(CKPT, map_location="cpu", weights_only=True)

state_dim = checkpoint["state_dim"]
action_dim = checkpoint["action_dim"]
hidden_dim = checkpoint["hidden_dim"]

model = nn.Sequential(
    nn.Linear(state_dim + action_dim, hidden_dim),
    nn.SiLU(),
    nn.Linear(hidden_dim, hidden_dim),
    nn.SiLU(),
    nn.Linear(hidden_dim, state_dim),
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

data = np.load(DATA)
states = data["states"]
actions = data["actions"]
next_states = data["next_states"]

x = np.concatenate([states, actions], axis=1)
x_mean = checkpoint["x_mean"].numpy()
x_std = checkpoint["x_std"].numpy()
y_mean = checkpoint["y_mean"].numpy()
y_std = checkpoint["y_std"].numpy()

# Use the exact held-out split saved by train_world_model.py.
sample_ids = checkpoint["val_indices"].numpy()[:100]
x_norm = torch.from_numpy(((x[sample_ids] - x_mean) / x_std).astype(np.float32))

with torch.no_grad():
    pred_delta_norm = model(x_norm).numpy()

pred_delta = pred_delta_norm * y_std + y_mean
pred_next = states[sample_ids] + pred_delta
rmse = float(np.sqrt(np.mean((pred_next - next_states[sample_ids]) ** 2)))

print(f"One-step held-out state RMSE (mixed state units): {rmse:.6f}")
print("This checks one-step dynamics prediction only; it does not prove pick-and-place competence.")
