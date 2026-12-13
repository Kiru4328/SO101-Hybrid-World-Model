

https://github.com/user-attachments/assets/74c2d38f-1c4e-4854-ad96-7b04f9833db0



https://github.com/user-attachments/assets/c0de97a3-97e3-4f2b-8e85-48be90762681



# SO-101 Hybrid Numerical World Model for Physical AI

A CPU-based robotics research project combining learned numerical dynamics, model predictive control (MPC), and live MuJoCo simulation to pick up a red cube and place it in a container. This is a physics-based simulation, not video generation or a vision-language-action model.

## Architecture

```mermaid
flowchart TD
    A[Task sequencer and IK reference] --> B[V3 arm dynamics MPC]
    A --> C[V4.1 contact dynamics MPC]
    A --> D[Programmed acquisition, loaded arm motion and release]
    B --> E[MuJoCo SO-101 physics]
    C --> E
    D --> E
    E --> F[Measured numerical state and jaw forces]
    F --> B
    F --> C
```

- **V3:** 5,834 parameters; non-contact arm dynamics and action selection.
- **V4.1:** 33,095 parameters; predicts contact forces, bilateral contact, relative cube position and contact-loss score over five steps.
- **Simulation:** 210 Hz physics, 30 Hz simulated control; five-step predictive horizon (~167 ms).
- **Hybrid control:** First grasp acquisition, orientation-aware IK, loaded arm movement and release use programmed control. The learned arm model is restricted to non-contact movement.

## Tested environment

Windows 11, Python 3.12, MuJoCo 3.3.7, CPU PyTorch; Intel Core i5-1135G7, 16 GB RAM, NVIDIA MX350 2 GB. No GPU training or cloud compute is required for the demonstrated configuration.

## Installation (Windows CMD)

Clone this repository and open its directory. With Python 3.12 installed:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python download_assets.py
```

The asset downloader obtains the upstream SO-101 scene at a pinned Hugging Face revision. The two trained checkpoints required for the demonstrations are:

```text
checkpoints/action_world_model_v3/arm_world_model.pt
checkpoints/contact_world_model_v4_1/contact_world_model.pt
```

If these are not included, obtain them from the repository owner or reproduce the training pipeline. Raw datasets and generated outputs are excluded from version control.

## Live demonstrations

**Mode 1 — original learned arm and contact MPC**

```cmd
python run_hybrid_mpc_v3_v4_1.py --episodes 1 --method hybrid --visual --output data/github_demo_hybrid
```

**Mode 2 — learned arm MPC and conventional adaptive force feedback**

```cmd
python run_hybrid_force_supervised.py --episodes 1 --seed 2040 --method force-feedback --visual --output data/github_demo_feedback
```

Use a new output directory on repeat runs. Mode 2 selects the conventional feedback comparator, not the unsuccessful force-supervised learned jaw method.

## Measured results

Frozen V4.1 prediction validation (seed 2037; 20 randomized source episodes, 4,055 completed branches; 106 rejected branches excluded):

| Metric | Result |
|---|---:|
| Bilateral contact balanced accuracy | 98.33% |
| Contact-loss recall | 98.05% |
| Contact-loss precision | 87.80% |
| Five-step fixed/moving jaw force MAE | 0.0592 / 0.0701 N |
| Five-step relative cube position error | 1.0053 mm |

Integrated task results (nominal trials excluded):

| Seed | Method | Successful randomized trials |
|---|---|---:|
| 2038 | Programmed arm + fixed jaw | 1/11 |
| 2038 | Programmed arm + V4.1 | 11/11 |
| 2039 | V3 + V4.1 | 9/11 |
| 2039 | Target-copy arm + V4.1 | 9/11 |
| 2039 | V3 + adaptive force feedback | 11/11 |
| 2040 | V3 + force-supervised V4.1 | 0/20 |
| 2040 | V3 + adaptive force feedback | 19/20 |

Seed 2039 hybrid mean planning latency was 2.215 ms (arm) and 1.064 ms (jaw), excluding physics and rendering. The force-supervised learned controller is a failed experimental variant, retained for research transparency. These tests use different layout sets/configurations across seeds; only within-seed comparisons are paired. Branches are correlated within episodes. No superiority over conventional adaptive force feedback is established.

## Limitations

- Numerical simulator state inputs, not camera or language inputs.
- No learned first-grasp acquisition or learned contact-loaded arm dynamics.
- Simulation only; no physical robot validation or safety guarantee.
- Sampled force predictions can miss higher-frequency contact peaks. The 15 N abort guard is a simulation setting, not a hardware safety rating.
- Results apply to the tested cube, scene and perturbation range, not arbitrary objects or environments.

## Upstream assets and attribution

The simulation reuses [LeRobot SO-101 tabletop MuJoCo assets](https://huggingface.co/lerobot/so101-tabletop-mujoco) at revision `4684f500b94d07194f2c860314c4e27cb9349e8c`. See the upstream project for asset licensing and attribution. Downloaded assets are not redistributed here. Review ownership and licenses before publishing code or checkpoints.
