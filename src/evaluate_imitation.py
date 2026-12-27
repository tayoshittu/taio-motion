from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from imitation_model import BehaviorCloningPolicy

from imitation_env import (
    DT,
    ACTION_SCALE,
    generate_scenarios,
    expert_controller,
    get_features,
    rollout
)


ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load model

model = BehaviorCloningPolicy().to(DEVICE)

model.load_state_dict(
    torch.load(
        ROOT / "models" / "imitation_policy.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# Learned control policy

@torch.no_grad()
def learned_controller(states, goals):

    features = get_features(states, goals)

    features = torch.from_numpy(
        features
    ).to(DEVICE)

    actions = model(features).cpu().numpy()

    actions = actions * ACTION_SCALE

    return np.clip(
        actions,
        [-3.0, -2.5],
        [2.0, 2.5]
    ).astype(np.float32)


# Generate 100 unseen driving scenarios

initial_states, goals = generate_scenarios(
    100, seed=999
)


# Open-loop evaluation on expert observations

expert_states, expert_actions = rollout(
    initial_states,
    goals,
    expert_controller
)

features = get_features(
    expert_states[:, :-1],
    goals[:, None, :]
)

with torch.no_grad():

    predicted_actions = model(
        torch.from_numpy(features).to(DEVICE)
    ).cpu().numpy() * ACTION_SCALE

predicted_actions = np.clip(
    predicted_actions,
    [-3.0, -2.5],
    [2.0, 2.5]
)

rmse = np.sqrt(
    ((predicted_actions - expert_actions) ** 2)
    .mean(axis=(0, 1))
)

print("\nOPEN-LOOP ACTION EVALUATION")

print(
    f"Longitudinal acceleration RMSE: "
    f"{rmse[0]:.4f} m/s²"
)

print(
    f"Lateral acceleration RMSE: "
    f"{rmse[1]:.4f} m/s²"
)


# Closed-loop metrics

def report(name, trajectories, goals):

    final = trajectories[:, -1]

    lane_error = np.abs(
        final[:, 1] - goals[:, 0]
    )

    speed_error = np.abs(
        final[:, 2] - goals[:, 1]
    )

    lateral_velocity = np.abs(final[:, 3])

    success = (
        (lane_error < 0.25)
        & (speed_error < 0.5)
        & (lateral_velocity < 0.25)
    )

    print(f"\n{name}")

    print(
        f"Mean final lane error: "
        f"{lane_error.mean():.4f} m"
    )

    print(
        f"Mean final speed error: "
        f"{speed_error.mean():.4f} m/s"
    )

    print(
        f"Goal achievement rate: "
        f"{success.mean():.2%}"
    )


# Normal closed-loop simulation

learned_states, _ = rollout(
    initial_states,
    goals,
    learned_controller
)

report(
    "EXPERT POLICY — NORMAL",
    expert_states,
    goals
)

report(
    "LEARNED POLICY — NORMAL",
    learned_states,
    goals
)


# Disturbance recovery experiment

expert_disturbed, _ = rollout(
    initial_states,
    goals,
    expert_controller,
    perturb=True
)

learned_disturbed, _ = rollout(
    initial_states,
    goals,
    learned_controller,
    perturb=True
)

report(
    "EXPERT POLICY — DISTURBANCE",
    expert_disturbed,
    goals
)

report(
    "LEARNED POLICY — DISTURBANCE",
    learned_disturbed,
    goals
)


# Visualize an example lane-change scenario

i = np.where(goals[:, 0] == 3.5)[0][0]

time = np.arange(
    expert_states.shape[1]
) * DT

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)

experiments = [
    (
        expert_states,
        learned_states,
        "Normal Driving"
    ),
    (
        expert_disturbed,
        learned_disturbed,
        "Disturbance Recovery"
    )
]

for row, (expert, learned, title) in enumerate(experiments):

    ax = axes[row, 0]

    ax.plot(
        time,
        expert[i, :, 1],
        label="Expert",
        color="green"
    )

    ax.plot(
        time,
        learned[i, :, 1],
        label="Learned Policy",
        color="blue",
        linestyle="--"
    )

    ax.axhline(
        goals[i, 0],
        color="gray",
        linestyle=":",
        label="Target Lane"
    )

    if row == 1:

        ax.axvline(
            2.0,
            color="red",
            linestyle=":",
            label="Disturbance"
        )

    ax.set_title(f"{title}: Lateral Position")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lateral position (m)")
    ax.grid(alpha=0.3)
    ax.legend()


    ax = axes[row, 1]

    ax.plot(
        time,
        expert[i, :, 2],
        color="green",
        label="Expert"
    )

    ax.plot(
        time,
        learned[i, :, 2],
        color="blue",
        linestyle="--",
        label="Learned Policy"
    )

    ax.axhline(
        goals[i, 1],
        color="gray",
        linestyle=":",
        label="Target Speed"
    )

    ax.set_title(f"{title}: Speed Tracking")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.grid(alpha=0.3)
    ax.legend()


plt.suptitle(
    "TAIO-Motion: Behaviour Cloning Evaluation"
)

plt.tight_layout()

plt.savefig(
    ROOT / "results" / "imitation_comparison.png",
    dpi=200
)

plt.show()