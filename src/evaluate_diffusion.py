from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from diffusion_model import TrajectoryDDPM
from metrics import constant_velocity


ROOT = Path(__file__).resolve().parents[1]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_SAMPLES = 6

torch.manual_seed(42)


# Load test data

data = np.load(
    ROOT / "data" / "trajectories.npz"
)

splits = np.load(
    ROOT / "data" / "splits.npz"
)

test_idx = splits["test"]
train_idx = splits["train"]

past = data["past"][test_idx].astype(np.float32)
actual = data["future"][test_idx].astype(np.float32)

baseline = constant_velocity(past)

history_scale = np.array(
    [80.0, 4.0],
    dtype=np.float32
)


# Load trained diffusion model

model = TrajectoryDDPM(
    timesteps=100
).to(DEVICE)

model.load_state_dict(
    torch.load(
        ROOT / "models" / "diffusion_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# Generate future trajectories

all_samples = []

for start in range(0, len(past), 128):

    batch = past[start:start + 128]

    history = torch.from_numpy(
        batch / history_scale
    ).to(DEVICE)

    generated = model.sample(
        history,
        num_samples=NUM_SAMPLES
    )

    all_samples.append(
        generated.cpu().numpy()
    )

lateral_predictions = (
    np.concatenate(all_samples, axis=0) * 4.0
)


# Reconstruct complete trajectories

predictions = np.repeat(
    baseline[:, None, :, :],
    NUM_SAMPLES,
    axis=1
)

predictions[:, :, :, 1] += lateral_predictions


# Compute ADE and FDE for every candidate

errors = np.linalg.norm(
    predictions - actual[:, None, :, :],
    axis=-1
)

ade = errors.mean(axis=-1)
fde = errors[:, :, -1]


print("\nDIFFUSION MODEL EVALUATION")
print("-" * 45)

for k in [1, 3, 6]:

    min_ade = ade[:, :k].min(axis=1).mean()
    min_fde = fde[:, :k].min(axis=1).mean()

    print(
        f"K={k} | "
        f"minADE: {min_ade:.4f} m | "
        f"minFDE: {min_fde:.4f} m"
    )

print(
    f"Mean candidate ADE: {ade.mean():.4f} m"
)

print(
    f"Mean candidate FDE: {fde.mean():.4f} m"
)


# Classify generated manoeuvres

def classify_modes(final_y):

    return np.where(
        final_y < -1.75,
        -1,
        np.where(final_y > 1.75, 1, 0)
    )


generated_modes = classify_modes(
    predictions[:, :, -1, 1]
)

actual_modes = classify_modes(
    actual[:, -1, 1]
)

coverage = np.mean([
    len(np.unique(modes)) == 3
    for modes in generated_modes
])

mode_hit_rate = np.mean(
    (generated_modes == actual_modes[:, None])
    .any(axis=1)
)

print(
    f"All-three-mode coverage: {coverage:.2%}"
)

print(
    f"Ground-truth mode hit rate: {mode_hit_rate:.2%}"
)


# Additional multimodal baseline:
# learn three mean lateral trajectories
# from training data only

train_past = data["past"][train_idx]
train_future = data["future"][train_idx]

train_baseline = constant_velocity(train_past)

train_residuals = (
    train_future[:, :, 1]
    - train_baseline[:, :, 1]
)

train_modes = classify_modes(
    train_future[:, -1, 1]
)

prototypes = np.stack([
    train_residuals[train_modes == mode].mean(axis=0)
    for mode in [-1, 0, 1]
])

prototype_predictions = np.repeat(
    baseline[:, None, :, :],
    3,
    axis=1
)

prototype_predictions[:, :, :, 1] += (
    prototypes[None, :, :]
)

prototype_errors = np.linalg.norm(
    prototype_predictions - actual[:, None],
    axis=-1
)

print("\nTHREE-PROTOTYPE BASELINE")

print(
    "minADE@3:",
    prototype_errors.mean(axis=-1)
    .min(axis=1).mean()
)

print(
    "minFDE@3:",
    prototype_errors[:, :, -1]
    .min(axis=1).mean()
)


# Save predictions

np.savez(
    ROOT / "results" / "diffusion_predictions.npz",
    history=past,
    actual=actual,
    predictions=predictions,
    ade=ade,
    fde=fde
)


# Visualize three representative scenarios

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

scenarios = [
    (-3.5, "Negative lateral change"),
    (0.0, "Lane keeping"),
    (3.5, "Positive lateral change")
]

for ax, (target, title) in zip(axes, scenarios):

    i = np.argmin(
        np.abs(actual[:, -1, 1] - target)
    )

    ax.plot(
        past[i, :, 0],
        past[i, :, 1],
        color="gray",
        label="History"
    )

    for j in range(NUM_SAMPLES):

        ax.plot(
            predictions[i, j, :, 0],
            predictions[i, j, :, 1],
            color="royalblue",
            alpha=0.65,
            linestyle="--",
            label="Diffusion samples" if j == 0 else None
        )

    ax.plot(
        actual[i, :, 0],
        actual[i, :, 1],
        color="green",
        linewidth=2.5,
        label="Ground Truth"
    )

    ax.set_title(title)
    ax.set_xlabel("Longitudinal position (m)")
    ax.set_ylabel("Lateral position (m)")
    ax.set_ylim(-5.5, 5.5)
    ax.grid(alpha=0.3)
    ax.legend()

plt.suptitle(
    "TAIO-Motion: Multimodal Diffusion Predictions"
)

plt.tight_layout()

plt.savefig(
    ROOT / "results" / "diffusion_comparison.png",
    dpi=200
)

plt.show()