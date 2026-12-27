from pathlib import Path

import numpy as np
import torch

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from diffusion_model import TrajectoryDDPM
from metrics import constant_velocity


ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
EPOCHS = 150
BATCH_SIZE = 128
LEARNING_RATE = 0.001

torch.manual_seed(SEED)

print("Training diffusion model on:", DEVICE)


# Load original trajectories and existing splits

data = np.load(
    ROOT / "data" / "trajectories.npz"
)

splits = np.load(
    ROOT / "data" / "splits.npz"
)

past = data["past"].astype(np.float32)
future = data["future"].astype(np.float32)

train_idx = splits["train"]
val_idx = splits["val"]


# Compute lateral residuals relative to
# constant-velocity trajectories

baseline = constant_velocity(past)

lateral_residuals = (
    future[:, :, 1]
    - baseline[:, :, 1]
).astype(np.float32)


# Normalize

history_scale = np.array(
    [80.0, 4.0],
    dtype=np.float32
)

history_norm = past / history_scale

target_norm = lateral_residuals / 4.0


def make_loader(indices, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(history_norm[indices]),
        torch.from_numpy(target_norm[indices])
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader(
    train_idx, shuffle=True
)

val_loader = make_loader(val_idx)


# Initialize model and optimizer

model = TrajectoryDDPM(
    timesteps=100
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

checkpoint = (
    ROOT / "models" / "diffusion_model.pth"
)


# Training loop

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for history, clean in train_loader:

        history = history.to(DEVICE)
        clean = clean.to(DEVICE)

        optimizer.zero_grad()

        loss = model.training_loss(
            clean, history
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_loss += loss.item() * len(history)

    train_loss /= len(train_loader.dataset)


    # Validation with reproducible noise

    model.eval()

    val_loss = 0.0

    val_generator = torch.Generator(
        device=DEVICE
    ).manual_seed(123)

    with torch.no_grad():

        for history, clean in val_loader:

            history = history.to(DEVICE)
            clean = clean.to(DEVICE)

            loss = model.training_loss(
                clean,
                history,
                generator=val_generator
            )

            val_loss += loss.item() * len(history)

    val_loss /= len(val_loader.dataset)


    # Save best checkpoint

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            checkpoint
        )


    if epoch == 0 or (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )


print("\nDiffusion training complete.")

print(
    f"Best validation loss: "
    f"{best_val_loss:.6f}"
)

print("Model saved to:", checkpoint)