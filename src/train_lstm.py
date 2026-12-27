from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from lstm_model import TrajectoryLSTM
from metrics import (
    average_displacement_error,
    final_displacement_error,
    constant_velocity
)


ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)

print("Training on:", DEVICE)


# 1. Load dataset

data = np.load(ROOT / "data" / "trajectories.npz")

past = data["past"].astype(np.float32)
future = data["future"].astype(np.float32)


# 2. Create reproducible data splits

rng = np.random.default_rng(SEED)
indices = rng.permutation(len(past))

train_end = int(len(indices) * 0.70)
val_end = int(len(indices) * 0.85)

train_idx = indices[:train_end]
val_idx = indices[train_end:val_end]
test_idx = indices[val_end:]

np.savez(
    ROOT / "data" / "splits.npz",
    train=train_idx,
    val=val_idx,
    test=test_idx
)

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Test samples:", len(test_idx))


# 3. Normalize coordinates

scale = np.array([80.0, 4.0], dtype=np.float32)

past_norm = past / scale
future_norm = future / scale


def make_loader(indices, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(past_norm[indices]),
        torch.from_numpy(future_norm[indices])
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader(train_idx, shuffle=True)
val_loader = make_loader(val_idx)


# 4. Initialize model

model = TrajectoryLSTM().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

checkpoint = ROOT / "models" / "lstm_model.pth"


# 5. Training loop

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for history, target in train_loader:

        history = history.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        prediction = model(history)

        loss = criterion(prediction, target)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * len(history)

    train_loss /= len(train_loader.dataset)


    # Validation

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for history, target in val_loader:

            history = history.to(DEVICE)
            target = target.to(DEVICE)

            prediction = model(history)

            loss = criterion(prediction, target)

            val_loss += loss.item() * len(history)

    val_loss /= len(val_loader.dataset)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            checkpoint
        )


# 6. Load best model

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# 7. Evaluate on unseen test data

with torch.no_grad():

    test_history = torch.from_numpy(
        past_norm[test_idx]
    ).to(DEVICE)

    lstm_predictions = model(
        test_history
    ).cpu().numpy() * scale


actual = future[test_idx]

cv_predictions = constant_velocity(
    past[test_idx]
)


# 8. Calculate performance

print("\nMODEL EVALUATION")
print("-" * 40)

for name, predictions in [
    ("Constant Velocity", cv_predictions),
    ("LSTM", lstm_predictions)
]:

    ade = average_displacement_error(
        predictions, actual
    )

    fde = final_displacement_error(
        predictions, actual
    )

    print(
        f"{name:20s} | "
        f"ADE: {ade:.4f} m | "
        f"FDE: {fde:.4f} m"
    )


# 9. Save predictions

np.savez(
    ROOT / "results" / "lstm_predictions.npz",
    history=past[test_idx],
    actual=actual,
    lstm=lstm_predictions,
    cv=cv_predictions
)

print("\nModel and predictions saved successfully.")