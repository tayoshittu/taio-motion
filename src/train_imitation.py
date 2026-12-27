from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from imitation_model import BehaviorCloningPolicy

from imitation_env import (
    ACTION_SCALE,
    generate_scenarios,
    expert_controller,
    get_features,
    rollout
)


ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 30
BATCH_SIZE = 256

torch.manual_seed(42)

print("Training on:", DEVICE)


# 1. Generate expert demonstrations

def generate_demonstrations(num_episodes, seed):

    initial_states, goals = generate_scenarios(
        num_episodes,
        seed
    )

    states, actions = rollout(
        initial_states,
        goals,
        expert_controller
    )

    features = get_features(
        states[:, :-1],
        goals[:, None, :]
    )

    x = features.reshape(-1, 4)

    y = (
        actions / ACTION_SCALE
    ).reshape(-1, 2)

    return x, y


x_train, y_train = generate_demonstrations(
    400, seed=42
)

x_val, y_val = generate_demonstrations(
    60, seed=123
)

print("Training demonstrations:", len(x_train))

print("Validation demonstrations:", len(x_val))


# 2. Create data loaders

def make_loader(x, y, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(y)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader(
    x_train, y_train, shuffle=True
)

val_loader = make_loader(
    x_val, y_val
)


# 3. Initialize policy

model = BehaviorCloningPolicy().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

best_loss = float("inf")

checkpoint = (
    ROOT / "models" / "imitation_policy.pth"
)


# 4. Training loop

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for features, expert_actions in train_loader:

        features = features.to(DEVICE)

        expert_actions = expert_actions.to(DEVICE)

        optimizer.zero_grad()

        predicted_actions = model(features)

        loss = criterion(
            predicted_actions,
            expert_actions
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * len(features)

    train_loss /= len(train_loader.dataset)


    # Validation

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for features, expert_actions in val_loader:

            features = features.to(DEVICE)

            expert_actions = expert_actions.to(DEVICE)

            predicted_actions = model(features)

            loss = criterion(
                predicted_actions,
                expert_actions
            )

            val_loss += loss.item() * len(features)

    val_loss /= len(val_loader.dataset)


    if val_loss < best_loss:

        best_loss = val_loss

        torch.save(
            model.state_dict(),
            checkpoint
        )


    if epoch == 0 or (epoch + 1) % 5 == 0:

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Validation: {val_loss:.6f}"
        )


print("\nBehaviour cloning training complete.")

print("Best validation loss:", best_loss)

print("Policy saved:", checkpoint)