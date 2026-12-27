from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

data = np.load(
    ROOT / "results" / "lstm_predictions.npz"
)

history = data["history"]
actual = data["actual"]
lstm = data["lstm"]
cv = data["cv"]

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
        history[i, :, 0],
        history[i, :, 1],
        color="gray",
        label="History"
    )

    ax.plot(
        actual[i, :, 0],
        actual[i, :, 1],
        color="green",
        linewidth=2,
        label="Ground Truth"
    )

    ax.plot(
        lstm[i, :, 0],
        lstm[i, :, 1],
        color="red",
        linestyle="--",
        label="LSTM"
    )

    ax.plot(
        cv[i, :, 0],
        cv[i, :, 1],
        color="blue",
        linestyle=":",
        label="Constant Velocity"
    )

    ax.set_title(title)
    ax.set_xlabel("Longitudinal position (m)")
    ax.set_ylabel("Lateral position (m)")
    ax.set_ylim(-5, 5)
    ax.grid(alpha=0.3)
    ax.legend()

plt.suptitle(
    "TAIO-Motion: Baseline Trajectory Predictions"
)

plt.tight_layout()

plt.savefig(
    ROOT / "results" / "baseline_comparison.png",
    dpi=200
)

plt.show()