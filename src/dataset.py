from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

NUM_SAMPLES = 3000
HISTORY_STEPS = 20
FUTURE_STEPS = 30
DT = 0.2

rng = np.random.default_rng(42)


def generate_trajectories():
    past = []
    future = []
    modes = []

    history_t = np.arange(
        -(HISTORY_STEPS - 1), 1
    ) * DT

    future_t = np.arange(
        1, FUTURE_STEPS + 1
    ) * DT

    for _ in range(NUM_SAMPLES):

        speed = rng.uniform(5, 12)

        # -1 = left, 0 = straight, 1 = right
        mode = rng.choice([-1, 0, 1])

        history_x = speed * history_t
        history_y = np.zeros(HISTORY_STEPS)

        future_x = speed * future_t

        # Smooth lateral lane-change movement
        progress = np.clip(
            (future_t - 0.8) / 4.0, 0, 1
        )

        smooth = progress**2 * (3 - 2 * progress)

        future_y = mode * 3.5 * smooth

        past.append(
            np.column_stack([history_x, history_y])
        )

        future.append(
            np.column_stack([future_x, future_y])
        )

        modes.append(mode)

    return (
        np.asarray(past, dtype=np.float32),
        np.asarray(future, dtype=np.float32),
        np.asarray(modes)
    )


def visualize(past, future, modes):
    colors = {-1: "purple", 0: "blue", 1: "orange"}

    plt.figure(figsize=(10, 6))

    for i in range(30):
        plt.plot(
            past[i, :, 0],
            past[i, :, 1],
            color="gray",
            alpha=0.3
        )

        plt.plot(
            future[i, :, 0],
            future[i, :, 1],
            color=colors[modes[i]],
            alpha=0.6
        )

    plt.xlabel("Longitudinal position (m)")
    plt.ylabel("Lateral position (m)")
    plt.title("TAIO-Motion: Synthetic Trajectories")
    plt.grid(True)

    plt.savefig(
        ROOT / "results" / "trajectories.png",
        dpi=150
    )

    plt.show()


if __name__ == "__main__":

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    past, future, modes = generate_trajectories()

    np.savez_compressed(
        ROOT / "data" / "trajectories.npz",
        past=past,
        future=future,
        modes=modes
    )

    print("Historical trajectories:", past.shape)
    print("Future trajectories:", future.shape)
    print("Total scenarios:", len(past))
    print("Dataset generated successfully.")

    visualize(past, future, modes)