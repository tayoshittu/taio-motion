import numpy as np


def average_displacement_error(predicted, actual):

    distances = np.linalg.norm(
        predicted - actual,
        axis=-1
    )

    return distances.mean()


def final_displacement_error(predicted, actual):

    distances = np.linalg.norm(
        predicted[:, -1] - actual[:, -1],
        axis=-1
    )

    return distances.mean()


def constant_velocity(history, future_steps=30):

    velocity = history[:, -1] - history[:, -2]

    last_position = history[:, -1]

    steps = np.arange(
        1, future_steps + 1
    )[None, :, None]

    return (
        last_position[:, None, :]
        + velocity[:, None, :] * steps
    )