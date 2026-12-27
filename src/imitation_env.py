import numpy as np


DT = 0.1
STEPS = 60

ACTION_SCALE = np.array(
    [3.0, 2.5],
    dtype=np.float32
)


def generate_scenarios(num_scenarios, seed):

    rng = np.random.default_rng(seed)

    # State: x, y, longitudinal speed, lateral speed

    states = np.column_stack([
        np.zeros(num_scenarios),

        rng.uniform(-1, 1, num_scenarios),

        rng.uniform(5, 12, num_scenarios),

        rng.uniform(-0.5, 0.5, num_scenarios)
    ]).astype(np.float32)

    # Goal: target lane position and target speed

    goals = np.column_stack([
        rng.choice(
            [-3.5, 0.0, 3.5],
            num_scenarios
        ),

        rng.uniform(7, 13, num_scenarios)
    ]).astype(np.float32)

    return states, goals


def get_features(states, goals):

    lateral_error = (
        goals[..., 0] - states[..., 1]
    )

    speed_error = (
        goals[..., 1] - states[..., 2]
    )

    return np.stack([
        lateral_error / 4.0,
        states[..., 3] / 3.0,
        speed_error / 6.0,
        states[..., 2] / 15.0
    ], axis=-1).astype(np.float32)


def expert_controller(states, goals):

    lateral_error = (
        goals[..., 0] - states[..., 1]
    )

    speed_error = (
        goals[..., 1] - states[..., 2]
    )

    # Longitudinal proportional control

    ax = np.clip(
        0.9 * speed_error,
        -3.0,
        2.0
    )

    # Lateral proportional-derivative control

    ay = np.clip(
        1.4 * lateral_error
        - 1.8 * states[..., 3],
        -2.5,
        2.5
    )

    return np.stack(
        [ax, ay],
        axis=-1
    ).astype(np.float32)


def step_environment(states, actions):

    new_states = states.copy()

    ax = np.clip(
        actions[:, 0], -3.0, 2.0
    )

    ay = np.clip(
        actions[:, 1], -2.5, 2.5
    )

    # Update velocities

    new_states[:, 2] = np.maximum(
        0,
        states[:, 2] + ax * DT
    )

    new_states[:, 3] = (
        states[:, 3] + ay * DT
    )

    # Update positions

    new_states[:, 0] += (
        new_states[:, 2] * DT
    )

    new_states[:, 1] += (
        new_states[:, 3] * DT
    )

    return new_states


def rollout(
    initial_states,
    goals,
    controller,
    perturb=False
):

    states = initial_states.copy()

    state_history = [states.copy()]

    action_history = []

    for t in range(STEPS):

        # Simulated lateral disturbance

        if perturb and t == 20:

            states[:, 1] += 0.75

            states[:, 3] += 0.8

        actions = controller(states, goals)

        states = step_environment(
            states, actions
        )

        state_history.append(states.copy())

        action_history.append(actions.copy())

    return (
        np.stack(state_history, axis=1),
        np.stack(action_history, axis=1)
    )