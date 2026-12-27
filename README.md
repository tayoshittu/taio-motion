# TAIO-Motion

A PyTorch research prototype exploring multimodal
trajectory prediction, conditional diffusion models,
and imitation learning for autonomous vehicle motion.

## Features

- Synthetic driving scenario generation
- Constant-velocity trajectory prediction
- LSTM-based trajectory forecasting
- Conditional DDPM implemented from scratch
- Multimodal trajectory sampling
- Behaviour cloning from expert demonstrations
- Open-loop and closed-loop policy evaluation
- Disturbance recovery testing
- CUDA-accelerated model training

## Architecture
```mermaid
flowchart TD
    A[Synthetic Trajectory Dataset] --> B[Constant Velocity]
    A --> C[LSTM]
    A --> D[Conditional DDPM]
    B --> E[Trajectory Evaluation]
    C --> E
    D --> E

    F[Expert PD Controller] --> G[State-Action Demonstrations]
    G --> H[Behaviour Cloning Policy]
    H --> I[Closed-Loop Simulation]
    I --> J[Disturbance Recovery Evaluation]
```

## Trajectory Prediction Results

| Model | K | ADE/minADE (m) | FDE/minFDE (m) |
|---|---:|---:|---:|
| Constant Velocity | 1 | 1.2491 | 2.2711 |
| LSTM | 1 | 1.5047 | 2.6109 |
| Diffusion | 1 | 2.1051 | 3.7299 |
| Diffusion | 3 | 1.0325 | 1.7810 |
| Diffusion | 6 | 0.5853 | 0.9681 |
| Three Prototypes | 3 | ~0.0000 | ~0.0000 |

Diffusion achieved 89.56% ground-truth manoeuvre
coverage with six generated candidates.

## Imitation Learning Results

- 24,000 training state-action demonstrations
- 3,600 validation demonstrations
- 100 held-out driving scenarios
- Longitudinal acceleration RMSE: 0.0134 m/s²
- Lateral acceleration RMSE: 0.0143 m/s²
- Normal driving goal achievement: 100%
- Disturbance recovery goal achievement: 100%
- Mean final lateral error: 0.0126 metres

## Visualizations

### Synthetic Driving Scenarios

![Synthetic trajectories](results/trajectories.png)

### Baseline Trajectory Predictions

![Baseline comparison](results/baseline_comparison.png)

### Multimodal Diffusion Predictions

![Diffusion comparison](results/diffusion_comparison.png)

### Behaviour Cloning Evaluation

![Imitation learning](results/imitation_comparison.png)

## Installation

Python 3.12 was used for development.

For the CUDA configuration used in this experiment:

    pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

    pip install numpy pandas matplotlib scikit-learn tqdm pytest

## Reproducing Experiments

    python src/dataset.py
    python src/train_lstm.py
    python src/visualize_predictions.py
    python src/train_diffusion.py
    python src/evaluate_diffusion.py
    python src/train_imitation.py
    python src/evaluate_imitation.py

## Limitations

The project uses synthetic trajectories and simplified
point-mass vehicle dynamics.

The trajectory prediction and imitation learning
experiments are separate research components.

The prototype baseline performs nearly perfectly
because of the fixed trajectory patterns in the dataset.

Diffusion improves best-of-K coverage but does not
outperform every deterministic or multimodal baseline.

The project has not been validated on real-world
driving data or deployed in a physical vehicle.

## Future Work

- Real-world trajectory datasets
- Multi-agent motion prediction
- Map and scene conditioning
- Kinematic bicycle vehicle models
- Temporal smoothness constraints
- DAgger imitation learning
- Diffusion-based motion planning
- CARLA simulation integration

##
For future code updates
Whenever you make changes, simply run:
git add .
git commit -m "Describe your changes"
git push

## Author

Abdullateef Shittu
MSc Advanced Computer Science (Artificial Intelligence)
University of Leeds