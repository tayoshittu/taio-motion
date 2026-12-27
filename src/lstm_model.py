import torch
import torch.nn as nn


class TrajectoryLSTM(nn.Module):

    def __init__(
        self,
        input_size=2,
        hidden_size=128,
        num_layers=2,
        future_steps=30
    ):
        super().__init__()

        self.future_steps = future_steps

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, future_steps * 2)
        )

    def forward(self, history):

        _, (hidden, _) = self.lstm(history)

        context = hidden[-1]

        prediction = self.regressor(context)

        return prediction.reshape(
            -1, self.future_steps, 2
        )