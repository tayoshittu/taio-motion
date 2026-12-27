import torch.nn as nn


class BehaviorCloningPolicy(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 2),
            nn.Tanh()
        )

    def forward(self, state):

        return self.network(state)