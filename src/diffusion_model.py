import math

import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):

    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):

        half = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device)
            / (half - 1)
        )

        angles = t.float()[:, None] * frequencies[None, :]

        return torch.cat(
            [angles.sin(), angles.cos()],
            dim=-1
        )


class ConditionalDenoiser(nn.Module):

    def __init__(self, future_steps=30):
        super().__init__()

        self.history_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(40, 128),
            nn.SiLU(),
            nn.Linear(128, 64)
        )

        self.time_encoder = nn.Sequential(
            SinusoidalEmbedding(64),
            nn.Linear(64, 64),
            nn.SiLU()
        )

        self.network = nn.Sequential(
            nn.Linear(future_steps + 64 + 64, 256),
            nn.SiLU(),

            nn.Linear(256, 256),
            nn.SiLU(),

            nn.Linear(256, 256),
            nn.SiLU(),

            nn.Linear(256, future_steps)
        )

    def forward(self, noisy_future, timestep, history):

        history_features = self.history_encoder(history)

        time_features = self.time_encoder(timestep)

        combined = torch.cat(
            [
                noisy_future,
                history_features,
                time_features
            ],
            dim=-1
        )

        return self.network(combined)


class TrajectoryDDPM(nn.Module):

    def __init__(self, timesteps=100):
        super().__init__()

        self.timesteps = timesteps
        self.denoiser = ConditionalDenoiser()

        # Cosine noise schedule

        steps = torch.linspace(
            0, timesteps, timesteps + 1
        )

        s = 0.008

        alpha_bar = torch.cos(
            (steps / timesteps + s)
            / (1 + s)
            * math.pi / 2
        ) ** 2

        alpha_bar = alpha_bar / alpha_bar[0]

        betas = 1 - (
            alpha_bar[1:] / alpha_bar[:-1]
        )

        betas = betas.clamp(0.0001, 0.999)

        alphas = 1 - betas

        alpha_bars = torch.cumprod(
            alphas, dim=0
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer(
            "alpha_bars", alpha_bars
        )

    def forward_diffusion(self, clean, t, noise):

        alpha_bar = self.alpha_bars[t][:, None]

        noisy = (
            torch.sqrt(alpha_bar) * clean
            + torch.sqrt(1 - alpha_bar) * noise
        )

        return noisy

    def training_loss(
        self, clean, history, generator=None
    ):

        batch_size = clean.shape[0]

        t = torch.randint(
            0,
            self.timesteps,
            (batch_size,),
            device=clean.device,
            generator=generator
        )

        noise = torch.randn(
            clean.shape,
            device=clean.device,
            generator=generator
        )

        noisy = self.forward_diffusion(
            clean, t, noise
        )

        predicted_noise = self.denoiser(
            noisy, t, history
        )

        return nn.functional.mse_loss(
            predicted_noise,
            noise
        )

    @torch.no_grad()
    def sample(self, history, num_samples=6):

        batch_size = history.shape[0]
        device = history.device

        repeated_history = history.repeat_interleave(
            num_samples, dim=0
        )

        # Start from random Gaussian noise

        x = torch.randn(
            batch_size * num_samples,
            30,
            device=device
        )

        # Reverse diffusion

        for step in reversed(
            range(self.timesteps)
        ):

            t = torch.full(
                (len(x),),
                step,
                device=device,
                dtype=torch.long
            )

            predicted_noise = self.denoiser(
                x, t, repeated_history
            )

            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]

            # Estimate original clean trajectory

            x0 = (
                x
                - torch.sqrt(1 - alpha_bar)
                * predicted_noise
            ) / torch.sqrt(alpha_bar)

            # Bound extreme lateral offsets
            # using our synthetic road geometry

            x0 = x0.clamp(-1.25, 1.25)

            if step == 0:

                x = x0

            else:

                previous_alpha_bar = (
                    self.alpha_bars[step - 1]
                )

                denominator = 1 - alpha_bar

                mean = (
                    torch.sqrt(previous_alpha_bar)
                    * beta / denominator * x0
                    +
                    torch.sqrt(alpha)
                    * (1 - previous_alpha_bar)
                    / denominator * x
                )

                variance = (
                    beta
                    * (1 - previous_alpha_bar)
                    / denominator
                )

                x = (
                    mean
                    + torch.sqrt(variance)
                    * torch.randn_like(x)
                )

        return x.reshape(
            batch_size, num_samples, 30
        )