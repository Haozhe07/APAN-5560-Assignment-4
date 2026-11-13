"""CIFAR-10 noise predictor and scalar energy network."""
import math

import torch
from torch import nn


def timestep_embedding(t, dimension=64):
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device).float() / half
    )
    phase = t.float()[:, None] * frequencies[None, :]
    embedding = torch.cat((phase.cos(), phase.sin()), dim=1)
    return nn.functional.pad(embedding, (0, dimension % 2))


class TimeBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.first = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.time = nn.Linear(64, outputs)
        self.second = nn.Sequential(
            nn.GroupNorm(4, outputs), nn.SiLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.GroupNorm(4, outputs), nn.SiLU(),
        )
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, time):
        h = self.first(x) + self.time(time)[:, :, None, None]
        return self.second(h) + self.skip(x)


class DiffusionUNet(nn.Module):
    """Predict the Gaussian noise in a 32×32 RGB image."""
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.enc1 = TimeBlock(3, 16)
        self.down1 = nn.Conv2d(16, 24, 4, stride=2, padding=1)
        self.enc2 = TimeBlock(24, 24)
        self.down2 = nn.Conv2d(24, 32, 4, stride=2, padding=1)
        self.middle = TimeBlock(32, 32)
        self.up2 = nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1)
        self.dec2 = TimeBlock(48, 24)
        self.up1 = nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1)
        self.dec1 = TimeBlock(32, 16)
        self.out = nn.Conv2d(16, 3, 3, padding=1)

    def forward(self, x, t):
        time = self.time(timestep_embedding(t))
        first = self.enc1(x, time)
        second = self.enc2(self.down1(first), time)
        middle = self.middle(self.down2(second), time)
        decoded = self.dec2(torch.cat((self.up2(middle), second), dim=1), time)
        return self.out(self.dec1(torch.cat((self.up1(decoded), first), dim=1), time))


class EnergyModel(nn.Module):
    """Return one unconstrained energy per image, with lower values preferred."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(48 * 4 * 4, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)
