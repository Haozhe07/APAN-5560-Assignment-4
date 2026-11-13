"""DDPM forward/reverse diffusion and projected Langevin updates."""
import math

import torch


class DiffusionSchedule:
    def __init__(self, device, steps=100):
        time = torch.linspace(0, 1, steps + 1, device=device)
        curve = ((time + 0.008) / 1.008 * (math.pi / 2)).cos().square()
        self.beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(dim=0)
        self.steps = steps

    def add_noise(self, clean, time, noise):
        alpha_bar = self.alpha_bar[time].view(-1, 1, 1, 1)
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, images, rng):
        for index in reversed(range(self.steps)):
            time = torch.full((len(images),), index, dtype=torch.long, device=images.device)
            alpha_bar = self.alpha_bar[index]
            predicted_noise = model(images, time)
            clean = ((images - (1 - alpha_bar).sqrt() * predicted_noise)
                     / alpha_bar.sqrt()).clamp(-1, 1)
            if index == 0:
                return clean
            previous = self.alpha_bar[index - 1]
            beta = self.beta[index]
            mean = (previous.sqrt() * beta * clean
                    + self.alpha[index].sqrt() * (1 - previous) * images) / (1 - alpha_bar)
            variance = beta * (1 - previous) / (1 - alpha_bar)
            noise = torch.randn(images.shape, generator=rng, device=images.device)
            images = mean + variance.sqrt() * noise


def langevin(model, images, rng=None, steps=60, step_size=0.35, temperature=0.001):
    """Follow -∇x E(x) with Gaussian noise, projecting pixels into [-1, 1]."""
    noise_scale = math.sqrt(2 * step_size * temperature)
    for _ in range(steps):
        with torch.enable_grad():
            images = images.detach().requires_grad_(True)
            gradient, = torch.autograd.grad(model(images).sum(), images)
        with torch.no_grad():
            noise = torch.randn(images.shape, generator=rng, device=images.device)
            images = (images - step_size * gradient + noise_scale * noise).clamp(-1, 1)
    return images.detach()
