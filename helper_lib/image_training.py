"""Train on Gaussian noise targets or contrastive energy differences."""
import torch
from torch.nn.functional import mse_loss

from .sampling import DiffusionSchedule, langevin


def train_diffusion(model, batches, optimizer, device):
    schedule = DiffusionSchedule(device)
    for clean in batches:
        clean = clean.to(device)
        t = torch.randint(schedule.steps, (len(clean),), device=device)
        noise = torch.randn_like(clean)
        noisy = schedule.add_noise(clean, t, noise)
        optimizer.zero_grad(set_to_none=True)
        loss = mse_loss(model(noisy, t), noise)
        loss.backward()
        optimizer.step()
        yield {"loss": loss.item()}


def train_ebm(model, batches, optimizer, device):
    replay = torch.empty(2048, 3, 32, 32, device=device).uniform_(-1, 1)
    for clean in batches:
        clean = clean.to(device)
        indices = torch.randint(len(replay), (len(clean),), device=device)
        fresh = torch.empty_like(clean).uniform_(-1, 1)
        restart = torch.rand(len(clean), 1, 1, 1, device=device) < 0.05
        start = torch.where(restart, fresh, replay[indices])
        negative = langevin(model, start, steps=12)
        replay[indices] = negative
        optimizer.zero_grad(set_to_none=True)
        positive_energy = model(clean)
        negative_energy = model(negative)
        contrast = positive_energy.mean() - negative_energy.mean()
        penalty = 0.01 * (positive_energy.square().mean() + negative_energy.square().mean())
        loss = contrast + penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        yield {
            "loss": loss.item(),
            "positive_energy": positive_energy.mean().item(),
            "negative_energy": negative_energy.mean().item(),
        }
