"""Check the two CIFAR-10 routes with their real trained checkpoints."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.generation import load_cifar_generator
from app.main import app
from helper_lib.sampling import langevin


def main():
    torch.set_num_threads(2)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/generate-image/unknown").status_code == 422
        for model in ("diffusion", "ebm"):
            route = f"/generate-image/{model}"
            sample = client.get(route, params={"seed": 42})
            assert sample.status_code == 200 and sample.headers["content-type"] == "image/png"
            with Image.open(BytesIO(sample.content)) as image:
                assert image.mode == "RGB" and image.size == (32, 32)
            assert sample.content == client.get(route, params={"seed": 42}).content
            assert sample.content != client.get(route, params={"seed": 43}).content
            grid = client.get(route, params={"count": 16, "seed": 42})
            assert grid.status_code == 200
            with Image.open(BytesIO(grid.content)) as image:
                assert image.mode == "RGB" and image.size == (138, 138)
            Path(f"examples/{model}_samples.png").write_bytes(grid.content)
            for query in ("count=0", "count=17", "seed=-1"):
                assert client.get(f"{route}?{query}").status_code == 422
            with patch("app.generation.generate_cifar_image", side_effect=FileNotFoundError):
                assert client.get(route).status_code == 503
        assert client.get("/generate-image?seed=42").status_code == 200

    model = load_cifar_generator("ebm")
    images = torch.empty(4, 3, 32, 32).uniform_(-1, 1, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        sampled = langevin(model, images, steps=5, temperature=0.0)
        assert (model(sampled) < model(images)).all()
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.parameters())
    assert not images.requires_grad and not sampled.requires_grad
    print("PASS: RGB PNGs, seeded sampling, bounds, missing weights, GAN, and input-only energy gradients")


if __name__ == "__main__":
    main()
