# APAN 5560 · Assignment 4

This project extends the Module 6 GAN helper library and FastAPI application with two unconditional CIFAR-10 image generators. The Docker image bundles both trained checkpoints. See `docs/Assignment4_Theory_Answers.pdf` for the worked theory answers.

## Run with Docker

From the repository root:

```sh
docker build -t apan5560-assignment4 .
docker run --rm -p 8000:80 apan5560-assignment4
```

Open http://localhost:8000/docs or request images directly:

```sh
curl -fsS 'http://localhost:8000/generate-image/diffusion?count=16&seed=42' -o diffusion.png
curl -fsS 'http://localhost:8000/generate-image/ebm?count=16&seed=42' -o ebm.png
```

Both endpoints return `image/png`. A count of 1 returns a 32 × 32 RGB image. Counts 2–16 return a tiled image. A fixed seed reproduces the output for a given model, count, and runtime. The Module 6 MNIST GAN remains available at `GET /generate-image`.

## Architecture and gradients

- **Diffusion.** The U-Net takes a noisy RGB image and a sinusoidal timestep embedding. It uses two encoder resolutions with matching decoder skip connections and predicts an RGB noise tensor. Training minimizes MSE against the sampled Gaussian noise. Generation starts from standard Gaussian noise and runs all 100 reverse DDPM steps using the same cosine schedule.
- **Energy model.** The CNN returns one scalar per image. Training lowers the energy of real images relative to negatives drawn using Langevin dynamics and a replay buffer. A squared-energy penalty keeps energy magnitudes in check. At each Langevin step, the image is detached, marked `requires_grad=True`, and updated with its input gradient from `torch.autograd.grad`. The sampler adds noise and clamps pixels to the training range. During training, the final negative images are detached before computing the parameter loss. During serving, the model parameters are frozen.
- **Integration.** `helper_lib.model.get_model` constructs the models. `helper_lib.trainer` exposes their training loops, and `helper_lib.generator.generate_samples` returns a PIL image for all three generators. FastAPI loads CPU checkpoints on demand.

## Reproduce training

Install the project's Python 3.13 dependencies with `uv sync --frozen`. Then run:

```sh
uv run --frozen python train_cifar.py diffusion --steps 3500 --batch-size 48 --seed 42 --threads 3
uv run --frozen python train_cifar.py ebm --steps 1800 --batch-size 48 --seed 42 --threads 3
```

The script downloads the CIFAR-10 training split by default. To use an extracted CIFAR-10 PNG mirror, add `--image-folder --data /path/to/cifar10/train`. The supplied checkpoints used the 50,000-image PNG mirror with horizontal flips and channel-wise scaling to [−1, 1]. Training metrics are in `models/diffusion_metrics.json` and `models/ebm_metrics.json`. The EBM uses 12 Langevin steps per negative batch and 60 at inference. Example output grids in `examples/` show the qualitative results of these small CPU-trained models.

## Local server

```sh
uv run --frozen fastapi run app/main.py --port 8000
```
