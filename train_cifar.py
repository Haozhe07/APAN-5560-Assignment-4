"""Train either CIFAR-10 generator and export the weights used by FastAPI."""
import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from torchvision import datasets, transforms

from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_ebm


def shuffled_images(loader):
    while True:
        for images, _ in loader:
            yield images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("diffusion", "ebm"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--image-folder", action="store_true",
                        help="Data is an extracted CIFAR-10 train/ folder with class subfolders")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.threads) < 1:
        parser.error("steps, batch-size, and threads must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    if args.image_folder:
        dataset = datasets.ImageFolder(args.data, transform=transform)
    else:
        dataset = datasets.CIFAR10(args.data, train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = get_model(args.model).to(args.device)
    rate = 0.001 if args.model == "diffusion" else 0.0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    train = train_diffusion if args.model == "diffusion" else train_ebm
    output = Path(__file__).resolve().parent / "models"
    history = []
    batches = islice(shuffled_images(loader), args.steps)
    for step, metrics in enumerate(train(model, batches, optimizer, args.device), start=1):
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps({"step": step, **metrics}), flush=True)
            history.append({"step": step, **metrics})
        if step % 100 == 0 or step == args.steps:
            checkpoint = output / f"{args.model}.pt"
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
            (output / f"{args.model}_metrics.json").write_text(json.dumps({
                "dataset": "CIFAR-10 train", "dataset_size": len(dataset),
                "steps": step, "batch_size": args.batch_size, "seed": args.seed,
                "history": history,
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
