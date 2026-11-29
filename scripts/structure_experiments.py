"""CIFAR-10 architecture experiments used by the final report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms as T
from torchvision.transforms import functional as TF


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = int(os.environ.get("LAB3_WORKERS", "4" if os.name != "nt" else "0"))
KINDS = ["noise", "blur", "brightness", "occlusion"]
STRUCTURE_MODELS = ["S0", "S1", "A1", "A2"]
SEEDS = [42, 43, 44]
RUNS = [(name, seed) for name in STRUCTURE_MODELS for seed in SEEDS]

torch.set_num_threads(int(os.environ.get("LAB3_THREADS", "4")))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_checkpoint(value, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def perturb(x: torch.Tensor, kind: str, level: int, generator=None) -> torch.Tensor:
    if kind == "noise":
        return (x + torch.randn(x.shape, generator=generator) * [.02, .05, .1][level]).clamp(0, 1)
    if kind == "blur":
        return TF.gaussian_blur(x, [5, 5], [.5, 1, 1.5][level])
    if kind == "brightness":
        return x * [.85, .65, .45][level]
    if kind == "occlusion":
        x = x.clone()
        size = [4, 8, 12][level]
        row, col = torch.randint(0, 33 - size, (2,), generator=generator).tolist()
        x[:, row : row + size, col : col + size] = x.mean((1, 2), keepdim=True)
        return x
    if kind == "jpeg":
        buffer = io.BytesIO()
        TF.to_pil_image(x).save(buffer, format="JPEG", quality=[80, 50, 20][level])
        buffer.seek(0)
        from PIL import Image

        return TF.to_tensor(Image.open(buffer).convert("RGB"))
    raise ValueError(kind)


def prepare() -> None:
    old = json.loads((OUT / "split.json").read_text(encoding="utf-8"))
    train = list(map(int, old["train"]))
    validation = list(map(int, old["val"] + old["cal"]))
    if len(train) != 45000 or len(validation) != 5000:
        raise ValueError("Unexpected original split sizes")
    if set(train) & set(validation) or set(train) | set(validation) != set(range(50000)):
        raise ValueError("Merged structure split is invalid")
    save(
        OUT / "split_structure.json",
        {
            "train": train,
            "val": validation,
            "source": "outputs/split.json: train unchanged; val and former cal merged",
            "seed": 42,
        },
    )
    save(
        OUT / "protocol.json",
        {
            "structure": {
                "runs": [[name, seed] for name in STRUCTURE_MODELS for seed in SEEDS],
                "train_size": 45000,
                "validation_size": 5000,
                "split": "outputs/split_structure.json",
            },
            "test_size": 10000,
            "note": "New checkpoints are selected only with their recorded validation split.",
        },
    )


class CIFARData(Dataset):
    def __init__(self, split: str, run: str, corruption=None):
        self.base = datasets.CIFAR10(ROOT / "data", train=split != "test", download=False)
        self.run = run
        self.corruption = corruption
        if split == "test":
            self.ids = list(range(10000))
        else:
            merged = json.loads((OUT / "split_structure.json").read_text(encoding="utf-8"))
            self.ids = merged["train" if split == "train" else "val"]
        self.augment = split == "train"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        source_index = int(self.ids[index])
        image, label = self.base[source_index]
        if self.augment:
            image = T.RandomHorizontalFlip()(T.RandomCrop(32, padding=4)(image))
        x = TF.to_tensor(image)
        if self.corruption:
            generator = torch.Generator().manual_seed(100000 + source_index)
            x = perturb(x, *self.corruption, generator=generator)
        return (x - .5) / .5, label


class PlainBlock(nn.Module):
    def __init__(self, before: int, width: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(before, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, before: int, width: int):
        super().__init__()
        self.conv1 = nn.Conv2d(before, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.shortcut = nn.Sequential(nn.Conv2d(before, width, 1, bias=False), nn.BatchNorm2d(width))
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.pool(F.relu(x + residual))


class SE(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        weights = x.mean((2, 3))
        weights = torch.sigmoid(self.fc2(F.relu(self.fc1(weights))))
        return x * weights[:, :, None, None]


class SEBlock(PlainBlock):
    def __init__(self, before: int, width: int):
        super().__init__(before, width)
        self.se = SE(width)

    def forward(self, x):
        return self.pool(self.se(self.features(x)))


class SmallCNN(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.blocks = nn.ModuleList([block(3, 32), block(32, 64), block(64, 128)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(128, 10))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    @property
    def gradcam_layer(self):
        block = self.blocks[-1]
        return block.conv2 if isinstance(block, ResidualBlock) else block.features[3]


def model(run: str) -> nn.Module:
    if run == "S1":
        net = models.resnet18(weights=None, num_classes=10)
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
        net.gradcam_layer = net.layer4[-1].conv2
        return net
    return SmallCNN({"S0": PlainBlock, "A1": ResidualBlock, "A2": SEBlock}[run])


def loader(split: str, run: str, corruption=None, batch: int = 128):
    return DataLoader(
        CIFARData(split, run, corruption),
        batch_size=batch,
        shuffle=split == "train",
        num_workers=WORKERS,
        pin_memory=DEVICE == "cuda",
    )


@torch.no_grad()
def predict(net: nn.Module, batches):
    net.eval()
    logits, labels = [], []
    for x, y in batches:
        logits.append(net(x.to(DEVICE)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def run_dir(run: str, seed: int) -> Path:
    return OUT / f"{run}_{seed}"


def load_model(run: str, seed: int) -> nn.Module:
    net = model(run).to(DEVICE)
    state = torch.load(run_dir(run, seed) / "best.pt", map_location=DEVICE, weights_only=False)
    net.load_state_dict(state["model"])
    return net


def train(run: str, seed: int, epochs: int = 100, batch: int = 128, smoke: bool = False) -> None:
    seed_all(seed)
    folder = OUT / "smoke" / f"{run}_{seed}" if smoke else run_dir(run, seed)
    folder.mkdir(parents=True, exist_ok=True)
    split_path = OUT / "split_structure.json"
    cfg = {
        "experiment": run,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "split_protocol": "structure_45000_5000",
        "split_sha256": digest(split_path),
        "source_sha256": digest(Path(__file__)),
        "lr": .05,
        "momentum": .9,
        "weight_decay": 5e-4,
        "eta_min": .001,
        "workers": WORKERS,
        "precision": "float32",
        "normalization": [.5, .5],
    }
    if (folder / "config.json").exists() and json.loads((folder / "config.json").read_text()) != cfg:
        raise ValueError("Config changed; use a fresh run directory")
    save(folder / "config.json", cfg)
    save(
        folder / "environment.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name() if DEVICE == "cuda" else None,
        },
    )
    net = model(run).to(DEVICE)
    optimizer = torch.optim.SGD(net.parameters(), lr=.05, momentum=.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.001)
    start, best, history = 0, (-1.0, float("-inf")), []
    latest = folder / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]
        random.setstate(state["random"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state_all(state["cuda"])
    training = loader("train", run, batch=batch)
    validation = loader("val", run, batch=batch)
    for epoch in range(start, epochs):
        net.train()
        begin, total, correct, loss_sum = time.time(), 0, 0, 0.0
        lr = optimizer.param_groups[0]["lr"]
        for x, y in training:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{run}: nonfinite loss")
            loss.backward()
            optimizer.step()
            total += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
        logits, labels = predict(net, validation)
        val_loss = F.cross_entropy(logits, labels).item()
        val_accuracy = (logits.argmax(1) == labels).float().mean().item()
        row = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / total,
            "train_accuracy": correct / total,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "lr": lr,
            "seconds": time.time() - begin,
        }
        history.append(row)
        if (val_accuracy, -val_loss) > best:
            best = (val_accuracy, -val_loss)
            atomic_checkpoint(
                {
                    "model": net.state_dict(),
                    "epoch": epoch,
                    "config": cfg,
                    "validation_accuracy": val_accuracy,
                    "validation_loss": val_loss,
                },
                folder / "best.pt",
            )
        scheduler.step()
        state = {
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best": best,
            "history": history,
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else [],
        }
        atomic_checkpoint(state, latest)
        with (folder / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=row)
            writer.writeheader()
            writer.writerows(history)
        print(run, seed, row, flush=True)
    save(
        folder / "complete.json",
        {
            "epochs": epochs,
            "best_accuracy": best[0],
            "best_loss": -best[1],
            "checkpoint_sha256": digest(folder / "best.pt"),
            "parameters": sum(p.numel() for p in model(run).parameters()),
        },
    )


def freeze() -> None:
    missing = [f"{run}_{seed}" for run, seed in RUNS if not (run_dir(run, seed) / "complete.json").exists()]
    if missing:
        raise RuntimeError(f"Cannot freeze; missing runs: {missing}")
    save(
        OUT / "frozen_structure.json",
        {
            "time": time.time(),
            "runs": [[run, seed] for run, seed in RUNS],
            "checkpoints": {f"{run}_{seed}": digest(run_dir(run, seed) / "best.pt") for run, seed in RUNS},
            "note": "All architecture checkpoints were selected by validation data before test evaluation.",
        },
    )


def condition_metrics(logits: torch.Tensor, labels: torch.Tensor):
    prediction = logits.argmax(1)
    matrix = torch.bincount(labels * 10 + prediction, minlength=100).reshape(10, 10)
    return {
        "accuracy": (prediction == labels).float().mean().item(),
        "loss": F.cross_entropy(logits, labels).item(),
        "confusion": matrix.tolist(),
        "per_class": (matrix.diag() / matrix.sum(1)).tolist(),
    }


def evaluate(run: str, seed: int) -> None:
    frozen_path = OUT / "frozen_structure.json"
    if not frozen_path.exists():
        raise RuntimeError("Freeze all architecture checkpoints before test evaluation")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    folder = run_dir(run, seed)
    if digest(folder / "best.pt") != frozen["checkpoints"][f"{run}_{seed}"]:
        raise RuntimeError("Checkpoint differs from frozen manifest")
    net = load_model(run, seed)
    conditions = [None]
    result = {
        "experiment": run,
        "seed": seed,
        "checkpoint_sha256": digest(folder / "best.pt"),
        "conditions": {},
    }
    for corruption in conditions:
        name = "clean" if corruption is None else f"{corruption[0]}_{corruption[1] + 1}"
        logits, labels = predict(net, loader("test", run, corruption=corruption))
        np.savez_compressed(folder / f"{name}_predictions.npz", logits=logits.numpy(), labels=labels.numpy())
        result["conditions"][name] = condition_metrics(logits, labels)
    save(folder / "evaluation.json", result)


def suite(batch: int = 128) -> None:
    prepare()
    if not (OUT / "frozen_structure.json").exists():
        for run, seed in RUNS:
            save(OUT / "progress_structure.json", {"stage": "training", "experiment": run, "seed": seed, "time": time.time()})
            train(run, seed, batch=batch)
        freeze()
    for run, seed in RUNS:
        if not (run_dir(run, seed) / "evaluation.json").exists():
            save(OUT / "progress_structure.json", {"stage": "evaluation", "experiment": run, "seed": seed, "time": time.time()})
            evaluate(run, seed)
    save(OUT / "progress_structure.json", {"stage": "evaluated", "time": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train", "freeze", "evaluate", "suite"])
    parser.add_argument("--experiment", default="S0", choices=STRUCTURE_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(args.experiment, args.seed, args.epochs, args.batch, args.smoke)
    elif args.command == "freeze":
        freeze()
    elif args.command == "evaluate":
        evaluate(args.experiment, args.seed)
    else:
        suite(args.batch)
