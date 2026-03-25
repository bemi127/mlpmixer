"""
Deep Learning Coding Interview: MLP-Mixer on CIFAR-10
======================================================

Your tasks
----------
1. **Investigate the data pipeline before training anything.** Write your own
   EDA code (visualisation, statistics, sanity checks — whatever you need).
   Fix any issues you find before moving on.

2. **Implement MLP-Mixer** following Tolstikhin et al. (2021):
   "MLP-Mixer: An all-MLP Architecture for Vision"
   https://arxiv.org/pdf/2105.01601
   The MLPMixer class skeleton is provided; design and implement any helper
   modules you need.

3. **Complete the training & evaluation loop** — fill in `train_one_epoch`
   and `evaluate`.

4. **Compare to ResNet-18** — the baseline model is already built for you;
   train both and plot the learning curves.

Usage
-----
    python main.py --epochs 50
    python main.py --epochs 50 --no-resnet   # MLP-Mixer only
"""

import argparse
import random
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, random_split

try:
    from einops import rearrange
except ImportError:
    rearrange = None  # implement patch rearrangement manually if unavailable


# ──────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────

SEED = 42
NUM_CLASSES = 10
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ──────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────

# CIFAR-10 per-channel normalisation statistics
_NORM_MEAN = [0.4914, 0.4822, 0.4465]
_NORM_STD  = [0.2470, 0.2435, 0.2616]


class PILToFloatTensor:
    """Convert a PIL image to a float32 tensor, preserving channel-first layout."""

    def __call__(self, img) -> torch.Tensor:
        return TF.pil_to_tensor(img).float()


def get_transforms(image_size: int = 32) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, test_transform) for CIFAR-10."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        PILToFloatTensor(),
        transforms.Normalize(_NORM_MEAN, _NORM_STD),
    ])
    test_transform = transforms.Compose([
        PILToFloatTensor(),
        transforms.Normalize(_NORM_MEAN, _NORM_STD),
    ])
    return train_transform, test_transform


def get_dataloaders(
    data_dir: str = "./data",
    image_size: int = 32,
    batch_size: int = 128,
    val_fraction: float = 0.1,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Return ``(train_loader, val_loader, test_loader)`` for CIFAR-10.

    The official split is 50 000 training / 10 000 test images.
    ``val_fraction`` of the training set is held out as a validation set.
    """
    train_transform, test_transform = get_transforms(image_size)

    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    train_set, val_set = random_split(
        full_train,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED),
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────

# ── MLP-Mixer ─────────────────────────────────────────────────

class MLPMixer(nn.Module):
    """
    MLP-Mixer (Tolstikhin et al., 2021).

    Args:
        image_size      : spatial size of the (square) input image
        patch_size      : spatial size of each (square) patch; must divide image_size
        in_channels     : number of input channels (3 for RGB)
        num_classes     : number of output classes
        hidden_dim      : patch-embedding / per-token dimension  (C in the paper)
        num_layers      : number of Mixer layers                 (number of blocks)
        token_mlp_dim   : hidden width of the token-mixing MLP
        channel_mlp_dim : hidden width of the channel-mixing MLP

    TODO: implement this class.

    Read Section 2 and study Figure 1 of the paper before writing any code.
    Design and implement whatever helper nn.Module subclasses you need — there
    are no sub-module skeletons provided. Your implementation will be evaluated
    on correctness, clarity, and composability of the module design.

    The forward signature is fixed: (B, C_in, H, W) -> (B, num_classes).

    Suggested config for CIFAR-10:
        patch_size=4  (S = (32/4)^2 = 64 patches)
        hidden_dim=256, num_layers=8, token_mlp_dim=128, channel_mlp_dim=512
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = NUM_CLASSES,
        hidden_dim: int = 256,
        num_layers: int = 8,
        token_mlp_dim: int = 128,
        channel_mlp_dim: int = 512,
    ):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        # TODO
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


# ── ResNet-18 baseline ────────────────────────────────────────

def build_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ResNet-18 (random init) adapted for CIFAR-10's 32×32 inputs."""
    model = models.resnet18(weights=None)
    # Swap the ImageNet 7×7/stride-2 stem for a CIFAR-friendly 3×3/stride-1 conv
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # image is already small — drop the pool
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ──────────────────────────────────────────────────────────────
# Training & evaluation
# ──────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    One full pass over ``loader`` in training mode.

    TODO: implement.

    Returns
    -------
    dict with keys ``'loss'`` (mean cross-entropy) and ``'acc'`` (top-1,
    as a fraction in [0, 1]).
    """
    model.train()
    raise NotImplementedError


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate ``model`` on ``loader`` (no gradients).

    TODO: implement.

    Returns
    -------
    Same dict format as ``train_one_epoch``.
    """
    model.eval()
    raise NotImplementedError


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    model_name: str = "model",
) -> Dict[str, list]:
    """
    Full training loop: AdamW + cosine annealing LR schedule.

    Saves the best checkpoint (by val accuracy) to ``{model_name}_best.pt``.
    Returns a history dict for plotting.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    history: Dict[str, list] = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
    }

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
            split, metric = key.split("_", 1)
            history[key].append((train_metrics if split == "train" else val_metrics)[metric])

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(model.state_dict(), f"{model_name}_best.pt")

        print(
            f"[{model_name}] epoch {epoch:03d}/{epochs}  "
            f"train_loss={train_metrics['loss']:.4f}  train_acc={train_metrics['acc']:.3f}  "
            f"val_loss={val_metrics['loss']:.4f}  val_acc={val_metrics['acc']:.3f}"
        )

    return history


def plot_training_curves(
    histories: Dict[str, Dict],
    save_path: str = "training_curves.png",
) -> None:
    """Loss and accuracy curves for one or more models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"],   label=f"{name} val", linestyle="--")
        axes[1].plot(h["train_acc"],  label=f"{name} train")
        axes[1].plot(h["val_acc"],    label=f"{name} val", linestyle="--")
    for ax, ylabel in zip(axes, ["Cross-entropy loss", "Top-1 accuracy"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"Saved {save_path}")
    plt.close()


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLP-Mixer vs ResNet-18 on CIFAR-10")
    p.add_argument("--data-dir",     default="./data")
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch-size",   type=int,   default=128)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patch-size",   type=int,   default=4,
                   help="Patch size for MLP-Mixer (must divide 32)")
    p.add_argument("--hidden-dim",   type=int,   default=256)
    p.add_argument("--num-layers",   type=int,   default=8)
    p.add_argument("--no-resnet",    action="store_true",
                   help="Skip ResNet-18 baseline")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )

    histories: Dict[str, Dict] = {}

    # ── MLP-Mixer ─────────────────────────────────────────────
    print("=== Training MLP-Mixer ===")
    mixer = MLPMixer(
        image_size=32,
        patch_size=args.patch_size,
        in_channels=3,
        num_classes=NUM_CLASSES,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        token_mlp_dim=args.hidden_dim // 2,
        channel_mlp_dim=args.hidden_dim * 2,
    ).to(device)
    print(f"MLP-Mixer parameters: {sum(p.numel() for p in mixer.parameters()):,}")

    histories["MLPMixer"] = train(
        mixer, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        model_name="mlpmixer",
    )
    mixer.load_state_dict(torch.load("mlpmixer_best.pt", map_location=device))
    test_metrics = evaluate(mixer, test_loader, nn.CrossEntropyLoss(), device)
    print(f"MLP-Mixer  test acc: {test_metrics['acc']:.4f}\n")

    # ── ResNet-18 baseline ────────────────────────────────────
    if not args.no_resnet:
        print("=== Training ResNet-18 baseline ===")
        resnet = build_resnet18(NUM_CLASSES).to(device)
        print(f"ResNet-18 parameters: {sum(p.numel() for p in resnet.parameters()):,}")

        histories["ResNet18"] = train(
            resnet, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            model_name="resnet18",
        )
        resnet.load_state_dict(torch.load("resnet18_best.pt", map_location=device))
        test_metrics = evaluate(resnet, test_loader, nn.CrossEntropyLoss(), device)
        print(f"ResNet-18  test acc: {test_metrics['acc']:.4f}\n")

    plot_training_curves(histories)


if __name__ == "__main__":
    main()
