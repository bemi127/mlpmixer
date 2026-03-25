"""
Deep Learning Coding Interview: MLP-Mixer on CIFAR-10
======================================================

Your tasks
----------
1. **EDA first** – something is wrong with the data pipeline. Investigate
   before training anything. Use the EDA utilities below (and add your own).

2. **Implement MLP-Mixer** – follow the architecture in Tolstikhin et al. (2021):
   "MLP-Mixer: An all-MLP Architecture for Vision"
   https://arxiv.org/pdf/2105.01601
   All TODOs are marked with  # TODO

3. **Complete the training & evaluation loop** – fill in `train_one_epoch`
   and `evaluate`.

4. **Compare to ResNet-18** – the baseline is already built; train both and
   plot the learning curves.

Quick-start
-----------
    # Step 1 – run EDA only, fix any data issues you find
    python main.py --eda-only

    # Step 2 – train both models
    python main.py --epochs 50

    # Step 3 – train only MLP-Mixer (skip baseline)
    python main.py --epochs 50 --no-resnet
"""

import argparse
import os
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
from torch.utils.data import DataLoader, random_split

# einops makes patch rearrangement concise — feel free to use it
try:
    from einops import rearrange
except ImportError:
    rearrange = None  # implement manually if unavailable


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
# Data loading   ← investigate this section carefully!
# ──────────────────────────────────────────────────────────────

# Per-channel normalisation constants (claimed to be CIFAR-10 statistics)
_NORM_MEAN = [0.485, 0.456, 0.406]
_NORM_STD  = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 32) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, test_transform) for CIFAR-10."""
    # Augmentation pipeline — suitable for training
    augmented = transforms.Compose([
        transforms.RandomCrop(image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(_NORM_MEAN, _NORM_STD),
    ])

    # Deterministic pipeline — suitable for evaluation
    deterministic = transforms.Compose([
        transforms.RandomCrop(image_size, padding=4),   # ← is this correct for eval?
        transforms.RandomHorizontalFlip(),               # ← is this correct for eval?
        transforms.ToTensor(),
        transforms.Normalize(_NORM_MEAN, _NORM_STD),
    ])

    return augmented, deterministic


def get_dataloaders(
    data_dir: str = "./data",
    image_size: int = 32,
    batch_size: int = 128,
    val_fraction: float = 0.1,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns ``(train_loader, val_loader, test_loader)`` for CIFAR-10.

    The official split is 50 000 training / 10 000 test images.
    ``val_fraction`` of training images are held out as a validation set.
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
# EDA utilities  — run these (and add your own) before training
# ──────────────────────────────────────────────────────────────


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Undo normalisation for visualisation (uses the constants above)."""
    mean = torch.tensor(_NORM_MEAN).view(3, 1, 1)
    std  = torch.tensor(_NORM_STD).view(3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def visualize_batch(loader: DataLoader, n: int = 16, title: str = "Batch") -> None:
    """Save a grid of images from a single batch (after transforms)."""
    images, labels = next(iter(loader))
    images = denormalize(images[:n])
    grid = torchvision.utils.make_grid(images, nrow=4)

    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    label_names = [CIFAR10_CLASSES[l] for l in labels[:n].tolist()]
    plt.title(f"{title}\n{label_names}")
    plt.axis("off")
    plt.tight_layout()
    fname = f"eda_{title.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=100)
    print(f"Saved {fname}")
    plt.close()


def check_dataset_stats(loader: DataLoader, split: str = "train") -> None:
    """
    Compute and print the per-channel mean and standard deviation of the
    *raw* (un-normalised) pixel values in ``loader``.

    Compare the output against ``_NORM_MEAN`` / ``_NORM_STD`` defined above.

    TODO: implement this function.
    Hint: accumulate per-channel sums and squared sums across all batches,
          then use the identity  Var(X) = E[X²] - E[X]²  to recover std.
          Remember to account for the fact that ToTensor() already maps
          pixels to [0, 1], so raw images are already in that range here.
    """
    raise NotImplementedError("TODO: implement check_dataset_stats")


def plot_label_distribution(loader: DataLoader, split: str = "train") -> None:
    """Bar-chart of class counts — useful for spotting imbalance or leakage."""
    counts = torch.zeros(NUM_CLASSES)
    for _, labels in loader:
        for lbl in labels:
            counts[lbl] += 1

    plt.figure(figsize=(9, 4))
    plt.bar(CIFAR10_CLASSES, counts.numpy())
    plt.title(f"Label distribution — {split}")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fname = f"eda_label_dist_{split}.png"
    plt.savefig(fname)
    print(f"Saved {fname}")
    plt.close()


# ──────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────

# ── MLP-Mixer ─────────────────────────────────────────────────
#
# Read Section 2 of the paper carefully before implementing.
#
# Architecture at a glance (Figure 1 in the paper):
#
#   Input image  →  split into S non-overlapping patches
#                →  per-patch linear projection  →  (B, S, C)
#                →  N × MixerLayer
#                →  LayerNorm  →  global average pool  →  (B, C)
#                →  Linear classifier  →  (B, num_classes)
#
# Each MixerLayer (Equation 1–4 in the paper):
#   y  = x  + W₂ · σ(W₁ · LN(x)ᵀ)ᵀ    [token mixing,   transpose so MLP sees S]
#   z  = y  + W₄ · σ(W₃ · LN(y))       [channel mixing, MLP sees C]
#
# Suggested default config for CIFAR-10  (Mixer-S/4 style):
#   patch_size=4  →  S = (32/4)² = 64 patches
#   hidden_dim=256, num_layers=8, token_mlp_dim=128, channel_mlp_dim=512


class MlpBlock(nn.Module):
    """Two-layer MLP: Linear → GELU → Linear, used in every Mixer layer."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        # TODO: build the two-layer MLP
        #   Linear(input_dim, hidden_dim) → GELU → Linear(hidden_dim, input_dim)
        raise NotImplementedError("TODO: implement MlpBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: forward pass
        raise NotImplementedError("TODO: implement MlpBlock.forward")


class MixerLayer(nn.Module):
    """
    One Mixer layer: token-mixing MLP followed by channel-mixing MLP,
    both with pre-LayerNorm and residual connections.

    Input/output shape: (B, S, C)  where S = num_patches, C = hidden_dim
    """

    def __init__(
        self,
        num_patches: int,
        hidden_dim: int,
        token_mlp_dim: int,
        channel_mlp_dim: int,
    ):
        super().__init__()
        # TODO: instantiate
        #   self.norm1, self.norm2  : LayerNorm over C
        #   self.token_mlp          : MlpBlock(num_patches, token_mlp_dim)
        #   self.channel_mlp        : MlpBlock(hidden_dim,  channel_mlp_dim)
        raise NotImplementedError("TODO: implement MixerLayer.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, S, C)  →  (B, S, C)"""
        # TODO:
        # Token mixing  – normalize, transpose to (B, C, S), apply MLP,
        #                 transpose back, add residual
        # Channel mixing – normalize, apply MLP, add residual
        raise NotImplementedError("TODO: implement MixerLayer.forward")


class MLPMixer(nn.Module):
    """
    Full MLP-Mixer model (Tolstikhin et al., 2021).

    Args:
        image_size      : spatial size of the (square) input image
        patch_size      : spatial size of each (square) patch; must divide image_size
        in_channels     : input channels (3 for RGB)
        num_classes     : number of output classes
        hidden_dim      : patch-embedding / per-token dimension C
        num_layers      : number of Mixer layers
        token_mlp_dim   : hidden width of the token-mixing MLP
        channel_mlp_dim : hidden width of the channel-mixing MLP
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
        num_patches = (image_size // patch_size) ** 2  # S in the paper

        # TODO:
        # 1. Patch embedding: project each flattened patch to hidden_dim.
        #    A Conv2d with kernel_size=patch_size and stride=patch_size is the
        #    canonical approach (equivalent to the per-patch linear in the paper).
        #
        # 2. A nn.Sequential (or nn.ModuleList) of `num_layers` MixerLayers.
        #
        # 3. Final LayerNorm over C, then nn.Linear(hidden_dim, num_classes).
        raise NotImplementedError("TODO: implement MLPMixer.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W)  →  logits: (B, num_classes)"""
        # TODO:
        # 1. Embed patches → (B, hidden_dim, H/P, W/P)
        #    Flatten spatial dims and transpose → (B, S, hidden_dim)
        #
        # 2. Pass through all MixerLayers.
        #
        # 3. LayerNorm → global average pool over the S dimension → (B, hidden_dim)
        #
        # 4. Classifier head → (B, num_classes)
        raise NotImplementedError("TODO: implement MLPMixer.forward")


# ── ResNet-18 baseline ────────────────────────────────────────

def build_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ResNet-18 (no pre-training) adapted for CIFAR-10's 32×32 inputs."""
    model = models.resnet18(weights=None)
    # Replace the 7×7/stride-2 stem with a CIFAR-friendly 3×3/stride-1 conv
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # image is already small — skip the max-pool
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
    scheduler=None,
) -> Dict[str, float]:
    """
    Run one full pass over ``loader`` in training mode.

    TODO: implement this function.

    Returns
    -------
    dict with keys ``'loss'`` (mean cross-entropy) and ``'acc'`` (top-1 accuracy
    as a fraction in [0, 1]).
    """
    model.train()
    # TODO:
    #   for images, labels in loader:
    #       move to device, zero_grad, forward, loss, backward, step
    #   track running loss and number of correct predictions
    raise NotImplementedError("TODO: implement train_one_epoch")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate ``model`` on ``loader`` without gradient computation.

    TODO: implement this function.

    Returns
    -------
    dict with keys ``'loss'`` and ``'acc'`` (same convention as train_one_epoch).
    """
    model.eval()
    # TODO: same structure as train_one_epoch but without backward / optimizer step
    raise NotImplementedError("TODO: implement evaluate")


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
    Full training loop with AdamW + cosine annealing.

    Saves the best checkpoint (by val accuracy) to ``{model_name}_best.pt``.
    Returns a history dict for plotting.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    history: Dict[str, list] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []
    }

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scheduler
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["acc"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(model.state_dict(), f"{model_name}_best.pt")

        print(
            f"[{model_name}] epoch {epoch:03d}/{epochs}  "
            f"train_loss={train_metrics['loss']:.4f}  "
            f"train_acc={train_metrics['acc']:.3f}  "
            f"val_loss={val_metrics['loss']:.4f}  "
            f"val_acc={val_metrics['acc']:.3f}"
        )

    return history


def plot_training_curves(
    histories: Dict[str, Dict],
    save_path: str = "training_curves.png",
) -> None:
    """Loss and accuracy curves for all trained models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"], label=f"{name} val", linestyle="--")
        axes[1].plot(h["train_acc"], label=f"{name} train")
        axes[1].plot(h["val_acc"], label=f"{name} val", linestyle="--")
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
    p.add_argument("--data-dir",     default="./data",  help="dataset download dir")
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch-size",   type=int,   default=128)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patch-size",   type=int,   default=4,
                   help="Patch size for MLP-Mixer (must divide 32)")
    p.add_argument("--hidden-dim",   type=int,   default=256)
    p.add_argument("--num-layers",   type=int,   default=8)
    p.add_argument("--no-resnet",    action="store_true",
                   help="Skip ResNet-18 baseline training")
    p.add_argument("--eda-only",     action="store_true",
                   help="Run EDA checks then exit — do this first!")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Data ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )

    # ── EDA — investigate before training! ────────────────────
    print("=== EDA ===")
    visualize_batch(train_loader, title="Train Batch")
    visualize_batch(val_loader,   title="Val Batch")
    visualize_batch(test_loader,  title="Test Batch")
    plot_label_distribution(train_loader, "train")
    plot_label_distribution(val_loader,   "val")
    plot_label_distribution(test_loader,  "test")
    check_dataset_stats(train_loader, "train")  # TODO: implement this first

    if args.eda_only:
        return

    histories: Dict[str, Dict] = {}

    # ── MLP-Mixer ─────────────────────────────────────────────
    print("\n=== Training MLP-Mixer ===")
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
    n_params = sum(p.numel() for p in mixer.parameters())
    print(f"MLP-Mixer parameters: {n_params:,}")

    histories["MLPMixer"] = train(
        mixer, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        model_name="mlpmixer",
    )
    mixer.load_state_dict(torch.load("mlpmixer_best.pt", map_location=device))
    test_metrics = evaluate(mixer, test_loader, nn.CrossEntropyLoss(), device)
    print(f"\nMLP-Mixer  test acc: {test_metrics['acc']:.4f}")

    # ── ResNet-18 baseline ────────────────────────────────────
    if not args.no_resnet:
        print("\n=== Training ResNet-18 baseline ===")
        resnet = build_resnet18(NUM_CLASSES).to(device)
        n_params = sum(p.numel() for p in resnet.parameters())
        print(f"ResNet-18 parameters: {n_params:,}")

        histories["ResNet18"] = train(
            resnet, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            model_name="resnet18",
        )
        resnet.load_state_dict(torch.load("resnet18_best.pt", map_location=device))
        test_metrics = evaluate(resnet, test_loader, nn.CrossEntropyLoss(), device)
        print(f"\nResNet-18  test acc: {test_metrics['acc']:.4f}")

    # ── Final comparison plot ─────────────────────────────────
    plot_training_curves(histories)


if __name__ == "__main__":
    main()
