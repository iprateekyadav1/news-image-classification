import os
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.models.cnn_cifar10 import Cifar10CNN


@dataclass
class TrainConfig:
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_epochs: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def get_dataloaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """Prepare CIFAR-10 train/val dataloaders.

    We use standard data augmentations to improve generalization.
    """

    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010],
            ),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010],
            ),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=True, transform=transform_train
    )

    test_dataset = datasets.CIFAR10(
        root=cfg.data_dir, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Train Epoch {epoch}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    cfg = TrainConfig()
    os.makedirs(cfg.data_dir, exist_ok=True)

    print("Using device:", cfg.device)

    train_loader, test_loader = get_dataloaders(cfg)

    model = Cifar10CNN(num_classes=10).to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    best_acc = 0.0
    for epoch in range(1, cfg.num_epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch)
        val_loss, val_acc = evaluate(model, test_loader, criterion, cfg.device)
        print(
            f"Val Epoch {epoch}: Loss={val_loss:.4f}, Acc={val_acc:.4f} (best={best_acc:.4f})"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join("checkpoints", "cnn_cifar10_best.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "acc": best_acc}, save_path)
            print(f"Saved new best model to {save_path}")


if __name__ == "__main__":
    main()
