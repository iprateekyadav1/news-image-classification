import torch
import torch.nn as nn
import torch.nn.functional as F


class Cifar10CNN(nn.Module):
    """Simple but non-trivial CNN for CIFAR-10.

    Architecture (roughly):
    - Conv(3, 32) → Conv(32, 32) → MaxPool
    - Conv(32, 64) → Conv(64, 64) → MaxPool
    - Conv(64, 128) → MaxPool
    - FC → FC → 10 classes

    This is intentionally small enough to train on a single GPU/CPU,
    but expressive enough to talk about in interviews.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # Quick sanity check
    model = Cifar10CNN(num_classes=10)
    dummy = torch.randn(8, 3, 32, 32)
    out = model(dummy)
    print("Output shape:", out.shape)  # (8, 10)
