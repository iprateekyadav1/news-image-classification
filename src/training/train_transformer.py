import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

from src.models.transformer_text import TransformerTextClassifier


@dataclass
class TrainConfig:
    dataset_name: str = "ag_news"
    text_field: str = "text"
    label_field: str = "label"
    model_name: str = "distilbert-base-uncased"
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    max_length: int = 128
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def tokenize_function(example, tokenizer: AutoTokenizer, cfg: TrainConfig):
    return tokenizer(
        example[cfg.text_field],
        truncation=True,
        max_length=cfg.max_length,
        padding="max_length",
    )


def get_dataloaders(cfg: TrainConfig, tokenizer: AutoTokenizer):
    dataset = load_dataset(cfg.dataset_name)

    def tok_fn(batch):
        return tokenizer(
            batch[cfg.text_field],
            truncation=True,
            max_length=cfg.max_length,
            padding="max_length",
        )

    encoded = dataset.map(tok_fn, batched=True)

    encoded = encoded.rename_column(cfg.label_field, "labels")
    encoded.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    train_ds = encoded["train"]
    test_ds = encoded["test"]

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    return train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * input_ids.size(0)
        _, preds = torch.max(logits, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Train Epoch {epoch}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        running_loss += loss.item() * input_ids.size(0)
        _, preds = torch.max(logits, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    cfg = TrainConfig()
    print("Using device:", cfg.device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_loader, test_loader = get_dataloaders(cfg, tokenizer)

    model = TransformerTextClassifier(
        model_name=cfg.model_name,
        num_classes=4,
    ).to(cfg.device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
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
            save_path = os.path.join("checkpoints", "transformer_agnews_best.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "acc": best_acc,
            }, save_path)
            print(f"Saved new best model to {save_path}")


if __name__ == "__main__":
    main()
