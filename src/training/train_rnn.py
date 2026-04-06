import os
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset
from src.utils.vocab import build_vocab_from_iterator  # torchtext replacement

from src.models.rnn_text import RNNTextClassifier


@dataclass
class TrainConfig:
    dataset_name: str = "ag_news"
    text_field: str = "text"
    label_field: str = "label"
    batch_size: int = 128
    num_workers: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_epochs: int = 10
    max_length: int = 128
    min_freq: int = 2
    embed_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 1
    rnn_type: str = "lstm"
    bidirectional: bool = True
    dropout: float = 0.5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def yield_tokens(dataset, text_field: str):
    for example in dataset:
        yield example[text_field].split()


def build_vocab(train_dataset, cfg: TrainConfig):
    vocab = build_vocab_from_iterator(
        yield_tokens(train_dataset, cfg.text_field),
        specials=["<unk>", "<pad>"],
        min_freq=cfg.min_freq,
    )
    vocab.set_default_index(vocab["<unk>"])
    return vocab


def collate_batch(batch, vocab, cfg: TrainConfig):
    texts = [item[cfg.text_field] for item in batch]
    labels = torch.tensor([item[cfg.label_field] for item in batch], dtype=torch.long)

    tokenized = [t.split() for t in texts]
    token_ids = [torch.tensor(vocab(tokens), dtype=torch.long) for tokens in tokenized]

    lengths = torch.tensor([min(len(ids), cfg.max_length) for ids in token_ids], dtype=torch.long)

    padded = torch.full(
        (len(token_ids), cfg.max_length),
        fill_value=vocab["<pad>"],
        dtype=torch.long,
    )
    for i, ids in enumerate(token_ids):
        truncated = ids[: cfg.max_length]
        padded[i, : len(truncated)] = truncated

    return padded, lengths, labels


def get_dataloaders(cfg: TrainConfig):
    dataset = load_dataset(cfg.dataset_name)
    train_ds = dataset["train"]
    test_ds = dataset["test"]

    vocab = build_vocab(train_ds, cfg)

    def collate_fn(batch):
        inputs, lengths, labels = collate_batch(batch, vocab, cfg)
        return inputs, lengths, labels

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )

    return train_loader, test_loader, vocab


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

    for batch_idx, (inputs, lengths, labels) in enumerate(loader):
        inputs = inputs.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(inputs, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(logits, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Train Epoch {epoch}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, lengths, labels in loader:
        inputs = inputs.to(device)
        lengths = lengths.to(device)
        labels = labels.to(device)

        logits = model(inputs, lengths)
        loss = criterion(logits, labels)

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(logits, dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    cfg = TrainConfig()
    print("Using device:", cfg.device)

    train_loader, test_loader, vocab = get_dataloaders(cfg)

    model = RNNTextClassifier(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_classes=4,
        rnn_type=cfg.rnn_type,
        bidirectional=cfg.bidirectional,
        dropout=cfg.dropout,
        padding_idx=vocab["<pad>"],
    ).to(cfg.device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = 0.0
    for epoch in range(1, cfg.num_epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, epoch)
        val_loss, val_acc = evaluate(model, test_loader, criterion, cfg.device)
        print(
            f"Val Epoch {epoch}: Loss={val_loss:.4f}, Acc={val_acc:.4f} (best={best_acc:.4f})"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join("checkpoints", "rnn_agnews_best.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "acc": best_acc,
                "vocab": vocab.get_stoi(),
            }, save_path)
            print(f"Saved new best model to {save_path}")


if __name__ == "__main__":
    main()
