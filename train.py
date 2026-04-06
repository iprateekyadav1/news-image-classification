"""
Main training orchestrator — reads config.yaml, trains all three models sequentially,
saves best checkpoints, and writes logs/training_log.txt.

Usage:
    python train.py                   # train all models
    python train.py --model cnn       # train CNN only
    python train.py --model rnn       # train BiLSTM only
    python train.py --model transformer  # train DistilBERT only
    python train.py --config custom.yaml
"""
from __future__ import annotations

import argparse
import os
import random
from datetime import datetime
from typing import Optional, TextIO

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data import ag_news as ag_data
from src.data import cifar10 as cifar_data
from src.models.cnn_cifar10 import Cifar10CNN
from src.models.rnn_text import RNNTextClassifier
from src.models.transformer_text import TransformerTextClassifier
from src.utils.training_loop import (
    cnn_eval_epoch, cnn_train_epoch,
    rnn_eval_epoch, rnn_train_epoch,
    transformer_eval_epoch, transformer_train_epoch,
)


# ─── Helpers ──────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _log(f: Optional[TextIO], msg: str) -> None:
    print(msg)
    if f is not None:
        f.write(msg + "\n")
        f.flush()


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ─── CNN ──────────────────────────────────────────────────────────────────

def run_cnn_training(
    cfg: dict,
    log_f: Optional[TextIO] = None,
    subset_fraction: float = 1.0,
) -> None:
    c = cfg["cnn"]
    d = cfg["data"]
    device = _device()

    _log(log_f,
         f"\n=== CNN (CIFAR-10) === [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
         f"  device={device}")

    train_loader, val_loader, _ = cifar_data.get_dataloaders(
        data_dir=d["data_dir"],
        batch_size=c["batch_size"],
        num_workers=d["num_workers"],
        val_split=d["val_split"],
        seed=cfg["seed"],
        subset_fraction=subset_fraction,
    )

    model     = Cifar10CNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
    )

    ckpt_dir = cfg["checkpoints"]["dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, c["num_epochs"] + 1):
        tr_loss, tr_acc   = cnn_train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = cnn_eval_epoch(model, val_loader, criterion, device)
        msg = (
            f"  Epoch {epoch:>3}/{c['num_epochs']}"
            f" | train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}%"
            f" | val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            f" | best={best_acc*100:.2f}%"
        )
        _log(log_f, msg)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {"model_state_dict": model.state_dict(), "acc": best_acc},
                os.path.join(ckpt_dir, "cnn_cifar10_best.pth"),
            )

    _log(log_f, f"  -> CNN best val acc: {best_acc*100:.2f}%")


# ─── BiLSTM ───────────────────────────────────────────────────────────────

def run_rnn_training(
    cfg: dict,
    log_f: Optional[TextIO] = None,
    subset_fraction: float = 1.0,
) -> None:
    r = cfg["rnn"]
    d = cfg["data"]
    device = _device()

    _log(log_f,
         f"\n=== BiLSTM (AG News) === [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
         f"  device={device}")

    train_loader, val_loader, _, vocab = ag_data.get_rnn_dataloaders(
        batch_size=r["batch_size"],
        num_workers=d["num_workers"],
        val_split=d["val_split"],
        seed=cfg["seed"],
        subset_fraction=subset_fraction,
        max_length=r["max_length"],
        min_freq=r["min_freq"],
    )

    model = RNNTextClassifier(
        vocab_size=len(vocab),
        embed_dim=r["embed_dim"],
        hidden_dim=r["hidden_dim"],
        num_layers=r["num_layers"],
        num_classes=4,
        rnn_type=r["rnn_type"],
        bidirectional=r["bidirectional"],
        dropout=r["dropout"],
        padding_idx=vocab["<pad>"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"]
    )

    ckpt_dir = cfg["checkpoints"]["dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, r["num_epochs"] + 1):
        tr_loss, tr_acc   = rnn_train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = rnn_eval_epoch(model, val_loader, criterion, device)
        msg = (
            f"  Epoch {epoch:>3}/{r['num_epochs']}"
            f" | train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}%"
            f" | val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            f" | best={best_acc*100:.2f}%"
        )
        _log(log_f, msg)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "acc": best_acc,
                    "vocab_stoi": vocab.get_stoi(),
                    "rnn_config": dict(r),
                },
                os.path.join(ckpt_dir, "rnn_agnews_best.pth"),
            )

    _log(log_f, f"  -> BiLSTM best val acc: {best_acc*100:.2f}%")


# ─── Transformer ──────────────────────────────────────────────────────────

def run_transformer_training(
    cfg: dict,
    log_f: Optional[TextIO] = None,
    subset_fraction: float = 1.0,
) -> None:
    t = cfg["transformer"]
    d = cfg["data"]
    device = _device()

    if device == "cpu":
        _log(log_f,
             "  WARNING: DistilBERT on CPU is very slow (~hours for full training)."
             " GPU (CUDA) strongly recommended.")

    _log(log_f,
         f"\n=== DistilBERT (AG News) === [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
         f"  device={device}")

    # If config has a subset_fraction (e.g. for CPU memory limits), use it;
    # smoke_test.py overrides to a smaller fraction via the subset_fraction arg.
    cfg_subset = t.get("subset_fraction", 1.0)
    effective_subset = min(subset_fraction, cfg_subset)

    train_loader, val_loader, _ = ag_data.get_transformer_dataloaders(
        model_name=t["model_name"],
        batch_size=t["batch_size"],
        num_workers=d["num_workers"],
        val_split=d["val_split"],
        seed=cfg["seed"],
        subset_fraction=effective_subset,
        max_length=t["max_length"],
    )

    model = TransformerTextClassifier(
        model_name=t["model_name"], num_classes=4
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"]
    )

    ckpt_dir = cfg["checkpoints"]["dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, t["num_epochs"] + 1):
        tr_loss, tr_acc   = transformer_train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = transformer_eval_epoch(model, val_loader, criterion, device)
        msg = (
            f"  Epoch {epoch:>3}/{t['num_epochs']}"
            f" | train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}%"
            f" | val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            f" | best={best_acc*100:.2f}%"
        )
        _log(log_f, msg)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "acc": best_acc,
                    "transformer_config": dict(t),
                },
                os.path.join(ckpt_dir, "transformer_agnews_best.pth"),
            )

    _log(log_f, f"  -> DistilBERT best val acc: {best_acc*100:.2f}%")


# ─── Orchestrator ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN / BiLSTM / DistilBERT")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--model",
        choices=["cnn", "rnn", "transformer", "all"],
        default="all",
        help="Which model(s) to train",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    log_dir  = cfg["logs"]["dir"]
    ckpt_dir = cfg["checkpoints"]["dir"]
    os.makedirs(log_dir,  exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    log_path = os.path.join(log_dir, "training_log.txt")
    start    = datetime.now()

    print(f"Training started  : {start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device            : {_device()}")
    print(f"Seed              : {cfg['seed']}")
    print(f"Log               : {log_path}")
    print(f"Checkpoints       : {ckpt_dir}")

    with open(log_path, "a") as log_f:
        _log(log_f, f"# Training Log")
        _log(log_f, f"# Started : {start}")
        _log(log_f, f"# Seed    : {cfg['seed']}")
        _log(log_f, f"# Device  : {_device()}")

        if args.model in ("cnn", "all"):
            run_cnn_training(cfg, log_f=log_f)
        if args.model in ("rnn", "all"):
            run_rnn_training(cfg, log_f=log_f)
        if args.model in ("transformer", "all"):
            run_transformer_training(cfg, log_f=log_f)

        elapsed = datetime.now() - start
        _log(log_f, f"\n# Completed : {datetime.now()}  (elapsed {elapsed})")

    print(f"\nDone. Training log -> {log_path}")


if __name__ == "__main__":
    main()
