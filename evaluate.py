"""
Evaluate all trained models on their test sets.
Loads best checkpoints from checkpoints/ and reports accuracy, F1,
and per-class classification report.

Usage:
    python evaluate.py                   # evaluate all models
    python evaluate.py --model cnn
    python evaluate.py --model rnn
    python evaluate.py --model transformer
"""
from __future__ import annotations

import argparse
import os

import torch

from train import load_config, set_seed
from src.data import ag_news as ag_data
from src.data import cifar10 as cifar_data
from src.data.ag_news import AG_NEWS_CLASSES
from src.data.cifar10 import CLASSES as CIFAR_CLASSES
from src.models.cnn_cifar10 import Cifar10CNN
from src.models.rnn_text import RNNTextClassifier
from src.models.transformer_text import TransformerTextClassifier
from src.utils.metrics import (
    compute_metrics,
    get_cnn_predictions,
    get_rnn_predictions,
    get_transformer_predictions,
    print_classification_report,
)

_SEP = "=" * 64


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ─── CNN ──────────────────────────────────────────────────────────────────

def evaluate_cnn(cfg: dict) -> None:
    ckpt_path = os.path.join(cfg["checkpoints"]["dir"], "cnn_cifar10_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"[CNN] Checkpoint not found: {ckpt_path}\n      Run: python train.py --model cnn")
        return

    device = _device()
    print(f"\n{_SEP}")
    print(f"CNN (CIFAR-10) — Test Set Evaluation   device={device}")
    print(_SEP)

    _, _, test_loader = cifar_data.get_dataloaders(
        data_dir=cfg["data"]["data_dir"],
        batch_size=cfg["cnn"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        val_split=cfg["data"]["val_split"],
        seed=cfg["seed"],
    )

    model = Cifar10CNN(num_classes=10).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    preds, labels = get_cnn_predictions(model, test_loader, device)
    metrics       = compute_metrics(preds, labels, CIFAR_CLASSES)

    print(f"Test Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"F1 (macro)    : {metrics['f1_macro']*100:.2f}%")
    print(f"F1 (weighted) : {metrics['f1_weighted']*100:.2f}%")
    print(f"Best val acc  : {ckpt['acc']*100:.2f}%  (from checkpoint)\n")
    print_classification_report(preds, labels, CIFAR_CLASSES)


# ─── BiLSTM ───────────────────────────────────────────────────────────────

def evaluate_rnn(cfg: dict) -> None:
    ckpt_path = os.path.join(cfg["checkpoints"]["dir"], "rnn_agnews_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"[RNN] Checkpoint not found: {ckpt_path}\n      Run: python train.py --model rnn")
        return

    device = _device()
    print(f"\n{_SEP}")
    print(f"BiLSTM (AG News) — Test Set Evaluation   device={device}")
    print(_SEP)

    r = cfg["rnn"]
    # Rebuild vocab from training data using same seed (produces identical vocab)
    _, _, test_loader, vocab = ag_data.get_rnn_dataloaders(
        batch_size=r["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        val_split=cfg["data"]["val_split"],
        seed=cfg["seed"],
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
        dropout=0.0,         # disable dropout at evaluation time
        padding_idx=vocab["<pad>"],
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    preds, labels = get_rnn_predictions(model, test_loader, device)
    metrics       = compute_metrics(preds, labels, AG_NEWS_CLASSES)

    print(f"Test Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"F1 (macro)    : {metrics['f1_macro']*100:.2f}%")
    print(f"F1 (weighted) : {metrics['f1_weighted']*100:.2f}%")
    print(f"Best val acc  : {ckpt['acc']*100:.2f}%  (from checkpoint)\n")
    print_classification_report(preds, labels, AG_NEWS_CLASSES)


# ─── DistilBERT ───────────────────────────────────────────────────────────

def evaluate_transformer(cfg: dict) -> None:
    ckpt_path = os.path.join(cfg["checkpoints"]["dir"], "transformer_agnews_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"[Transformer] Checkpoint not found: {ckpt_path}\n"
              "              Run: python train.py --model transformer")
        return

    device = _device()
    print(f"\n{_SEP}")
    print(f"DistilBERT (AG News) — Test Set Evaluation   device={device}")
    print(_SEP)

    t = cfg["transformer"]
    _, _, test_loader = ag_data.get_transformer_dataloaders(
        model_name=t["model_name"],
        batch_size=t["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        val_split=cfg["data"]["val_split"],
        seed=cfg["seed"],
        max_length=t["max_length"],
    )

    model = TransformerTextClassifier(model_name=t["model_name"], num_classes=4).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    preds, labels = get_transformer_predictions(model, test_loader, device)
    metrics       = compute_metrics(preds, labels, AG_NEWS_CLASSES)

    print(f"Test Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"F1 (macro)    : {metrics['f1_macro']*100:.2f}%")
    print(f"F1 (weighted) : {metrics['f1_weighted']*100:.2f}%")
    print(f"Best val acc  : {ckpt['acc']*100:.2f}%  (from checkpoint)\n")
    print_classification_report(preds, labels, AG_NEWS_CLASSES)


# ─── Entry point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--model",
        choices=["cnn", "rnn", "transformer", "all"],
        default="all",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    if args.model in ("cnn", "all"):
        evaluate_cnn(cfg)
    if args.model in ("rnn", "all"):
        evaluate_rnn(cfg)
    if args.model in ("transformer", "all"):
        evaluate_transformer(cfg)


if __name__ == "__main__":
    main()
