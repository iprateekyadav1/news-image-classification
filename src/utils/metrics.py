"""Evaluation metrics: accuracy, F1, confusion matrix, per-prediction helpers."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ─── Aggregate metrics ────────────────────────────────────────────────────

def compute_metrics(
    preds: List[int],
    labels: List[int],
    class_names: Optional[List[str]] = None,
) -> dict:
    """Return a dict with accuracy, macro/weighted F1, per-class F1, and CM."""
    acc = accuracy_score(labels, preds)
    f1_macro = float(f1_score(labels, preds, average="macro", zero_division=0))
    f1_weighted = float(f1_score(labels, preds, average="weighted", zero_division=0))
    f1_per_class = f1_score(labels, preds, average=None, zero_division=0).tolist()
    cm = confusion_matrix(labels, preds).tolist()
    return {
        "accuracy": float(acc),
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_per_class": f1_per_class,
        "confusion_matrix": cm,
    }


def print_classification_report(
    preds: List[int],
    labels: List[int],
    class_names: Optional[List[str]] = None,
) -> None:
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))


# ─── Prediction collectors ────────────────────────────────────────────────

@torch.no_grad()
def get_cnn_predictions(
    model: nn.Module, loader, device: str
) -> Tuple[List[int], List[int]]:
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        _, preds = model(images).max(1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
    return all_preds, all_labels


@torch.no_grad()
def get_rnn_predictions(
    model: nn.Module, loader, device: str
) -> Tuple[List[int], List[int]]:
    model.eval()
    all_preds, all_labels = [], []
    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        _, preds = model(input_ids, lengths).max(1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
    return all_preds, all_labels


@torch.no_grad()
def get_transformer_predictions(
    model: nn.Module, loader, device: str
) -> Tuple[List[int], List[int]]:
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"]
        _, preds = model(input_ids, attention_mask).max(1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
    return all_preds, all_labels
