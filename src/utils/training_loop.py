"""Per-epoch train and eval functions for each model type (CNN / RNN / Transformer)."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


# ─── CNN ──────────────────────────────────────────────────────────────────

def cnn_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: str,
) -> Tuple[float, float]:
    model.train()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total


@torch.no_grad()
def cnn_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total


# ─── RNN ──────────────────────────────────────────────────────────────────

def rnn_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: str,
) -> Tuple[float, float]:
    model.train()
    total_loss = correct = total = 0
    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        labels    = labels.to(device)
        # lengths must stay on CPU for pack_padded_sequence
        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total


@torch.no_grad()
def rnn_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        labels    = labels.to(device)
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        total_loss += loss.item() * input_ids.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total


# ─── Transformer ──────────────────────────────────────────────────────────

def transformer_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: str,
) -> Tuple[float, float]:
    model.train()
    total_loss = correct = total = 0
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total


@torch.no_grad()
def transformer_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item() * input_ids.size(0)
        _, preds = logits.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()
    return total_loss / total, correct / total
