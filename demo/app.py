"""
Interactive demo Flask app for the resume deep learning project.

Serves three models:
  - CNN (CIFAR-10 image classification)
  - BiLSTM (AG News text classification)
  - DistilBERT (AG News text classification)

Usage (from project root):
    python save_vocab.py          # one-time vocab build
    python demo/app.py            # start server at http://localhost:5000
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
import threading

import numpy as np
import torch
import torch.nn.functional as F

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import transforms

from src.models.cnn_cifar10 import Cifar10CNN
from src.models.rnn_text import RNNTextClassifier
from src.models.transformer_text import TransformerTextClassifier
from src.utils.vocab import SimpleVocab
from train import load_config

# ─── Constants ───────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
cfg = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

CKPT_DIR = os.path.join(PROJECT_ROOT, cfg["checkpoints"]["dir"])
DEVICE = "cpu"

CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
AG_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

MODEL_PARAMS = {
    "cnn":        1_200_000,
    "bilstm":     8_400_000,
    "distilbert": 66_400_000,
}

CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD  = [0.2470, 0.2435, 0.2616]

cifar_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])

# ─── Model singletons ────────────────────────────────────────────────────────

cnn_model:         Cifar10CNN | None            = None
rnn_model:         RNNTextClassifier | None     = None
transformer_model: TransformerTextClassifier | None = None
rnn_vocab:         SimpleVocab | None           = None
distilbert_tokenizer                            = None
rnn_max_length:    int = cfg["rnn"]["max_length"]
cifar_test_dataset                              = None


def _load_all_models() -> None:
    global cnn_model, rnn_model, transformer_model, rnn_vocab, distilbert_tokenizer, cifar_test_dataset

    # ── CNN ──────────────────────────────────────────────────────────────────
    cnn_path = os.path.join(CKPT_DIR, "cnn_cifar10_best.pth")
    if os.path.exists(cnn_path):
        print("Loading CNN...", flush=True)
        m = Cifar10CNN(num_classes=10).to(DEVICE)
        ckpt = torch.load(cnn_path, map_location=DEVICE)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        cnn_model = m
        print(f"  CNN loaded  (val_acc={ckpt['acc']*100:.2f}%)", flush=True)
    else:
        print(f"  CNN checkpoint not found: {cnn_path}", flush=True)

    # ── Vocab ─────────────────────────────────────────────────────────────────
    vocab_path = os.path.join(CKPT_DIR, "vocab.json")
    if os.path.exists(vocab_path):
        print("Loading vocab...", flush=True)
        with open(vocab_path, encoding="utf-8") as f:
            stoi = json.load(f)
        rnn_vocab = SimpleVocab(stoi, default_index=stoi.get("<unk>", 0))
        print(f"  Vocab loaded  ({len(rnn_vocab):,} tokens)", flush=True)
    else:
        print(
            "  vocab.json not found — run  python save_vocab.py  first.\n"
            "  BiLSTM will be unavailable until then.",
            flush=True,
        )

    # ── BiLSTM ───────────────────────────────────────────────────────────────
    rnn_path = os.path.join(CKPT_DIR, "rnn_agnews_best.pth")
    if rnn_vocab is not None and os.path.exists(rnn_path):
        print("Loading BiLSTM...", flush=True)
        r = cfg["rnn"]
        m = RNNTextClassifier(
            vocab_size=len(rnn_vocab),
            embed_dim=r["embed_dim"],
            hidden_dim=r["hidden_dim"],
            num_layers=r["num_layers"],
            num_classes=4,
            rnn_type=r["rnn_type"],
            bidirectional=r["bidirectional"],
            dropout=0.0,
            padding_idx=rnn_vocab["<pad>"],
        ).to(DEVICE)
        ckpt = torch.load(rnn_path, map_location=DEVICE)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        rnn_model = m
        print(f"  BiLSTM loaded  (val_acc={ckpt['acc']*100:.2f}%)", flush=True)
    elif not os.path.exists(rnn_path):
        print(f"  BiLSTM checkpoint not found: {rnn_path}", flush=True)

    # ── DistilBERT ───────────────────────────────────────────────────────────
    transformer_path = os.path.join(CKPT_DIR, "transformer_agnews_best.pth")
    if os.path.exists(transformer_path):
        print("Loading DistilBERT...", flush=True)
        from transformers import AutoTokenizer
        t = cfg["transformer"]
        distilbert_tokenizer = AutoTokenizer.from_pretrained(t["model_name"])
        m = TransformerTextClassifier(model_name=t["model_name"], num_classes=4).to(DEVICE)
        ckpt = torch.load(transformer_path, map_location=DEVICE)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        transformer_model = m
        print(f"  DistilBERT loaded  (val_acc={ckpt['acc']*100:.2f}%)", flush=True)
    else:
        print(
            f"  DistilBERT checkpoint not found — training still in progress.",
            flush=True,
        )

    # ── CIFAR-10 test samples (for /sample-image endpoint) ───────────────────
    try:
        from torchvision.datasets import CIFAR10
        data_dir = os.path.join(PROJECT_ROOT, cfg["data"]["data_dir"])
        cifar_test_dataset = CIFAR10(root=data_dir, train=False, download=False)
        print(f"  CIFAR-10 test set cached  ({len(cifar_test_dataset):,} samples)", flush=True)
    except Exception as e:
        print(f"  CIFAR-10 test samples unavailable: {e}", flush=True)

    print("\nAll available models loaded. Starting server...\n", flush=True)


# ─── Flask app ───────────────────────────────────────────────────────────────

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    """Returns which models are currently loaded."""
    return jsonify({
        "cnn":         cnn_model is not None,
        "bilstm":      rnn_model is not None,
        "distilbert":  transformer_model is not None,
        "params":      MODEL_PARAMS,
        "classes": {
            "cifar10": CIFAR_CLASSES,
            "agnews":  AG_CLASSES,
        },
    })


@app.route("/sample-image")
def sample_image():
    """Return a random CIFAR-10 test image as JPEG with its true label in a header."""
    import random
    from flask import Response
    if cifar_test_dataset is None:
        return jsonify({"error": "Sample images not available"}), 503
    idx = random.randint(0, len(cifar_test_dataset) - 1)
    img, label = cifar_test_dataset[idx]  # img is a PIL Image
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return Response(
        buf.read(),
        mimetype="image/jpeg",
        headers={"X-True-Label": CIFAR_CLASSES[label]},
    )


@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.route("/predict/image", methods=["POST"])
def predict_image():
    if cnn_model is None:
        return jsonify({"error": "CNN model not loaded"}), 503

    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided"}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot read image: {e}"}), 400

    tensor = cifar_transform(img).unsqueeze(0).to(DEVICE)  # (1, 3, 32, 32)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = cnn_model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze(0).tolist()
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    results = [
        {"class": cls, "confidence": round(p * 100, 2)}
        for cls, p in zip(CIFAR_CLASSES, probs)
    ]
    results.sort(key=lambda x: x["confidence"], reverse=True)

    return jsonify({
        "top": results[0],
        "all": results,
        "inference_ms": inference_ms,
    })


def _check_input_warnings(text: str) -> list[str]:
    """Return a list of warning strings for edge-case inputs."""
    warnings = []
    tokens = text.split()

    # Too short
    if len(tokens) < 3:
        warnings.append("Input is very short — results may be unreliable. Try a full sentence.")

    # Non-English heuristic: >30% non-ASCII characters
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if len(text) > 0 and non_ascii / len(text) > 0.30:
        warnings.append("Non-English text detected — models were trained on English only; output may be random.")

    # Emoji-only / no real words: all tokens are non-ASCII
    real_words = [t for t in tokens if any(c.isalpha() and ord(c) < 128 for c in t)]
    if len(tokens) > 0 and len(real_words) == 0:
        warnings.append("No English words found — please enter a news headline or article text.")

    # Keyword flooding: one token makes up >50% of all tokens
    if len(tokens) >= 5:
        from collections import Counter
        most_common_count = Counter(t.lower() for t in tokens).most_common(1)[0][1]
        if most_common_count / len(tokens) > 0.5:
            warnings.append("Repetitive input detected - confidence scores may be artificially high.")

    return warnings


@app.route("/predict/text", methods=["POST"])
def predict_text():
    data = request.get_json(force=True)
    text = (data or {}).get("text", "").strip()

    if not text:
        return jsonify({"error": "Please enter some text before classifying."}), 400

    tokens = text.split()
    real_words = [t for t in tokens if any(c.isalpha() and ord(c) < 128 for c in t)]
    if len(real_words) == 0:
        return jsonify({"error": "No English words found — please enter a news headline or article text."}), 400

    warnings = _check_input_warnings(text)
    response: dict = {"warnings": warnings}

    # ── BiLSTM ───────────────────────────────────────────────────────────────
    if rnn_model is not None and rnn_vocab is not None:
        tokens = text.split()
        ids    = rnn_vocab(tokens)
        ids    = ids[:rnn_max_length]
        pad    = [rnn_vocab["<pad>"]] * (rnn_max_length - len(ids))
        ids    = ids + pad

        input_ids = torch.tensor([ids], dtype=torch.long).to(DEVICE)
        lengths   = torch.tensor([min(len(tokens), rnn_max_length)], dtype=torch.long)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = rnn_model(input_ids, lengths)
            probs  = F.softmax(logits, dim=1).squeeze(0).tolist()
        response["bilstm_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        response["bilstm"] = [
            {"class": cls, "confidence": round(p * 100, 2)}
            for cls, p in zip(AG_CLASSES, probs)
        ]
    else:
        response["bilstm"] = None
        response["bilstm_ms"] = None

    # ── DistilBERT ───────────────────────────────────────────────────────────
    if transformer_model is not None and distilbert_tokenizer is not None:
        t = cfg["transformer"]
        enc = distilbert_tokenizer(
            text,
            truncation=True,
            max_length=t["max_length"],
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = transformer_model(input_ids, attention_mask)
            probs  = F.softmax(logits, dim=1).squeeze(0).tolist()
        response["distilbert_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        response["distilbert"] = [
            {"class": cls, "confidence": round(p * 100, 2)}
            for cls, p in zip(AG_CLASSES, probs)
        ]
    else:
        response["distilbert"] = None
        response["distilbert_ms"] = None

    if response["bilstm"] is None and response["distilbert"] is None:
        return jsonify({"error": "No text models loaded"}), 503

    return jsonify(response)


# ─── GradCAM ─────────────────────────────────────────────────────────────────

@app.route("/gradcam", methods=["POST"])
def gradcam():
    """Return a GradCAM heatmap for the uploaded image (CNN)."""
    if cnn_model is None:
        return jsonify({"error": "CNN not loaded"}), 503

    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided"}), 400

    try:
        img_pil = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot read image: {e}"}), 400

    tensor = cifar_transform(img_pil).unsqueeze(0).to(DEVICE)

    activations: dict = {}
    gradients: dict   = {}

    def _fwd_hook(module, inp, out):
        activations["feat"] = out

    def _bwd_hook(module, grad_in, grad_out):
        gradients["feat"] = grad_out[0]

    # Last conv layer: features[14] = Conv2d(64, 128)
    target_layer = cnn_model.features[14]
    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    cnn_model.zero_grad()
    with torch.enable_grad():
        logits = cnn_model(tensor)
        pred   = logits.argmax(dim=1).item()
        logits[0, pred].backward()

    h_fwd.remove()
    h_bwd.remove()

    feats   = activations["feat"]          # (1, 128, 4, 4)
    grads   = gradients["feat"]            # (1, 128, 4, 4)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, 128, 1, 1)
    cam     = F.relu((weights * feats).sum(dim=1, keepdim=True))  # (1, 1, 4, 4)

    cam_min, cam_max = cam.min(), cam.max()
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)

    cam_up = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
    c = cam_up.squeeze().detach().cpu().numpy()  # (32, 32) in [0, 1]

    # Jet colormap approximation
    r = np.clip(1.5 - np.abs(4 * c - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * c - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * c - 1), 0, 1)
    cam_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(cam_rgb).save(buf, format="PNG")
    buf.seek(0)

    return jsonify({
        "gradcam":         base64.b64encode(buf.read()).decode(),
        "predicted_class": CIFAR_CLASSES[pred],
    })


# ─── DistilBERT Attention ─────────────────────────────────────────────────────

@app.route("/attention", methods=["POST"])
def attention():
    """Return per-token attention scores from DistilBERT (averaged across layers + heads)."""
    if transformer_model is None or distilbert_tokenizer is None:
        return jsonify({"error": "DistilBERT not loaded"}), 503

    data = request.get_json(force=True)
    text = (data or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    t_cfg = cfg["transformer"]
    enc = distilbert_tokenizer(
        text,
        truncation=True,
        max_length=t_cfg["max_length"],
        padding="max_length",
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    actual_len     = int(attention_mask[0].sum().item())

    with torch.no_grad():
        outputs = transformer_model.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )

    # attentions: tuple of 6 tensors, each (1, n_heads, seq, seq)
    # Average across layers and heads; take CLS row → importance per token
    attn = torch.stack(outputs.attentions, dim=0)   # (6, 1, 12, 128, 128)
    attn = attn.mean(dim=(0, 2))                     # (1, 128, 128)
    cls_attn = attn[0, 0, :actual_len]               # (actual_len,)

    cls_attn = cls_attn / (cls_attn.max() + 1e-8)

    tokens = distilbert_tokenizer.convert_ids_to_tokens(
        input_ids[0].tolist()
    )[:actual_len]

    return jsonify({
        "tokens": tokens,
        "scores": [round(float(s), 4) for s in cls_attn.tolist()],
    })


# ─── Training Curves ──────────────────────────────────────────────────────────

@app.route("/training-curves")
def training_curves():
    """Parse training_log.txt and return per-epoch loss/accuracy for all models."""
    log_path = os.path.join(PROJECT_ROOT, cfg["logs"]["dir"], "training_log.txt")
    if not os.path.exists(log_path):
        return jsonify({"error": "Training log not found"}), 404

    with open(log_path, encoding="utf-8", errors="replace") as f:
        content = f.read()

    pat = re.compile(
        r"Epoch\s+(\d+)/(\d+)\s+\|"
        r"\s+train_loss=([\d.]+)\s+train_acc=([\d.]+)%"
        r"\s+\|\s+val_loss=([\d.]+)\s+val_acc=([\d.]+)%"
    )

    cnn_map: dict   = {}
    bilstm_map: dict = {}
    bert_map: dict  = {}

    for epoch, total, tl, ta, vl, va in pat.findall(content):
        epoch, total = int(epoch), int(total)
        entry = {
            "epoch": epoch,
            "train_loss": round(float(tl), 4),
            "train_acc":  round(float(ta), 2),
            "val_loss":   round(float(vl), 4),
            "val_acc":    round(float(va), 2),
        }
        if total == 20:
            cnn_map[epoch] = entry
        elif total == 10:
            bilstm_map[epoch] = entry
        elif total == 3:
            bert_map[epoch] = entry

    def _sort(d: dict) -> list:
        return [d[k] for k in sorted(d)]

    return jsonify({
        "cnn":       _sort(cnn_map),
        "bilstm":    _sort(bilstm_map),
        "distilbert": _sort(bert_map),
    })


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

@app.route("/evaluate/<model_name>")
def evaluate_model(model_name):
    """Compute confusion matrix on the test set for the requested model."""
    from src.data import cifar10 as cifar_data
    from src.data import ag_news  as ag_data

    d = cfg["data"]

    if model_name == "cnn":
        if cnn_model is None:
            return jsonify({"error": "CNN not loaded"}), 503
        _, _, test_loader = cifar_data.get_dataloaders(
            data_dir=os.path.join(PROJECT_ROOT, d["data_dir"]),
            batch_size=128, num_workers=0, val_split=d["val_split"], seed=cfg["seed"],
        )
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in test_loader:
                preds = cnn_model(imgs.to(DEVICE)).argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.tolist())
        classes = CIFAR_CLASSES

    elif model_name in ("bilstm", "distilbert"):
        if model_name == "bilstm" and (rnn_model is None or rnn_vocab is None):
            return jsonify({"error": "BiLSTM not loaded"}), 503
        if model_name == "distilbert" and (transformer_model is None or distilbert_tokenizer is None):
            return jsonify({"error": "DistilBERT not loaded"}), 503

        r_cfg = cfg["rnn"]
        _, _, test_loader, _ = ag_data.get_rnn_dataloaders(
            batch_size=128, num_workers=0, val_split=d["val_split"],
            seed=cfg["seed"], max_length=r_cfg["max_length"], min_freq=r_cfg["min_freq"],
        )
        all_preds, all_labels = [], []

        if model_name == "bilstm":
            with torch.no_grad():
                for ids, lengths, labels in test_loader:
                    preds = rnn_model(ids.to(DEVICE), lengths).argmax(dim=1).cpu().tolist()
                    all_preds.extend(preds)
                    all_labels.extend(labels.tolist())
        else:
            t_cfg = cfg["transformer"]
            _, _, test_loader = ag_data.get_transformer_dataloaders(
                model_name=t_cfg["model_name"], batch_size=32,
                num_workers=0, val_split=d["val_split"], seed=cfg["seed"],
                subset_fraction=0.1, max_length=t_cfg["max_length"],
            )
            with torch.no_grad():
                for batch in test_loader:
                    inp = batch["input_ids"].to(DEVICE)
                    msk = batch["attention_mask"].to(DEVICE)
                    lbl = batch["labels"].tolist()
                    preds = transformer_model(inp, msk).argmax(dim=1).cpu().tolist()
                    all_preds.extend(preds)
                    all_labels.extend(lbl)
        classes = AG_CLASSES
    else:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400

    # Build confusion matrix
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]
    for true, pred in zip(all_labels, all_preds):
        matrix[true][pred] += 1

    total = len(all_labels)
    correct = sum(matrix[i][i] for i in range(n))

    return jsonify({
        "model":    model_name,
        "classes":  classes,
        "matrix":   matrix,
        "accuracy": round(correct / total * 100, 2),
        "total":    total,
    })


# ─── Batch Text Classification ───────────────────────────────────────────────

@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Classify up to 10 texts at once. Returns per-text BiLSTM + DistilBERT predictions."""
    data  = request.get_json(force=True)
    texts = (data or {}).get("texts", [])
    if not texts or not isinstance(texts, list):
        return jsonify({"error": "Provide a JSON array of texts under 'texts'"}), 400
    texts = [str(t).strip() for t in texts[:10] if str(t).strip()]
    if not texts:
        return jsonify({"error": "No valid texts provided"}), 400

    results = []
    for text in texts:
        row: dict = {"text": text, "bilstm": None, "distilbert": None}

        if rnn_model is not None and rnn_vocab is not None:
            tokens = text.split()
            ids    = rnn_vocab(tokens)[:rnn_max_length]
            ids   += [rnn_vocab["<pad>"]] * (rnn_max_length - len(ids))
            inp    = torch.tensor([ids], dtype=torch.long).to(DEVICE)
            lens   = torch.tensor([min(len(tokens), rnn_max_length)], dtype=torch.long)
            with torch.no_grad():
                probs = F.softmax(rnn_model(inp, lens), dim=1).squeeze(0).tolist()
            top = max(zip(AG_CLASSES, probs), key=lambda x: x[1])
            row["bilstm"] = {"top": top[0], "confidence": round(top[1] * 100, 2),
                             "all": [{"class": c, "confidence": round(p * 100, 2)}
                                     for c, p in zip(AG_CLASSES, probs)]}

        if transformer_model is not None and distilbert_tokenizer is not None:
            t_cfg = cfg["transformer"]
            enc   = distilbert_tokenizer(text, truncation=True, max_length=t_cfg["max_length"],
                                         padding="max_length", return_tensors="pt")
            with torch.no_grad():
                probs = F.softmax(
                    transformer_model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)),
                    dim=1).squeeze(0).tolist()
            top = max(zip(AG_CLASSES, probs), key=lambda x: x[1])
            row["distilbert"] = {"top": top[0], "confidence": round(top[1] * 100, 2),
                                 "all": [{"class": c, "confidence": round(p * 100, 2)}
                                         for c, p in zip(AG_CLASSES, probs)]}
        results.append(row)

    return jsonify({"results": results})


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _load_all_models()
    app.run(debug=False, host="0.0.0.0", port=5000)
