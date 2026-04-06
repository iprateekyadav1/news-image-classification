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

import io
import json
import os
import sys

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

    with torch.no_grad():
        logits = cnn_model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze(0).tolist()

    results = [
        {"class": cls, "confidence": round(p * 100, 2)}
        for cls, p in zip(CIFAR_CLASSES, probs)
    ]
    results.sort(key=lambda x: x["confidence"], reverse=True)

    return jsonify({
        "top": results[0],
        "all": results,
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

        with torch.no_grad():
            logits = rnn_model(input_ids, lengths)
            probs  = F.softmax(logits, dim=1).squeeze(0).tolist()

        response["bilstm"] = [
            {"class": cls, "confidence": round(p * 100, 2)}
            for cls, p in zip(AG_CLASSES, probs)
        ]
    else:
        response["bilstm"] = None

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

        with torch.no_grad():
            logits = transformer_model(input_ids, attention_mask)
            probs  = F.softmax(logits, dim=1).squeeze(0).tolist()

        response["distilbert"] = [
            {"class": cls, "confidence": round(p * 100, 2)}
            for cls, p in zip(AG_CLASSES, probs)
        ]
    else:
        response["distilbert"] = None

    if response["bilstm"] is None and response["distilbert"] is None:
        return jsonify({"error": "No text models loaded"}), 503

    return jsonify(response)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _load_all_models()
    app.run(debug=False, host="0.0.0.0", port=5000)
