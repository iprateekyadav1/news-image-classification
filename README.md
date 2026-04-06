# News & Image Classification

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

A B.Tech final-year deep learning project comparing three model architectures — **CNN**, **BiLSTM**, and **DistilBERT** — on real-world benchmark datasets, with a live interactive web demo.

---

## Results

| Model | Architecture | Dataset | Test Accuracy | Parameters |
|-------|-------------|---------|:------------:|:----------:|
| CNN | VGG-style (3 conv blocks) | CIFAR-10 (10-class image) | **81.68%** | ~1.2M |
| BiLSTM | Bidirectional LSTM | AG News (4-class text) | **91.24%** | ~8M |
| DistilBERT | Fine-tuned Transformer | AG News (4-class text) | **91.67%** | 66M |

> All models trained on CPU. DistilBERT trained on 10% subset (~10,200 examples) due to hardware constraints.

---

## Features

- **Interactive web demo** — drag-drop CNN image classifier + side-by-side BiLSTM vs DistilBERT text classifier
- **Random CIFAR-10 sample loader** — one-click test with real dataset images and ground-truth labels
- **Radar chart** — visual confidence comparison between BiLSTM and DistilBERT per category
- **Input validation** — warns on short text, non-English input, emoji-only, and keyword flooding
- **Animated Cyberpunk HUD UI** — neural network canvas background, neon glow, scanline overlay
- **Animated benchmark counters** — scroll-triggered accuracy animations
- **Custom 404 page** — styled to match the site theme

---

## Demo

```bash
# 1. Build vocab (one-time, ~2 min)
python save_vocab.py

# 2. Start the Flask server
python demo/app.py

# 3. Open in browser
# http://localhost:5000
```

The server loads all three models at startup (~15–20s on CPU), then serves predictions in real-time.

---

## Architecture

### CNN — CIFAR-10 Image Classification

```
Input (3×32×32)
  └─ Conv(3→64, 3×3) → BN → ReLU → Conv(64→64, 3×3) → BN → ReLU → MaxPool(2×2)
  └─ Conv(64→128, 3×3) → BN → ReLU → Conv(128→128, 3×3) → BN → ReLU → MaxPool(2×2)
  └─ Conv(128→256, 3×3) → BN → ReLU → Conv(256→256, 3×3) → BN → ReLU → MaxPool(2×2)
  └─ Flatten → FC(1024→256) → ReLU → Dropout(0.5) → FC(256→10)
  └─ Output: 10-class softmax
```

- Batch Normalization after every convolution for stable training
- Dropout(0.5) before the final classifier to reduce overfitting
- Adam optimizer, lr=1e-3, weight_decay=1e-4, 20 epochs

### BiLSTM — AG News Text Classification

```
Input tokens (max_len=128)
  └─ Embedding(84,524 vocab → 100d)
  └─ Bidirectional LSTM(100d → 128d hidden, 1 layer)
  └─ Last hidden state concat [fwd; bwd] → 256d
  └─ FC(256→4)
  └─ Output: 4-class softmax (World / Sports / Business / Sci-Tech)
```

- Custom vocabulary built from AG News training split (min_freq=2)
- Packed sequence padding for variable-length inputs
- Adam optimizer, lr=1e-3, dropout=0.5, 10 epochs

### DistilBERT — AG News Text Classification

```
Input tokens (max_len=128, WordPiece tokenizer)
  └─ distilbert-base-uncased (6 Transformer layers, 768d, 66M params)
  └─ [CLS] token representation → 768d
  └─ FC(768→4)
  └─ Output: 4-class softmax
```

- Fine-tuned from HuggingFace pretrained weights
- AdamW optimizer, lr=2e-5, weight_decay=0.01, 3 epochs
- 10% of AG News training data (~10,200 examples) used due to CPU constraints

---

## Project Structure

```
news-image-classification/
├── config.yaml                  ← All hyperparameters (no hardcoded values)
├── train.py                     ← Main training orchestrator (CNN + BiLSTM + DistilBERT)
├── evaluate.py                  ← Test-set evaluation + F1 + classification report
├── smoke_test.py                ← 1-epoch pipeline smoke test (~10 min on CPU)
├── save_vocab.py                ← One-time BiLSTM vocabulary builder
├── requirements.txt
│
├── src/
│   ├── data/
│   │   ├── cifar10.py           ← CIFAR-10 DataLoaders with augmentation
│   │   └── ag_news.py           ← AG News DataLoaders (RNN + Transformer variants)
│   ├── models/
│   │   ├── cnn_cifar10.py       ← VGG-style CNN architecture
│   │   ├── rnn_text.py          ← BiLSTM classifier
│   │   └── transformer_text.py  ← DistilBERT fine-tune wrapper
│   ├── training/
│   │   ├── train_cnn.py         ← Standalone CNN training entry point
│   │   ├── train_rnn.py         ← Standalone BiLSTM training entry point
│   │   └── train_transformer.py ← Standalone DistilBERT training entry point
│   └── utils/
│       ├── vocab.py             ← SimpleVocab (replaces deprecated torchtext)
│       ├── metrics.py           ← Accuracy, F1, classification report helpers
│       └── training_loop.py     ← Per-epoch train/eval functions for all 3 models
│
├── demo/
│   ├── app.py                   ← Flask server (loads all 3 models at startup)
│   ├── templates/
│   │   ├── index.html           ← Cyberpunk HUD interactive demo UI
│   │   └── 404.html             ← Custom 404 page
│   └── static/                  ← CSS / JS assets
│
├── checkpoints/                 ← Saved model weights (created at runtime)
│   ├── cnn_cifar10_best.pth     ← CNN best checkpoint (2.6 MB) ✓ tracked
│   ├── rnn_agnews_best.pth      ← BiLSTM best checkpoint (35 MB) ✓ tracked
│   ├── vocab.json               ← BiLSTM vocabulary (84,524 tokens) ✓ tracked
│   └── transformer_agnews_best.pth  ← DistilBERT checkpoint (254 MB) ✗ gitignored
│
└── docs/
    ├── ARCHITECTURE.md          ← Deep-dive architecture notes
    ├── MODEL_CARDS.md           ← Per-model performance cards
    └── API.md                   ← Flask REST API reference
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- 4 GB RAM minimum (8 GB recommended for DistilBERT)
- Internet connection on first run (datasets + model weights auto-downloaded)

### Install dependencies

```bash
pip install -r requirements.txt
```

**GPU (optional but recommended for DistilBERT):**
```bash
# Install CUDA-enabled PyTorch first, then the rest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Smoke test — verify everything works (~10 min on CPU)

```bash
python smoke_test.py
```

Runs 1 epoch on a small data subset. All three models must pass before full training.

---

## Training

```bash
# Train all three models sequentially
python train.py

# Train individual models
python train.py --model cnn          # ~30–45 min on CPU
python train.py --model rnn          # ~20–30 min on CPU
python train.py --model transformer  # ~5–6 hrs on CPU / ~30 min on GPU
```

Logs are written to `logs/training_log.txt`. Best checkpoints are saved to `checkpoints/`.

### Reproducing DistilBERT without the checkpoint

The DistilBERT checkpoint (254 MB) is too large for GitHub. To reproduce:

```bash
# Ensure config.yaml has subset_fraction: 0.1 under [transformer]
python train.py --model transformer
```

Expected result: ~91.67% validation accuracy at epoch 2 (best checkpoint).

---

## Evaluation

```bash
python evaluate.py              # evaluate all models on held-out test sets
python evaluate.py --model cnn
python evaluate.py --model rnn
python evaluate.py --model transformer
```

---

## Configuration

All hyperparameters are in `config.yaml` — no hardcoded values anywhere in the codebase:

```yaml
seed: 42

cnn:
  batch_size: 128
  lr: 0.001
  weight_decay: 0.0001
  num_epochs: 20

rnn:
  batch_size: 128
  lr: 0.001
  num_epochs: 10
  embed_dim: 100
  hidden_dim: 128
  bidirectional: true
  dropout: 0.5

transformer:
  model_name: distilbert-base-uncased
  batch_size: 8
  lr: 0.00002
  num_epochs: 3
  subset_fraction: 0.1      # 10% of data for CPU training
```

---

## API Endpoints

The Flask demo exposes a simple REST API:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serves the interactive demo UI |
| GET | `/status` | Returns which models are loaded |
| POST | `/predict/image` | CNN image classification (multipart form) |
| POST | `/predict/text` | BiLSTM + DistilBERT text classification (JSON) |
| GET | `/sample-image` | Returns a random CIFAR-10 test image as JPEG |

See [`docs/API.md`](docs/API.md) for full request/response schemas.

---

## Known Model Limitations

| Limitation | Models Affected | Reason |
|-----------|----------------|--------|
| Tech-company business news classified as Sci/Tech | DistilBERT, BiLSTM | Brand-topic co-occurrence in training data |
| Geopolitics in sports headlines classified as World | Both text models | Political context dominates topic signal |
| Non-English / emoji input | All models | Trained on English-only datasets |
| Confidence calibration on repetitive input | BiLSTM | High confidence ≠ correct classification |
| CIFAR-10 classes only (no clothing, faces, etc.) | CNN | Trained on 10 specific categories |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch 2.10 |
| Transformers | HuggingFace Transformers 5.x |
| Datasets | HuggingFace Datasets 4.x |
| Image Datasets | torchvision |
| Web Framework | Flask 3.0 |
| Frontend | Vanilla JS, Chart.js 4.4, Canvas 2D |
| Fonts | Orbitron, JetBrains Mono (Google Fonts) |

---

## Author

**Prateek Yadav** — B.Tech Computer Science  
GitHub: [@iprateekyadav1](https://github.com/iprateekyadav1)  
Email: yadav.prateek2021@gmail.com

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
