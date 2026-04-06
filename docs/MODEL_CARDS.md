# Model Cards

Standardized model documentation for each trained model in this project.

---

## Model Card: CNN (CIFAR-10)

| Field | Details |
|-------|---------|
| **Model name** | `cnn_cifar10_best.pth` |
| **Architecture** | VGG-style CNN (3 conv blocks + 2 FC layers) |
| **Task** | Multi-class image classification |
| **Dataset** | CIFAR-10 |
| **Parameters** | ~1.2M |
| **Checkpoint size** | 2.6 MB |
| **Input** | RGB image, any resolution (resized to 32×32) |
| **Output** | 10-class probability distribution |

### Classes
`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`

### Performance

| Split | Accuracy |
|-------|---------|
| Validation (best epoch) | 82.67% |
| **Test (final)** | **81.68%** |

### Training configuration
- Epochs: 20 | Best epoch: ~16
- Optimizer: Adam (lr=1e-3, weight_decay=1e-4)
- Batch size: 128
- Data normalization: CIFAR-10 channel mean/std
- Hardware: CPU only

### Input preprocessing
```python
transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )
])
```

### Known limitations
- Only recognizes the 10 CIFAR-10 classes. Will misclassify anything outside this set.
- Images with unusual lighting, heavy occlusion, or complex backgrounds may reduce accuracy.
- 32×32 upsampling loses fine-grained detail from high-resolution photos.

---

## Model Card: BiLSTM (AG News)

| Field | Details |
|-------|---------|
| **Model name** | `rnn_agnews_best.pth` |
| **Architecture** | Bidirectional LSTM with learned word embeddings |
| **Task** | Multi-class news topic classification |
| **Dataset** | AG News (training split, 85/15 train/val) |
| **Parameters** | ~8.4M |
| **Checkpoint size** | 35 MB |
| **Vocabulary** | 84,524 tokens (`vocab.json`) |
| **Input** | English text (max 128 tokens) |
| **Output** | 4-class probability distribution |

### Classes
`World`, `Sports`, `Business`, `Sci/Tech`

### Per-class performance (test set)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| World | ~89% | ~91% | ~90% |
| Sports | ~97% | ~97% | ~97% |
| Business | ~87% | ~87% | ~87% |
| Sci/Tech | ~88% | ~86% | ~87% |
| **Overall** | — | — | **~91%** |

### Training configuration
- Epochs: 10 | Best epoch: 7 (val acc 91.15%)
- Optimizer: Adam (lr=1e-3, weight_decay=1e-4)
- Batch size: 128 | Dropout: 0.5
- Hidden dim: 128 (256 bidirectional) | Embed dim: 100
- Hardware: CPU only

### Known limitations
- Tech-company business news (Apple earnings, OpenAI funding) often classified as Sci/Tech.
- Geopolitics embedded in sports headlines (Olympics boycotts) may predict World.
- Out-of-vocabulary rate for specialized/technical text may be high.
- Confidence can reach 99%+ on repetitive input — high confidence ≠ correct.

---

## Model Card: DistilBERT (AG News)

| Field | Details |
|-------|---------|
| **Model name** | `transformer_agnews_best.pth` |
| **Base model** | `distilbert-base-uncased` (HuggingFace) |
| **Architecture** | 6-layer Transformer encoder + linear classifier |
| **Task** | Multi-class news topic classification |
| **Dataset** | AG News (10% subset, ~10,200 training examples) |
| **Parameters** | 66.4M |
| **Checkpoint size** | 254 MB (gitignored — retrain locally) |
| **Input** | English text (max 128 WordPiece tokens) |
| **Output** | 4-class probability distribution |

### Classes
`World`, `Sports`, `Business`, `Sci/Tech`

### Per-class performance (test set)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| World | ~92% | ~92% | ~92% |
| Sports | ~98% | ~98% | ~98% |
| Business | ~88% | ~87% | ~88% |
| Sci/Tech | ~90% | ~90% | ~90% |
| **Overall** | — | — | **91.68%** |

### Training configuration
- Epochs: 3 | Best epoch: 2 (val acc 91.67%)
- Optimizer: AdamW (lr=2e-5, weight_decay=0.01)
- Batch size: 8 | Max sequence length: 128
- Subset fraction: 10% of AG News training split
- Training time: ~5 hours 40 minutes (CPU only)
- Hardware: CPU only (Intel/AMD, no CUDA)

### Known limitations
- Trained on 10% data — full dataset would likely push accuracy to ~94%.
- Tech-company financial news misclassified as Sci/Tech (same as BiLSTM, but less frequently).
- Inference on CPU is slow (~180ms per prediction). GPU reduces to ~15ms.
- Climate/emissions stories sometimes classified as Business due to economic language co-occurrence.

---

## Checkpoint Files

| File | Size | Tracked in Git |
|------|------|---------------|
| `checkpoints/cnn_cifar10_best.pth` | 2.6 MB | ✓ Yes |
| `checkpoints/rnn_agnews_best.pth` | 35 MB | ✓ Yes |
| `checkpoints/vocab.json` | ~900 KB | ✓ Yes |
| `checkpoints/transformer_agnews_best.pth` | 254 MB | ✗ No (too large) |

To reproduce the DistilBERT checkpoint:
```bash
python train.py --model transformer
```
Expected runtime: ~5–6 hours on CPU, ~30 minutes on a GPU with CUDA.
