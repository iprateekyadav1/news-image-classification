# Architecture Deep-Dive

This document explains the architectural choices made for each model and why they were selected.

---

## 1. CNN — CIFAR-10 Image Classification

### Why a VGG-style architecture?

VGG-style networks stack multiple 3×3 convolutions before each pooling step. This is a deliberate design choice over larger kernel sizes:

- **3×3 is optimal**: Two stacked 3×3 convolutions have the same receptive field as one 5×5 but with fewer parameters and an extra non-linearity between them.
- **Depth > Width**: Deeper networks with small filters generalize better on CIFAR-10 than shallower networks with large filters.
- **Batch Normalization**: Applied after every conv layer. Normalizes activations, allows higher learning rates, acts as a regularizer, and dramatically stabilizes training on a dataset this size.

### Full architecture

```
Input: (batch, 3, 32, 32)

Block 1:
  Conv2d(3, 64, 3×3, padding=1) → BN → ReLU
  Conv2d(64, 64, 3×3, padding=1) → BN → ReLU
  MaxPool2d(2×2)
  Output: (batch, 64, 16, 16)

Block 2:
  Conv2d(64, 128, 3×3, padding=1) → BN → ReLU
  Conv2d(128, 128, 3×3, padding=1) → BN → ReLU
  MaxPool2d(2×2)
  Output: (batch, 128, 8, 8)

Block 3:
  Conv2d(128, 256, 3×3, padding=1) → BN → ReLU
  Conv2d(256, 256, 3×3, padding=1) → BN → ReLU
  MaxPool2d(2×2)
  Output: (batch, 256, 4, 4)

Flatten: (batch, 4096)  [256 × 4 × 4]

Classifier:
  FC(4096 → 256) → ReLU → Dropout(0.5)
  FC(256 → 10)
  Output: (batch, 10) logits
```

### Training choices

| Hyperparameter | Value | Rationale |
|---------------|-------|-----------|
| Optimizer | Adam | Adaptive lr per parameter; faster convergence than SGD for this size |
| Learning rate | 1e-3 | Standard starting point for Adam on CIFAR |
| Weight decay | 1e-4 | L2 regularization to prevent overfitting |
| Epochs | 20 | Sufficient for convergence; validation accuracy plateaued around epoch 16 |
| Batch size | 128 | Fits in CPU RAM; gradient estimates stable enough for Adam |

### Data normalization

CIFAR-10 channel statistics (pre-computed over training set):
- Mean: `[0.4914, 0.4822, 0.4465]`
- Std: `[0.2470, 0.2435, 0.2616]`

Normalization maps pixel values to approximately N(0,1) per channel, which speeds up convergence and matches the implicit assumptions of weight initialization.

---

## 2. BiLSTM — AG News Text Classification

### Why Bidirectional LSTM?

Standard LSTMs read sequences left-to-right, meaning later tokens have more influence on the final hidden state. For classification, both the beginning and end of a news headline carry meaning:

- **"Obama signs climate bill"** — "Obama" (start) is as important as "climate bill" (end)
- Bidirectional LSTM runs two passes: left-to-right and right-to-left, then concatenates both final hidden states.

### Vocabulary

Built from scratch using the AG News training split with `min_freq=2`:
- **84,524 tokens** (words appearing at least twice)
- Special tokens: `<unk>` (unknown words), `<pad>` (sequence padding)
- Saved to `checkpoints/vocab.json` as a token→index mapping

### Full architecture

```
Input: token indices (batch, seq_len=128)

Embedding(84524, 100d, padding_idx=1)
  Output: (batch, 128, 100)

BiLSTM(
  input_size=100,
  hidden_size=128,
  num_layers=1,
  bidirectional=True,
  dropout=0.5
)
  Forward hidden:  (batch, 128)
  Backward hidden: (batch, 128)
  Concat:          (batch, 256)

FC(256 → 4)
  Output: (batch, 4) logits
```

### Packed sequences

Variable-length sequences are handled via PyTorch's `pack_padded_sequence` / `pad_packed_sequence`. This avoids the LSTM processing padding tokens, improving both speed and accuracy.

---

## 3. DistilBERT — AG News Text Classification

### Why DistilBERT over BERT?

BERT-base has 110M parameters and 12 Transformer layers. DistilBERT distills this to 66M parameters and 6 layers while retaining ~97% of BERT's performance on most NLP benchmarks. For CPU training, this halves inference time.

### Fine-tuning strategy

Rather than training from scratch (which would require far more data), we start from `distilbert-base-uncased` pretrained weights and fine-tune the entire network end-to-end:

- **Learning rate 2e-5**: Much lower than pretraining. High LRs destroy pretrained representations (catastrophic forgetting).
- **AdamW (not Adam)**: Weight decay is decoupled from the gradient update in AdamW, which is empirically better for Transformer fine-tuning.
- **3 epochs**: Transformers fine-tune quickly. More epochs typically lead to overfitting on small datasets.

### Architecture

```
Input: WordPiece token IDs (batch, seq_len=128) + attention_mask

DistilBERT backbone (frozen at init, then fine-tuned):
  6 × Transformer Encoder Layers
  Multi-Head Self-Attention (12 heads, 64d per head)
  FFN: 768d → 3072d → 768d
  Output: (batch, 128, 768) contextual embeddings

[CLS] token extraction: (batch, 768)

Classifier head:
  FC(768 → 4)
  Output: (batch, 4) logits
```

### Tokenization

DistilBERT uses WordPiece tokenization:
- Unknown words are split into subword units: "unrecognizable" → ["un", "##recogn", "##izable"]
- Maximum sequence length: 128 tokens (sufficient for most news headlines; full articles are truncated)
- Special tokens: `[CLS]` at position 0 (used for classification), `[SEP]` at end

### Data subset

Due to CPU memory constraints, only 10% of AG News (~10,200 training examples) was used. The full dataset has 102,000 training examples. Despite this, DistilBERT's pretraining provides strong priors that allow it to match the fully-trained BiLSTM.

---

## Model Comparison

| Property | CNN | BiLSTM | DistilBERT |
|----------|-----|--------|------------|
| Parameters | ~1.2M | ~8M | 66M |
| Training time (CPU) | ~35 min | ~25 min | ~5.5 hrs |
| Inference time (CPU) | ~2ms/image | ~8ms/text | ~180ms/text |
| Requires pretraining | No | No | Yes |
| Handles sequence length | Fixed (32×32) | Variable (packed) | Fixed (128 tokens) |
| Key strength | Spatial features | Sequential context | Pretrained world knowledge |
| Key weakness | CIFAR classes only | No cross-token attention | Slow on CPU |

---

## Why These Three?

This project is deliberately designed to demonstrate the **three dominant paradigms** in modern deep learning:

1. **CNN** — convolutional inductive bias; weight sharing; local receptive fields
2. **RNN/LSTM** — sequential inductive bias; hidden state; handles variable length
3. **Transformer** — attention-based; no inductive bias; benefits from scale and pretraining

Comparing them on the same task (AG News text classification) allows direct accuracy comparison that isolates the effect of architecture, not data or task difficulty.
