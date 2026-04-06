# Theory: CNNs, RNNs, and Transformers (Interview Notes)

This file is written for **interview explanations**. You can basically read/adapt this when someone asks you:
- “Explain CNNs / RNNs / Transformers.”
- “Why use a Transformer instead of an RNN?”
- “What did you do in this project?”

---

## 1. Convolutional Neural Networks (CNNs)

**Where we used them in this project:**
- Image classification on **CIFAR-10** (~60k color images, 10 classes).

### Intuition

Images have a strong **spatial structure**: nearby pixels are related. Instead of connecting every pixel to every neuron (like a fully connected layer), CNNs use small **filters (kernels)** that slide over the image.

Each filter learns to detect some local pattern:
- Edges
- Corners
- Textures
- Later layers: object parts (wheels, eyes, etc.)

### Key building blocks

1. **Convolution layers**
   - Apply learnable filters over the input.
   - Each filter produces a **feature map**.
   - Weight sharing makes them efficient and reduces parameters.

2. **Non-linearity (ReLU)**
   - Applied after convolutions to introduce non-linearity.

3. **Pooling (max/avg pooling)**
   - Downsamples feature maps.
   - Makes the network more robust to small translations and reduces computation.

4. **Fully connected layers (at the end)**
   - Take the high-level features and map them to class scores.

### How you can explain it in an interview

> “In the image part of my project, I used a CNN that stacks convolution + ReLU + pooling layers to extract hierarchical features from CIFAR-10 images. Early layers learn edges and textures, deeper layers learn object-level patterns. Finally, fully connected layers map those features to class probabilities.”

---

## 2. Recurrent Neural Networks (RNNs: LSTM/GRU)

**Where we used them in this project:**
- Text classification on the **AG News** dataset.

### Intuition

Text is **sequential**: the meaning of a word depends on previous words. RNNs process input **step by step**, maintaining a **hidden state** that acts as a memory of the past.

At each time step `t`:
- Input: word embedding at position `t`
- State: hidden state from time `t-1`
- Output: new hidden state (and optionally a prediction)

### Vanilla RNN problems

- **Vanishing/exploding gradients:** hard to learn long-term dependencies.
- Training is sequential → hard to parallelize over time steps.

### LSTM / GRU (what you’ll mention)

To fix the issues of simple RNNs, we use **LSTMs** or **GRUs**, which add **gating mechanisms**:

- **Forget gate:** what information to drop from the cell state.
- **Input gate:** what new information to add.
- **Output gate:** what to output at each step.

This helps the network preserve important information over longer sequences.

### How you can explain it in an interview

> “For text classification, I implemented an LSTM-based model. It reads each token embedding sequentially and updates a hidden state. The final hidden state summarizes the entire sentence/article and is passed to a classifier. Compared to a simple RNN, LSTMs use gates to control how information flows forward in time, which helps avoid vanishing gradients and captures longer-term dependencies.”

---

## 3. Transformers

**Where we used them in this project:**
- Text classification on AG News using a **pretrained Transformer** (e.g., DistilBERT/BERT).

### Intuition

Transformers replace recurrence with **self-attention**.

Instead of reading tokens strictly one-by-one and carrying a hidden state, a Transformer lets each token **directly attend** to all other tokens in the sequence.

This makes it easier to model:
- Long-range dependencies
- Relationships between distant words

### Self-attention (high level)

For each token, we compute three vectors:
- **Query (Q)**
- **Key (K)**
- **Value (V)**

Attention score between token i and j is basically:

> similarity(Q_i, K_j) → weight over V_j

Then each token’s representation is updated as a **weighted sum of all value vectors**.

This is done in multiple **heads** (multi-head attention) to capture different types of relationships.

### Why Transformers beat RNNs (often)

- **Parallelism:**
  - RNNs: must process tokens sequentially → slow for long sequences.
  - Transformers: can process all tokens in parallel because attention doesn’t depend on previous time-step outputs.

- **Long-range dependencies:**
  - RNNs: gradients must flow through many time steps.
  - Transformers: each token can directly attend to distant tokens.

- **Pretraining:**
  - Massive pretrained models (BERT, RoBERTa, etc.) are built on Transformer architectures and fine-tuned for downstream tasks.

### How you can explain it in an interview

> “I also implemented a Transformer-based text classifier using a pretrained model like DistilBERT. Instead of processing text sequentially like an RNN, the Transformer uses self-attention, where each token can directly attend to every other token in the sequence. This architecture trains more efficiently on GPUs and captures long-range dependencies better. In my experiments on AG News, the Transformer model converged faster and achieved higher accuracy than the LSTM.”

---

## 4. How it all fits together in your project

### Big picture explanation

> “My project is structured around two tasks: image classification on CIFAR-10 and text classification on AG News. For images, I used a CNN to learn spatial features. For text, I implemented both an LSTM-based RNN and a Transformer-based model. This allowed me to compare classic sequence models with modern self-attention-based architectures on a reasonably large dataset. I built reusable data loaders and training loops in PyTorch so that each model plugs into the same pipeline and can be compared fairly.”

### Talking about scale and datasets

- CIFAR-10: 60k color images → significantly more challenging than MNIST/FashionMNIST
- AG News: 120k+ text samples → more realistic than tiny toy datasets

You can say:

> “I specifically chose CIFAR-10 and AG News to work with data sizes that are closer to real-world problems, rather than toy datasets. It forced me to think about batch sizes, learning rates, and training time in a more realistic way.”

---

## 5. Trade-offs you can discuss

- **CNN vs RNN vs Transformer**
  - CNN: best for grid-like data (images). Local receptive fields + weight sharing.
  - RNN: sequential modeling but slower and struggles with very long sequences.
  - Transformer: scales better, handles long-range dependencies, state-of-the-art for NLP.

- **From-scratch vs pretrained**
  - CNN/RNN: trained from scratch on the chosen datasets.
  - Transformer: start from a pretrained model and fine-tune → much better sample efficiency.

- **Engineering aspects**
  - How you handled data loading, preprocessing, batching
  - How you avoided overfitting (dropout, weight decay, early stopping, data augmentation)
  - How you monitored training (loss curves, validation accuracy)

If you learn/remember these points, you’ll be able to explain the project confidently in interviews.
