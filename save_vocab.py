"""
One-time script: builds the BiLSTM vocab from AG News training data
and saves it to checkpoints/vocab.json.

Run once before starting the demo app:
    python save_vocab.py
"""
import json, os, sys
from datasets import load_dataset
from train import load_config, set_seed
from src.utils.vocab import build_vocab_from_iterator

cfg = load_config("config.yaml")
set_seed(cfg["seed"])

r = cfg["rnn"]
d = cfg["data"]

print("Loading AG News dataset...")
raw = load_dataset("ag_news")
split = raw["train"].train_test_split(test_size=d["val_split"], seed=cfg["seed"])
train_ds = split["train"]

print(f"Building vocab from {len(train_ds):,} training examples (min_freq={r['min_freq']})...")
vocab = build_vocab_from_iterator(
    (ex["text"].split() for ex in train_ds),
    specials=["<unk>", "<pad>"],
    min_freq=r["min_freq"],
)
vocab.set_default_index(vocab["<unk>"])

out_path = os.path.join(cfg["checkpoints"]["dir"], "vocab.json")
os.makedirs(cfg["checkpoints"]["dir"], exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(vocab.get_stoi(), f)

print(f"Saved vocab ({len(vocab):,} tokens) -> {out_path}")
