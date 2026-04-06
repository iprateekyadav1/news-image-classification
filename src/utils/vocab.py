"""
Lightweight vocabulary builder that replaces torchtext.vocab.
torchtext 0.18 is ABI-incompatible with torch>=2.5, so we ship our own.

Provides the same interface the project uses:
    vocab(token_list)        -> List[int]
    vocab["token"]           -> int
    len(vocab)               -> int
    vocab.set_default_index  (called at build time)
    vocab.get_stoi()         -> dict
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional


class SimpleVocab:
    """Minimal vocabulary class with the same interface as torchtext Vocab."""

    def __init__(self, stoi: Dict[str, int], default_index: int = 0) -> None:
        self._stoi = stoi
        self._itos = {v: k for k, v in stoi.items()}
        self._default_index = default_index

    # torchtext-compatible API ─────────────────────────────────────────────

    def __call__(self, tokens: List[str]) -> List[int]:
        """Convert a list of tokens to a list of indices."""
        return [self._stoi.get(t, self._default_index) for t in tokens]

    def __getitem__(self, token: str) -> int:
        return self._stoi[token]

    def __len__(self) -> int:
        return len(self._stoi)

    def set_default_index(self, index: int) -> None:
        self._default_index = index

    def get_stoi(self) -> Dict[str, int]:
        return dict(self._stoi)

    def get_itos(self) -> List[str]:
        return [self._itos[i] for i in range(len(self._itos))]


def build_vocab_from_iterator(
    iterator: Iterator[List[str]],
    *,
    specials: Optional[List[str]] = None,
    min_freq: int = 1,
) -> SimpleVocab:
    """Build a SimpleVocab from an iterator of token lists.

    Drop-in replacement for torchtext.vocab.build_vocab_from_iterator.

    Args:
        iterator: Yields lists of tokens (one list per document/sentence).
        specials: Special tokens prepended to the vocabulary in order.
        min_freq: Minimum token frequency to include in the vocabulary.

    Returns:
        A SimpleVocab instance.
    """
    specials = specials or []
    counter: Counter = Counter()
    for tokens in iterator:
        counter.update(tokens)

    stoi: Dict[str, int] = {}
    # Special tokens first, in given order
    for tok in specials:
        if tok not in stoi:
            stoi[tok] = len(stoi)

    # Regular tokens, sorted alphabetically for determinism
    for tok, freq in sorted(counter.items()):
        if freq >= min_freq and tok not in stoi:
            stoi[tok] = len(stoi)

    return SimpleVocab(stoi, default_index=stoi.get("<unk>", 0))
