"""
Task 2 — Text Engineering Pipeline
Performs: Cleaning, Tokenization, Vocabulary Creation,
          Sequence Padding, and OOV Handling.

JUSTIFICATIONS
==============
Why padding is required?
    Neural networks expect fixed-size inputs. Contract clauses vary in
    length (some 10 words, some 60+). Padding standardises every sequence
    to MAX_LEN tokens by appending <PAD> indices so they can be batched
    into a rectangular tensor without information loss.

Why vocabulary size matters?
    A vocabulary that is too small forces many words into <UNK>, losing
    discriminative signal. Too large a vocabulary inflates the embedding
    matrix, increases memory and overfitting risk, and slows training.
    The sweet spot (here 8 000) covers >95 % of corpus tokens while
    keeping the model compact and generalisable.
"""

import re
import json
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict

# ── Constants ─────────────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MAX_LEN = 64          # maximum sequence length after padding / truncation
VOCAB_SIZE = 8_000    # maximum vocabulary size (excluding PAD & UNK)


# ── Step 1 — Cleaning ─────────────────────────────────────────────────────────
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "are",
    "be", "this", "that", "by", "for", "with", "any", "all",
    "not", "as", "at", "on", "it", "its", "may", "been", "have",
    "has", "will", "from", "such", "no", "than", "if", "each",
    "either", "both", "other", "which", "their", "under", "per",
}

def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """Lowercase, strip punctuation, optionally remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stopwords:
        text = " ".join(w for w in text.split() if w not in _STOPWORDS)
    return text


# ── Step 2 — Tokenization ────────────────────────────────────────────────────
def tokenize(text: str) -> List[str]:
    """Simple whitespace tokeniser on cleaned text."""
    return text.split()


# ── Step 3 — Vocabulary Creation ─────────────────────────────────────────────
def build_vocabulary(texts: List[str], vocab_size: int = VOCAB_SIZE) -> Dict[str, int]:
    """
    Build word → index mapping from corpus.
    Index 0 → <PAD>, Index 1 → <UNK>.
    """
    counter: Counter = Counter()
    for text in texts:
        tokens = tokenize(clean_text(text))
        counter.update(tokens)
    # Keep most common vocab_size tokens
    most_common = counter.most_common(vocab_size)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for i, (word, _) in enumerate(most_common, start=2):
        vocab[word] = i
    return vocab


# ── Step 4 — Sequence Encoding & Padding ─────────────────────────────────────
def encode_sequence(tokens: List[str], vocab: Dict[str, int],
                    max_len: int = MAX_LEN) -> List[int]:
    """
    Convert tokens → indices with OOV → <UNK> (index 1).
    Truncate to max_len, then pad with 0 (<PAD>) to exactly max_len.

    OOV Handling: Any token not found in vocabulary maps to index 1 (<UNK>).
    This prevents KeyError crashes and preserves position count for padding.
    """
    unk_idx = vocab[UNK_TOKEN]
    indices = [vocab.get(t, unk_idx) for t in tokens[:max_len]]
    # Padding: append 0s until length == max_len
    indices += [0] * (max_len - len(indices))
    return indices


def texts_to_sequences(texts: List[str], vocab: Dict[str, int],
                        max_len: int = MAX_LEN) -> np.ndarray:
    """End-to-end: raw texts → padded integer matrix [N, max_len]."""
    encoded = []
    for text in texts:
        tokens = tokenize(clean_text(text))
        seq = encode_sequence(tokens, vocab, max_len)
        encoded.append(seq)
    return np.array(encoded, dtype=np.int32)


# ── Step 5 — Decoding (for display) ──────────────────────────────────────────
def decode_sequence(indices: List[int], vocab: Dict[str, int]) -> List[str]:
    """Convert integer indices back to tokens for inspection."""
    idx_to_word = {v: k for k, v in vocab.items()}
    return [idx_to_word.get(i, UNK_TOKEN) for i in indices if i != 0]


# ── Full Pipeline ─────────────────────────────────────────────────────────────
def build_pipeline(texts: List[str], labels: List[int],
                   vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN):
    """
    Build vocabulary and encode all texts.
    Returns: (X, y, vocab)
    """
    vocab = build_vocabulary(texts, vocab_size)
    X = texts_to_sequences(texts, vocab, max_len)
    y = np.array(labels, dtype=np.int32)
    return X, y, vocab


# ── OOV Audit ────────────────────────────────────────────────────────────────
def oov_rate(texts: List[str], vocab: Dict[str, int]) -> float:
    """Compute the fraction of tokens that map to <UNK>."""
    total, oov = 0, 0
    for text in texts:
        tokens = tokenize(clean_text(text))
        for t in tokens:
            total += 1
            if t not in vocab:
                oov += 1
    return oov / total if total > 0 else 0.0


if __name__ == "__main__":
    import json
    with open("data/contracts.json") as f:
        data = json.load(f)
    texts = [d["text"] for d in data]
    labels = [d["label_id"] for d in data]
    X, y, vocab = build_pipeline(texts, labels)
    print(f"Vocabulary size : {len(vocab):,}")
    print(f"Sequence matrix : {X.shape}")
    print(f"OOV rate        : {oov_rate(texts, vocab):.2%}")
    print(f"Sample encoded  : {X[0][:10]} ...")
    print(f"Sample decoded  : {decode_sequence(X[0], vocab)}")
