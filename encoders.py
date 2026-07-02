"""Minimal, dependency-light implementations of three pairwise text scoring paradigms:

1. Bi-encoder      -- encode query and document separately, compare pooled vectors.
2. Cross-encoder   -- score the pair jointly, with full query<->document interaction.
3. Late interaction (ColBERT-style) -- encode separately at the *token* level, then
   interact via a MaxSim matrix at query time.

Real systems use trained transformer encoders. To keep this repo runnable offline with
just numpy, token embeddings here come from a deterministic hashed character-n-gram
scheme (fastText-flavored): every word vector is the normalized sum of hash-seeded
random vectors for its character 3-5 grams. Morphologically similar words therefore
land near each other, which is enough to demonstrate the *mechanics and cost profiles*
of the three paradigms. Swap `embed_tokens` for a real model (e.g. sentence-transformers)
for production-quality scores.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

DIM = 128

_token_re = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _token_re.findall(text.lower())


@lru_cache(maxsize=100_000)
def _ngram_vector(ngram: str) -> np.ndarray:
    """Deterministic pseudo-random unit vector for a character n-gram."""
    seed = int.from_bytes(hashlib.md5(ngram.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


@lru_cache(maxsize=100_000)
def _word_vector(word: str) -> np.ndarray:
    padded = f"<{word}>"
    grams = [padded[i:i + n] for n in (3, 4, 5) for i in range(len(padded) - n + 1)]
    if not grams:
        grams = [padded]
    v = np.sum([_ngram_vector(g) for g in grams], axis=0)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def embed_tokens(text: str) -> np.ndarray:
    """Token-level embeddings, shape (n_tokens, DIM). L2-normalized rows."""
    tokens = tokenize(text)
    if not tokens:
        return np.zeros((1, DIM))
    return np.stack([_word_vector(t) for t in tokens])


# ---------------------------------------------------------------------------
# 1) Bi-encoder: separate encoding, single pooled vector per text.
# ---------------------------------------------------------------------------

def encode_pooled(text: str) -> np.ndarray:
    """Mean-pool token embeddings into one vector (the bi-encoder's [CLS] stand-in)."""
    v = embed_tokens(text).mean(axis=0)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def bi_encoder_score(query_vec: np.ndarray, doc_vec: np.ndarray) -> float:
    """Cosine similarity between pre-computed pooled vectors.

    Document vectors can be computed offline, so ranking 1B documents is one
    matrix-vector product -- but all query/document interaction is lost.
    """
    return float(query_vec @ doc_vec)


# ---------------------------------------------------------------------------
# 2) Cross-encoder: joint scoring with full interaction (didactic stand-in).
# ---------------------------------------------------------------------------

def cross_encoder_score(query: str, doc: str, temperature: float = 10.0) -> float:
    """Score the pair *jointly*: every query token attends over every document token.

    A real cross-encoder concatenates the pair, runs a full transformer, and reads a
    score off the [CLS] token. This stand-in reproduces the interaction pattern: for
    each query token we compute softmax attention over document tokens, build an
    attended document vector, and measure how well it reconstructs the query token.
    The key property demonstrated: nothing can be pre-computed offline, so scoring N
    documents costs N joint passes.
    """
    q = embed_tokens(query)          # (nq, d)
    d = embed_tokens(doc)            # (nd, d)
    sims = q @ d.T                   # (nq, nd) full interaction matrix
    w = np.exp(temperature * (sims - sims.max(axis=1, keepdims=True)))
    w /= w.sum(axis=1, keepdims=True)
    attended = w @ d                 # (nq, d) doc summary per query token
    attended /= np.clip(np.linalg.norm(attended, axis=1, keepdims=True), 1e-9, None)
    per_token = np.sum(q * attended, axis=1)
    return float(per_token.mean())


# ---------------------------------------------------------------------------
# 3) ColBERT-style late interaction: separate token-level encoding + MaxSim.
# ---------------------------------------------------------------------------

def colbert_score(query_tokens: np.ndarray, doc_tokens: np.ndarray) -> float:
    """MaxSim late interaction.

    - Query and documents are encoded *separately* (doc token matrices can be
      pre-computed offline, like a bi-encoder index).
    - At query time, build the token-level similarity matrix, take the max over
      document tokens for each query token, and sum.

    This keeps cross token-level interaction (like a cross-encoder) while staying
    indexable (like a bi-encoder).
    """
    sims = query_tokens @ doc_tokens.T      # (nq, nd) late interaction matrix
    return float(sims.max(axis=1).sum())
