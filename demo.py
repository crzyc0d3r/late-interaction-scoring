"""Rank a small corpus against a query with all three scoring paradigms.

Run:
    python demo.py
    python demo.py --query "how do I speed up model inference"
"""

from __future__ import annotations

import argparse
import time

from encoders import (
    bi_encoder_score,
    colbert_score,
    cross_encoder_score,
    embed_tokens,
    encode_pooled,
)

CORPUS = [
    "Quantization shrinks model weights to speed up inference on small devices.",
    "Cross encoders concatenate the query and document before encoding them jointly.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Bi encoders embed queries and documents separately for scalable retrieval.",
    "Late interaction keeps token level matching while allowing offline document indexing.",
    "Caching and batching are simple ways to accelerate model inference in production.",
    "Football teams rotate their squads heavily during a congested fixture schedule.",
    "Vector databases store document embeddings computed ahead of query time.",
]


def rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def show(title: str, scores: list[float], elapsed_ms: float, note: str) -> None:
    print(f"\n=== {title} ===  ({elapsed_ms:.2f} ms query-time)  {note}")
    for i in rank(scores)[:3]:
        print(f"  {scores[i]:+.4f}  {CORPUS[i]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="scalable ways to score query document similarity")
    args = parser.parse_args()
    query = args.query
    print(f"query: {query!r}")
    print(f"corpus: {len(CORPUS)} documents")

    # ---- offline indexing (bi-encoder + ColBERT can both do this) ----
    pooled_index = [encode_pooled(doc) for doc in CORPUS]
    token_index = [embed_tokens(doc) for doc in CORPUS]

    # ---- bi-encoder: one query vector, dot with the index ----
    t0 = time.perf_counter()
    qv = encode_pooled(query)
    bi = [bi_encoder_score(qv, dv) for dv in pooled_index]
    show("Bi-encoder", bi, (time.perf_counter() - t0) * 1000,
         "docs pre-computed offline; no token interaction")

    # ---- cross-encoder: joint pass per (query, doc) pair ----
    t0 = time.perf_counter()
    cross = [cross_encoder_score(query, doc) for doc in CORPUS]
    show("Cross-encoder", cross, (time.perf_counter() - t0) * 1000,
         "full interaction; nothing cacheable -> O(N) joint passes")

    # ---- ColBERT-style: query tokens vs pre-computed doc token matrices ----
    t0 = time.perf_counter()
    qt = embed_tokens(query)
    col = [colbert_score(qt, dt) for dt in token_index]
    show("ColBERT (MaxSim)", col, (time.perf_counter() - t0) * 1000,
         "docs pre-computed offline + token-level late interaction")

    print(
        "\nTakeaway: the bi-encoder is cheapest but loses interaction, the cross-"
        "encoder is most expressive but cannot be indexed, and MaxSim late "
        "interaction sits in between: offline document encoding with token-level "
        "matching at query time."
    )


if __name__ == "__main__":
    main()
