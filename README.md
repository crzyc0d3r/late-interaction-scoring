# Comparing three ways to score query and document pairs

Compare **bi-encoders**, **cross-encoders** and **ColBERT-style late
interaction** (MaxSim). The NumPy examples show how each approach
scores a query against a document and where it spends computation.

Pairwise text scoring sits underneath a huge share of real NLP systems: retrieval and
reranking for RAG, duplicate detection, semantic search, recommendation. The three paradigms
trade expressiveness against scalability:

| Paradigm | Encoding | Interaction | Offline indexable? | Query cost for N docs |
|---|---|---|---|---|
| Cross-encoder | joint (query + doc together) | full token-level | no | N joint forward passes |
| Bi-encoder | separate, pooled to one vector | none (single cosine) | yes | 1 vector vs. index |
| ColBERT (late interaction) | separate, token-level | MaxSim at query time | yes | token matrix vs. index |

- **Cross-encoder**: concatenate the pair, encode jointly, read a score off the pooled
  representation. Most expressive, but with 1B documents you need 1B forward passes per query.
- **Bi-encoder**: encode query and documents independently, compare pooled vectors with
  cosine. Document vectors are pre-computed offline, so it scales — but all interaction is
  gone; you "hope" one vector summarizes the whole text.
- **ColBERT**: encode both sides at the token level (docs offline), then compute a late
  interaction matrix of token-token similarities; for each query token take the max over
  document tokens and sum. Scalable like a bi-encoder, interactive like a cross-encoder.

To stay runnable offline with zero model downloads, embeddings here are deterministic hashed
character-n-gram vectors (fastText-style). They are a stand-in for a trained encoder — the
point is the scoring machinery, which is exactly what you'd wire a real model into. Upstream
references: [ColBERT](https://github.com/stanford-futuredata/ColBERT) and
[sentence-transformers](https://github.com/UKPLab/sentence-transformers).

## Code map

| File | Responsibility |
|------|----------------|
| `encoders.py` | Tokenizer, hashed n-gram token embeddings, and the three scorers: `bi_encoder_score`, `cross_encoder_score`, `colbert_score` (MaxSim). |
| `demo.py` | Ranks a small corpus with all three methods, timing the query-time work and printing the top hits. |
| `requirements.txt` | numpy only. |
| `.gitignore` | Caches and artifacts. |

## Data flow

![Comparing three ways to score query and document pairs workflow from Query to Ranking](docs/architecture.svg)

## Run

```bash
pip install -r requirements.txt
python demo.py
python demo.py --query "how do I speed up model inference"
```

The demo prints, for each paradigm, the query-time latency and the top-3 documents, and shows
why the MaxSim variant keeps token-level matching while still allowing an offline index.
