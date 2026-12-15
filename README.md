# Natural-Language Product Search

[![Tests](https://github.com/Duongtom/natural-language-product-search/actions/workflows/tests.yml/badge.svg)](https://github.com/Duongtom/natural-language-product-search/actions/workflows/tests.yml)

Product search that compares four retrieval approaches on the
[Amazon Shopping Queries (ESCI) dataset](https://github.com/amazon-science/esci-data),
where every result is graded by a human as Exact, Substitute, Complement or Irrelevant.
On 1,000 held-out queries searching 58,216 products, hybrid retrieval plus a
cross-encoder reranker lifts **NDCG@10 from 0.496 (BM25) to 0.586 (+18%)**.

## Results (test set, 1,000 queries, 58,216 products)

| System | NDCG@10 | Recall@50 (Exact) | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- |
| BM25 (keyword) | 0.496 | 0.639 | 51 ms | 92 ms |
| Dense (all-MiniLM-L6-v2 embeddings) | 0.496 | 0.663 | 25 ms | 28 ms |
| Hybrid (BM25 + dense, alpha = 0.5) | 0.544 | 0.717 | 76 ms | 118 ms |
| Hybrid + cross-encoder rerank of top 50 | **0.586** | 0.717 | 886 ms | 1,176 ms |

Latency is per query on a 2-vCPU machine with no GPU. All models run locally, so
there is no per-query API cost. The hybrid weight alpha was chosen on 500 separate
dev queries (`results/dev_alpha_sweep.json`); the test queries were run once.

BM25 and dense search reach the same mean NDCG@10 by coincidence: per query they
differ (dense wins on 44% of queries, BM25 on 47%), which is exactly why combining
them helps.

### Where it still fails (NDCG@10 by query type, `results/ndcg_by_query_type.csv`)

| Query type | Queries | BM25 | Dense | Hybrid | + Rerank |
| --- | --- | --- | --- | --- | --- |
| Contains a number | 193 | 0.556 | 0.547 | 0.605 | 0.658 |
| Long (6+ words) | 59 | 0.513 | 0.490 | 0.525 | 0.600 |
| Other (3-5 words) | 493 | 0.492 | 0.501 | 0.543 | 0.581 |
| Negation (without / no / free) | 86 | 0.484 | 0.456 | 0.506 | 0.546 |
| Short (1-2 words) | 169 | 0.439 | 0.446 | 0.505 | 0.538 |

Typical misses: price limits ("kids toys $5 or less"), needs described in sentences
("big screen, lightweight, high memory..."), typos ("halloween customs" for costumes)
and non-English queries. Price limits and negation are the case for the next step:
an LLM that turns the query into structured filters (`{"price_max": 5}`).

## Data

[Amazon Shopping Queries dataset (ESCI)](https://github.com/amazon-science/esci-data), Reddy et al., 2022. The raw files are not included here; see that repository for its license.

## How to run

```bash
pip install -r requirements.txt
# put the two parquet files from github.com/amazon-science/esci-data in data/
python -m src.data            # builds data/subset/ (fixed seed, reproducible)
python -m src.evaluate dense rerank   # about 45 minutes on 2 CPU cores, writes results/
python -m pytest tests        # metric unit tests
```

## Project layout

| File | What it does |
| --- | --- |
| `src/data.py` | English "small" ESCI subset: 500 dev + 1,000 test queries, their labelled products plus distractor products from 1,500 other queries |
| `src/retrievers.py` | BM25, dense (FAISS exact inner product), hybrid (min-max normalised weighted sum), cross-encoder reranker |
| `src/metrics.py` | NDCG@10 (gains E=3, S=2, C=1, I=0) and Recall@50 of Exact products |
| `src/evaluate.py` | Tunes alpha on dev, evaluates every system once on test, writes results |
| `tests/test_metrics.py` | Unit tests for the metrics |

## Design decisions

- **Dev/test split.** Alpha is tuned on dev only; tuning on test would be data leakage.
- **Distractors.** The corpus includes products from 1,500 extra queries, so each query
  searches about 58k products rather than its own ~20 candidates.
- **Rerank depth vs latency.** Reranking the top 50 adds about 0.04 NDCG@10 but makes
  p95 latency 10x slower on CPU. A real store would rerank fewer items, use a GPU, or
  cache popular queries.

## How it works

1. **BM25** scores products by overlapping query terms, weighting rare terms more (a refinement of TF-IDF). Strong on brand names and model numbers; weak when the shopper uses different words from the listing.
2. **Dense retrieval** encodes queries and products with `all-MiniLM-L6-v2` into 384-dimensional vectors and ranks by cosine similarity (exact inner-product search in FAISS over normalised vectors). It matches meaning rather than exact words.
3. **Hybrid retrieval** min-max normalises both score lists per query and combines them as `alpha * dense + (1 - alpha) * bm25`. Alpha was swept from 0.0 to 1.0 on the dev queries; 0.5 was best.
4. **Reranking** uses a cross-encoder (`ms-marco-MiniLM-L-6-v2`) that reads the query and each product together and re-scores the top 50 hybrid results. It is more accurate than the bi-encoder but much slower, so it only sees a short list.

## Metrics

- **NDCG@10** rewards putting the most relevant products at the top: each result earns its graded gain (E = 3, S = 2, C = 1, I = 0) divided by log2(rank + 1), normalised by the best possible ordering.
- **Recall@50** is the share of Exact products found in the top 50. It bounds what the reranker can achieve, which is why reranking leaves it unchanged.
