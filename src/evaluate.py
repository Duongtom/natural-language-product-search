"""Run every search system on the dev and test queries and write results/.

The hybrid weight alpha is chosen on DEV queries only; TEST queries are used
once, for the final numbers (tuning on test would be data leakage)."""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import ndcg_at_k, recall_at_k
from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, Reranker

SUB = Path("data/subset")
RES = Path("results")


def load():
    queries = pd.read_parquet(SUB / "queries.parquet")
    qrels = pd.read_parquet(SUB / "qrels.parquet")
    prods = pd.read_parquet(SUB / "products.parquet")
    gains = {q: dict(zip(g.product_id, g.gain)) for q, g in qrels.groupby("query_id")}
    return queries, gains, prods


def run(system, queries: pd.DataFrame, gains: dict) -> dict:
    rows = []
    for q in queries.itertuples():
        t = time.perf_counter()
        ranked, _ = system.search(q.query, 100)
        ms = (time.perf_counter() - t) * 1000
        rows.append({"query_id": q.query_id, "query": q.query, "ms": ms,
                     "ndcg10": ndcg_at_k(ranked, gains[q.query_id], 10),
                     "recall50": recall_at_k(ranked, gains[q.query_id], 50)})
    df = pd.DataFrame(rows)
    return {"rows": df, "ndcg10": df.ndcg10.mean(), "recall50": df.recall50.dropna().mean(),
            "p50_ms": float(np.percentile(df.ms, 50)), "p95_ms": float(np.percentile(df.ms, 95))}


def query_type(q: str) -> str:
    words = q.split()
    if re.search(r"\b(without|no|not|non|free)\b", q):
        return "negation (without / no / free)"
    if re.search(r"\d", q):
        return "contains a number"
    if len(words) <= 2:
        return "short (1-2 words)"
    if len(words) >= 6:
        return "long (6+ words)"
    return "other (3-5 words)"


def main(stages: set[str]) -> None:
    RES.mkdir(exist_ok=True)
    queries, gains, prods = load()
    dev, test = queries[queries.role == "dev"], queries[queries.role == "test"]
    ids, texts = list(prods.product_id), list(prods.text)
    print(f"corpus={len(ids)} dev={len(dev)} test={len(test)}", flush=True)

    systems, results = {}, {}
    systems["bm25"] = BM25Retriever(ids, texts)
    if "dense" in stages:
        systems["dense"] = DenseRetriever(ids, texts, SUB / "emb_minilm.npy")
        # choose alpha on dev only
        dev_scores = {}
        for a in np.round(np.arange(0.0, 1.01, 0.1), 1):
            dev_scores[float(a)] = run(HybridRetriever(systems["bm25"], systems["dense"], a), dev, gains)["ndcg10"]
            print(f"  dev alpha={a:.1f} ndcg10={dev_scores[float(a)]:.4f}", flush=True)
        best = max(dev_scores, key=dev_scores.get)
        json.dump(dev_scores, open(RES / "dev_alpha_sweep.json", "w"), indent=1)
        systems["hybrid"] = HybridRetriever(systems["bm25"], systems["dense"], best)
    if "rerank" in stages:
        systems["rerank"] = Reranker(systems["hybrid"], dict(zip(ids, texts)), top=50)

    per_query = []
    for key, sys_ in systems.items():
        r = run(sys_, test, gains)
        results[key] = {k: v for k, v in r.items() if k != "rows"} | {"name": sys_.name}
        per_query.append(r["rows"].assign(system=key))
        print(f"TEST {sys_.name:45s} NDCG@10={r['ndcg10']:.4f} Recall@50={r['recall50']:.4f} "
              f"p50={r['p50_ms']:.1f}ms p95={r['p95_ms']:.1f}ms", flush=True)

    pq = pd.concat(per_query)
    pq["type"] = pq["query"].map(query_type)
    pq.to_csv(RES / "per_query_test.csv", index=False)
    by_type = pq.pivot_table(index="type", columns="system", values="ndcg10", aggfunc="mean")
    by_type["n_queries"] = pq[pq.system == "bm25"].groupby("type").size()
    by_type.round(4).to_csv(RES / "ndcg_by_query_type.csv")
    json.dump(results, open(RES / "test_results.json", "w"), indent=1)
    print(by_type.round(3).to_string())


if __name__ == "__main__":
    main(set(sys.argv[1:]))
