"""Four search systems with one interface: search(query, k) -> (product_ids, scores).

1. BM25Retriever    keyword matching (term frequency, inverse document frequency, length norm)
2. DenseRetriever   sentence embeddings + cosine similarity, exact search with FAISS
3. HybridRetriever  weighted sum of min-max normalised BM25 and dense scores
4. Reranker         cross-encoder re-scores the top candidates of another retriever
"""
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"a", "an", "the", "for", "and", "of", "to", "in", "with", "on", "by", "is", "it"}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25Retriever:
    name = "BM25"

    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = np.array(ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 100):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return list(self.ids[top]), scores[top]


class DenseRetriever:
    name = "Dense (MiniLM embeddings)"
    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, ids: list[str], texts: list[str], cache: Path):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.ids = np.array(ids)
        self.model = SentenceTransformer(self.MODEL, device="cpu")
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = self.model.encode(texts, batch_size=128, normalize_embeddings=True,
                                    show_progress_bar=True).astype("float32")
            np.save(cache, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])  # inner product = cosine on unit vectors
        self.index.add(emb)

    def search(self, query: str, k: int = 100):
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(q, k)
        return list(self.ids[idx[0]]), scores[0]


def _minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, alpha: float, depth: int = 200):
        self.bm25, self.dense, self.alpha, self.depth = bm25, dense, alpha, depth
        self.name = f"Hybrid (alpha={alpha:.1f})"

    def search(self, query: str, k: int = 100):
        b_ids, b_sc = self.bm25.search(query, self.depth)
        d_ids, d_sc = self.dense.search(query, self.depth)
        b = dict(zip(b_ids, _minmax(np.asarray(b_sc, dtype=float))))
        d = dict(zip(d_ids, _minmax(np.asarray(d_sc, dtype=float))))
        fused = {p: self.alpha * d.get(p, 0.0) + (1 - self.alpha) * b.get(p, 0.0) for p in b.keys() | d.keys()}
        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return ranked, np.array([fused[p] for p in ranked])


class Reranker:
    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, base, texts_by_id: dict[str, str], top: int = 50):
        from sentence_transformers import CrossEncoder

        self.base, self.texts, self.top = base, texts_by_id, top
        self.model = CrossEncoder(self.MODEL, device="cpu")
        self.name = f"{base.name} + cross-encoder rerank top {top}"

    def search(self, query: str, k: int = 100):
        ids, _ = self.base.search(query, max(k, self.top))
        head, tail = ids[: self.top], ids[self.top:]
        scores = self.model.predict([(query, self.texts[p]) for p in head], batch_size=64)
        order = np.argsort(-scores)
        ranked = [head[i] for i in order] + list(tail)
        return ranked[:k], None
