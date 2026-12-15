"""Ranking metrics. `ranked` is a list of product_ids (best first);
`gains` maps product_id -> graded relevance (E=3, S=2, C=1, I=0).
Products missing from `gains` count as 0 (not relevant)."""
import math


def dcg(gain_list: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gain_list))


def ndcg_at_k(ranked: list[str], gains: dict[str, int], k: int = 10) -> float:
    got = dcg([gains.get(p, 0) for p in ranked[:k]])
    ideal = dcg(sorted(gains.values(), reverse=True)[:k])
    return got / ideal if ideal > 0 else 0.0


def recall_at_k(ranked: list[str], gains: dict[str, int], k: int = 50, level: int = 3) -> float | None:
    """Share of products with gain >= level (default: Exact) found in the top k.
    Returns None when the query has no such product, so it is left out of the mean."""
    targets = {p for p, g in gains.items() if g >= level}
    if not targets:
        return None
    return len(targets & set(ranked[:k])) / len(targets)
