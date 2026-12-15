import math

from src.metrics import ndcg_at_k, recall_at_k


def test_perfect_ranking_scores_one():
    gains = {"a": 3, "b": 2, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], gains) == 1.0


def test_swapped_ranking_scores_below_one():
    gains = {"a": 3, "b": 2}
    expected = (2 / math.log2(2) + 3 / math.log2(3)) / (3 / math.log2(2) + 2 / math.log2(3))
    assert math.isclose(ndcg_at_k(["b", "a"], gains), expected)


def test_unlabelled_products_count_as_irrelevant():
    assert ndcg_at_k(["x", "y"], {"a": 3}) == 0.0


def test_recall_counts_only_exact_products():
    gains = {"a": 3, "b": 3, "c": 2}
    assert recall_at_k(["a", "c"], gains, k=50) == 0.5


def test_recall_skips_queries_without_exact():
    assert recall_at_k(["a"], {"a": 2}) is None
