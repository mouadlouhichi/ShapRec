import numpy as np

from evaluation.metrics import MetricsCalculator, ndcg_at_k, recall_at_k


def test_basic_metrics():
    ranked_items = [3, 1, 2, 0]
    ground_truth = {1, 3}
    assert np.isclose(ndcg_at_k(ranked_items, ground_truth, k=3), 1 / np.log2(2) + 1 / np.log2(3))
    assert recall_at_k(ranked_items, ground_truth, k=3) == 1.0


def test_metrics_calculator():
    calc = MetricsCalculator(metrics=["ndcg", "recall"], top_k_list=[1, 3])
    metrics = calc.compute_metrics([1, 2, 3], {3})
    assert "ndcg@1" in metrics and "recall@3" in metrics
    agg = calc.aggregate_metrics([metrics, metrics])
    assert agg["ndcg@1"] > 0
