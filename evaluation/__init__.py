"""
Evaluation module for ShapleyRec
"""

from .metrics import (
    ndcg_at_k, recall_at_k, precision_at_k, hit_rate_at_k, 
    mrr, map_at_k, auc, coverage, novelty, diversity,
    MetricsCalculator
)
from .evaluator import Evaluator, evaluate_model
from .significance import (
    paired_ttest, wilcoxon_test, friedman_test, nemenyi_test,
    StatisticalAnalyzer
)
from .visualization import (
    plot_metrics_comparison, plot_learning_curves,
    plot_metric_distribution, create_results_table
)

__all__ = [
    # Metrics
    'ndcg_at_k', 'recall_at_k', 'precision_at_k', 'hit_rate_at_k',
    'mrr', 'map_at_k', 'auc', 'coverage', 'novelty', 'diversity',
    'MetricsCalculator',
    # Evaluator
    'Evaluator', 'evaluate_model',
    # Statistical tests
    'paired_ttest', 'wilcoxon_test', 'friedman_test', 'nemenyi_test',
    'StatisticalAnalyzer',
    # Visualization
    'plot_metrics_comparison', 'plot_learning_curves',
    'plot_metric_distribution', 'create_results_table'
]