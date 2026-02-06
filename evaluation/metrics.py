"""
Comprehensive evaluation metrics for recommendation systems
Implements all metrics required for Q1 paper evaluation
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
import torch


def ndcg_at_k(ranked_items: List[int], ground_truth: Set[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ k
    
    Args:
        ranked_items: Ranked list of item IDs
        ground_truth: Set of relevant item IDs
        k: Cutoff position
        
    Returns:
        NDCG@k score
    """
    ranked_items = ranked_items[:k]
    
    dcg = 0.0
    for i, item in enumerate(ranked_items):
        if item in ground_truth:
            dcg += 1.0 / np.log2(i + 2)
    
    # Ideal DCG
    ideal_length = min(len(ground_truth), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_length))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def recall_at_k(ranked_items: List[int], ground_truth: Set[int], k: int) -> float:
    """
    Recall @ k
    
    Args:
        ranked_items: Ranked list of item IDs
        ground_truth: Set of relevant item IDs
        k: Cutoff position
        
    Returns:
        Recall@k score
    """
    if len(ground_truth) == 0:
        return 0.0
    
    ranked_items = set(ranked_items[:k])
    hits = len(ranked_items & ground_truth)
    
    return hits / len(ground_truth)


def precision_at_k(ranked_items: List[int], ground_truth: Set[int], k: int) -> float:
    """
    Precision @ k
    """
    ranked_items = ranked_items[:k]
    hits = sum(1 for item in ranked_items if item in ground_truth)
    return hits / k


def hit_rate_at_k(ranked_items: List[int], ground_truth: Set[int], k: int) -> float:
    """
    Hit Rate @ k (1 if any relevant item in top-k, else 0)
    """
    ranked_items = set(ranked_items[:k])
    return 1.0 if len(ranked_items & ground_truth) > 0 else 0.0


def mrr(ranked_items: List[int], ground_truth: Set[int]) -> float:
    """
    Mean Reciprocal Rank
    """
    for i, item in enumerate(ranked_items):
        if item in ground_truth:
            return 1.0 / (i + 1)
    return 0.0


def map_at_k(ranked_items: List[int], ground_truth: Set[int], k: int) -> float:
    """
    Mean Average Precision @ k
    """
    ranked_items = ranked_items[:k]
    
    if len(ground_truth) == 0:
        return 0.0
    
    hits = 0
    sum_precisions = 0.0
    
    for i, item in enumerate(ranked_items):
        if item in ground_truth:
            hits += 1
            sum_precisions += hits / (i + 1)
    
    return sum_precisions / min(len(ground_truth), k)


def auc(ranked_items: List[int], ground_truth: Set[int], 
        num_items: int) -> float:
    """
    Area Under the ROC Curve
    """
    num_pos = len(ground_truth)
    num_neg = num_items - num_pos
    
    if num_pos == 0 or num_neg == 0:
        return 0.5
    
    # Count correctly ordered pairs
    correct = 0
    pos_rank_sum = 0
    
    for i, item in enumerate(ranked_items):
        if item in ground_truth:
            pos_rank_sum += i + 1
    
    # AUC = (sum of positive ranks - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    auc = (pos_rank_sum - num_pos * (num_pos + 1) / 2) / (num_pos * num_neg)
    
    return 1.0 - auc  # Invert because lower rank is better


def coverage(all_recommendations: List[List[int]], num_items: int) -> float:
    """
    Catalog coverage: proportion of items that appear in recommendations
    """
    recommended_items = set()
    for recs in all_recommendations:
        recommended_items.update(recs)
    
    return len(recommended_items) / num_items


def novelty(recommendations: List[int], item_popularity: Dict[int, int],
            num_users: int) -> float:
    """
    Average novelty of recommendations (self-information)
    """
    if len(recommendations) == 0:
        return 0.0
    
    novelty_sum = 0.0
    for item in recommendations:
        pop = item_popularity.get(item, 1)
        novelty_sum += -np.log2(pop / num_users)
    
    return novelty_sum / len(recommendations)


def diversity(recommendations: List[int], 
              item_similarity: np.ndarray) -> float:
    """
    Intra-list diversity: average dissimilarity between recommended items
    """
    if len(recommendations) < 2:
        return 0.0
    
    total_dissim = 0.0
    count = 0
    
    for i in range(len(recommendations)):
        for j in range(i + 1, len(recommendations)):
            item_i, item_j = recommendations[i], recommendations[j]
            dissim = 1.0 - item_similarity[item_i, item_j]
            total_dissim += dissim
            count += 1
    
    return total_dissim / count if count > 0 else 0.0


# Fairness Metrics

def gini_coefficient(values: np.ndarray) -> float:
    """
    Gini coefficient for measuring inequality
    0 = perfect equality, 1 = maximum inequality
    """
    if len(values) == 0:
        return 0.0
    
    sorted_values = np.sort(values)
    n = len(values)
    cumsum = np.cumsum(sorted_values)
    
    return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n


def exposure_disparity(exposures: Dict[int, float],
                       target_exposures: Dict[int, float]) -> float:
    """
    Total variation distance between actual and target exposure distributions
    """
    all_keys = set(exposures.keys()) | set(target_exposures.keys())
    
    disparity = 0.0
    for key in all_keys:
        actual = exposures.get(key, 0.0)
        target = target_exposures.get(key, 0.0)
        disparity += abs(actual - target)
    
    return disparity / 2  # Normalize to [0, 1]


def provider_fairness(recommendations: List[List[int]],
                     item_to_provider: Dict[int, int]) -> Dict[str, float]:
    """
    Compute provider fairness metrics
    """
    provider_exposure = defaultdict(float)
    total_exposure = 0.0
    
    for user_recs in recommendations:
        for rank, item in enumerate(user_recs):
            # Exposure with position bias
            exposure = 1.0 / np.log2(rank + 2)
            provider = item_to_provider.get(item, -1)
            provider_exposure[provider] += exposure
            total_exposure += exposure
    
    # Normalize
    for provider in provider_exposure:
        provider_exposure[provider] /= total_exposure
    
    exposures = np.array(list(provider_exposure.values()))
    
    return {
        'gini': gini_coefficient(exposures),
        'min_exposure': float(exposures.min()) if len(exposures) > 0 else 0.0,
        'max_exposure': float(exposures.max()) if len(exposures) > 0 else 0.0,
        'std_exposure': float(exposures.std()) if len(exposures) > 0 else 0.0
    }


class MetricsCalculator:
    """
    Comprehensive metrics calculator for evaluation
    """
    
    def __init__(self, metrics: List[str] = None, top_k_list: List[int] = None):
        self.metrics = metrics or ['ndcg', 'recall', 'hit_rate', 'mrr', 'precision', 'map']
        self.top_k_list = top_k_list or [5, 10, 20, 50]
        
        self.metric_functions = {
            'ndcg': ndcg_at_k,
            'recall': recall_at_k,
            'precision': precision_at_k,
            'hit_rate': hit_rate_at_k,
            'mrr': lambda r, g, k: mrr(r[:k], g),
            'map': map_at_k
        }
    
    def compute_metrics(self, ranked_items: List[int], 
                       ground_truth: Set[int]) -> Dict[str, float]:
        """
        Compute all metrics for a single user
        """
        results = {}
        
        for metric in self.metrics:
            for k in self.top_k_list:
                metric_fn = self.metric_functions.get(metric)
                if metric_fn:
                    key = f'{metric}@{k}'
                    results[key] = metric_fn(ranked_items, ground_truth, k)
        
        return results
    
    def aggregate_metrics(self, all_metrics: List[Dict[str, float]]) -> Dict[str, float]:
        """
        Aggregate metrics across all users
        """
        if len(all_metrics) == 0:
            return {}
        
        aggregated = defaultdict(list)
        
        for user_metrics in all_metrics:
            for key, value in user_metrics.items():
                aggregated[key].append(value)
        
        return {key: np.mean(values) for key, values in aggregated.items()}