"""
User-Side Fairness for Recommendations
"""

import numpy as np
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict

from .metrics import demographic_parity, equal_opportunity


class UserFairnessManager:
    """
    Manage user-side fairness in recommendations
    
    Ensures fair treatment across user groups.
    """
    
    def __init__(self,
                 user_groups: Dict[int, int],
                 protected_groups: Optional[List[int]] = None,
                 fairness_constraint: str = 'demographic_parity'):
        """
        Args:
            user_groups: Mapping from user ID to group ID
            protected_groups: List of protected group IDs
            fairness_constraint: Type of fairness constraint
        """
        self.user_groups = user_groups
        self.protected_groups = protected_groups or []
        self.fairness_constraint = fairness_constraint
        
        # Group statistics
        self.group_users = defaultdict(set)
        for user, group in user_groups.items():
            self.group_users[group].add(user)
        
        self.num_groups = len(self.group_users)
        
        # Track metrics per group
        self.group_metrics: Dict[int, Dict[str, List[float]]] = {
            g: {'ndcg': [], 'recall': [], 'coverage': []}
            for g in self.group_users.keys()
        }
    
    def record_user_metrics(self, user_id: int, metrics: Dict[str, float]):
        """Record metrics for a user"""
        if user_id not in self.user_groups:
            return
        
        group = self.user_groups[user_id]
        
        for metric_name, value in metrics.items():
            if metric_name in self.group_metrics[group]:
                self.group_metrics[group][metric_name].append(value)
    
    def get_group_performance(self) -> Dict[int, Dict[str, float]]:
        """Get aggregated performance per group"""
        results = {}
        
        for group, metrics in self.group_metrics.items():
            results[group] = {}
            for metric_name, values in metrics.items():
                if values:
                    results[group][f'{metric_name}_mean'] = np.mean(values)
                    results[group][f'{metric_name}_std'] = np.std(values)
        
        return results
    
    def compute_fairness_gap(self) -> Dict[str, float]:
        """Compute fairness gap between groups"""
        group_perf = self.get_group_performance()
        
        if len(group_perf) < 2:
            return {'gap': 0.0, 'ratio': 1.0}
        
        # Compare NDCG across groups
        ndcg_means = []
        for group in group_perf:
            if 'ndcg_mean' in group_perf[group]:
                ndcg_means.append((group, group_perf[group]['ndcg_mean']))
        
        if len(ndcg_means) < 2:
            return {'gap': 0.0, 'ratio': 1.0}
        
        ndcg_means.sort(key=lambda x: x[1])
        
        worst_group, worst_perf = ndcg_means[0]
        best_group, best_perf = ndcg_means[-1]
        
        return {
            'gap': best_perf - worst_perf,
            'ratio': worst_perf / (best_perf + 1e-8),
            'worst_group': worst_group,
            'best_group': best_group
        }
    
    def check_constraint_satisfaction(self, threshold: float = 0.1) -> bool:
        """Check if fairness constraint is satisfied"""
        gap = self.compute_fairness_gap()
        
        if self.fairness_constraint == 'demographic_parity':
            return gap['gap'] < threshold
        elif self.fairness_constraint == 'equal_opportunity':
            return gap['ratio'] > (1 - threshold)
        
        return True
    
    def get_fairness_adjustment(self, user_id: int,
                                 base_score: float) -> float:
        """
        Get fairness-adjusted score for a user
        
        Boosts scores for under-served groups.
        """
        if user_id not in self.user_groups:
            return base_score
        
        group = self.user_groups[user_id]
        
        # Get group's average performance
        group_perf = self.get_group_performance()
        
        if group not in group_perf:
            return base_score
        
        # Compute adjustment
        if 'ndcg_mean' in group_perf[group]:
            all_means = [g['ndcg_mean'] for g in group_perf.values() 
                        if 'ndcg_mean' in g]
            
            if all_means:
                overall_mean = np.mean(all_means)
                group_mean = group_perf[group]['ndcg_mean']
                
                # Boost if below average
                if group_mean < overall_mean:
                    adjustment = 1 + 0.1 * (overall_mean - group_mean) / overall_mean
                    return base_score * adjustment
        
        return base_score
    
    def reset_tracking(self):
        """Reset tracking metrics"""
        self.group_metrics = {
            g: {'ndcg': [], 'recall': [], 'coverage': []}
            for g in self.group_users.keys()
        }


def compute_user_group_fairness(recommendations: Dict[int, List[int]],
                                 ground_truth: Dict[int, Set[int]],
                                 user_groups: Dict[int, int],
                                 k: int = 10) -> Dict[str, any]:
    """
    Compute fairness metrics across user groups
    
    Args:
        recommendations: Dict mapping user -> recommended items
        ground_truth: Dict mapping user -> relevant items
        user_groups: Dict mapping user -> group ID
        k: Cutoff for evaluation
        
    Returns:
        Dictionary with fairness metrics
    """
    group_recall = defaultdict(list)
    group_ndcg = defaultdict(list)
    
    for user_id, recs in recommendations.items():
        if user_id not in ground_truth or user_id not in user_groups:
            continue
        
        relevant = ground_truth[user_id]
        group = user_groups[user_id]
        
        # Recall@k
        hits = len(set(recs[:k]) & relevant)
        recall = hits / len(relevant) if relevant else 0
        group_recall[group].append(recall)
        
        # NDCG@k
        dcg = 0
        for i, item in enumerate(recs[:k]):
            if item in relevant:
                dcg += 1 / np.log2(i + 2)
        
        idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
        ndcg = dcg / idcg if idcg > 0 else 0
        group_ndcg[group].append(ndcg)
    
    # Aggregate
    group_results = {}
    for group in set(group_recall.keys()) | set(group_ndcg.keys()):
        group_results[group] = {
            'recall_mean': np.mean(group_recall[group]) if group_recall[group] else 0,
            'ndcg_mean': np.mean(group_ndcg[group]) if group_ndcg[group] else 0,
            'num_users': len(group_recall[group])
        }
    
    # Compute gaps
    ndcg_means = [g['ndcg_mean'] for g in group_results.values()]
    
    return {
        'group_results': group_results,
        'ndcg_gap': max(ndcg_means) - min(ndcg_means) if ndcg_means else 0,
        'ndcg_ratio': min(ndcg_means) / (max(ndcg_means) + 1e-8) if ndcg_means else 1
    }