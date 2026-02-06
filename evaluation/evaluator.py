"""
Unified evaluator for recommendation models
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Any, Set
from collections import defaultdict
from tqdm import tqdm

from .metrics import MetricsCalculator
from utils import get_logger, Timer


logger = get_logger(__name__)


class Evaluator:
    """
    Comprehensive evaluator for recommendation models
    
    Supports:
    - Full ranking evaluation
    - Sampled evaluation (for efficiency)
    - Group-wise evaluation (cold-start, etc.)
    - Fairness metrics
    """
    
    def __init__(self,
                 metrics: List[str] = None,
                 top_k_list: List[int] = None,
                 num_neg_samples: int = 99,
                 batch_size: int = 256):
        """
        Args:
            metrics: List of metrics to compute
            top_k_list: List of k values
            num_neg_samples: Negative samples for sampled evaluation
            batch_size: Batch size for evaluation
        """
        self.metrics = metrics or ['ndcg', 'recall', 'hit_rate', 'mrr']
        self.top_k_list = top_k_list or [5, 10, 20, 50]
        self.num_neg_samples = num_neg_samples
        self.batch_size = batch_size
        
        self.metrics_calculator = MetricsCalculator(
            metrics=self.metrics,
            top_k_list=self.top_k_list
        )
    
    def evaluate(self, model, data, 
                 mode: str = 'full',
                 num_users: Optional[int] = None) -> Dict[str, float]:
        """
        Evaluate model on test data
        
        Args:
            model: Trained recommendation model
            data: RecommendationData object
            mode: 'full' for all items, 'sampled' for negative sampling
            num_users: Limit number of test users (for efficiency)
            
        Returns:
            Dictionary of metrics
        """
        model.eval()
        
        test_users = list(data.test_set.keys())
        if num_users:
            test_users = test_users[:num_users]
        
        all_metrics = []
        
        with torch.no_grad():
            for user_id in tqdm(test_users, desc="Evaluating"):
                if user_id not in data.test_set:
                    continue
                
                ground_truth = set(data.test_set[user_id])
                
                if len(ground_truth) == 0:
                    continue
                
                # Get items to exclude (training items)
                exclude_items = list(data.user_history.get(user_id, []))
                
                try:
                    if mode == 'full':
                        # Full ranking
                        recommendations = model.recommend(
                            user_id,
                            top_k=max(self.top_k_list),
                            exclude_items=exclude_items
                        )
                        ranked_items = [item for item, _ in recommendations]
                    else:
                        # Sampled evaluation
                        ranked_items = self._sampled_ranking(
                            model, user_id, ground_truth,
                            exclude_items, data.num_items
                        )
                    
                    # Compute metrics
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    all_metrics.append(user_metrics)
                    
                except Exception as e:
                    logger.debug(f"Error evaluating user {user_id}: {e}")
                    continue
        
        if len(all_metrics) == 0:
            logger.warning("No users evaluated successfully")
            return {}
        
        # Aggregate metrics
        return self.metrics_calculator.aggregate_metrics(all_metrics)
    
    def _sampled_ranking(self, model, user_id: int, 
                         ground_truth: Set[int],
                         exclude_items: List[int],
                         num_items: int) -> List[int]:
        """Sampled evaluation ranking"""
        
        # Get positive items
        pos_items = list(ground_truth)
        
        # Sample negative items
        neg_items = []
        exclude_set = set(exclude_items) | ground_truth
        
        while len(neg_items) < self.num_neg_samples:
            item = np.random.randint(0, num_items)
            if item not in exclude_set:
                neg_items.append(item)
        
        # Score all candidates
        all_items = pos_items + neg_items
        
        device = next(model.parameters()).device
        user_tensor = torch.tensor([user_id] * len(all_items), device=device)
        item_tensor = torch.tensor(all_items, device=device)
        
        scores = model.predict(user_tensor, item_tensor).cpu().numpy()
        
        # Rank by score
        ranked_indices = np.argsort(-scores)
        ranked_items = [all_items[i] for i in ranked_indices]
        
        return ranked_items
    
    def evaluate_by_group(self, model, data,
                          group_fn,
                          group_names: List[str] = None) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model for different user groups
        
        Args:
            model: Trained model
            data: RecommendationData object
            group_fn: Function that takes user_id and returns group name
            group_names: Optional list of group names
            
        Returns:
            Dictionary mapping group -> metrics
        """
        model.eval()
        
        group_metrics = defaultdict(list)
        
        with torch.no_grad():
            for user_id in tqdm(data.test_set.keys(), desc="Group Evaluation"):
                ground_truth = set(data.test_set[user_id])
                
                if len(ground_truth) == 0:
                    continue
                
                group = group_fn(user_id)
                
                exclude_items = list(data.user_history.get(user_id, []))
                
                try:
                    recommendations = model.recommend(
                        user_id, 
                        top_k=max(self.top_k_list),
                        exclude_items=exclude_items
                    )
                    ranked_items = [item for item, _ in recommendations]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    group_metrics[group].append(user_metrics)
                    
                except:
                    continue
        
        # Aggregate by group
        results = {}
        for group, metrics_list in group_metrics.items():
            if len(metrics_list) > 0:
                results[group] = self.metrics_calculator.aggregate_metrics(metrics_list)
        
        return results
    
    def evaluate_cold_start(self, model, data,
                            thresholds: List[int] = [1, 3, 5, 10]) -> Dict[str, Dict[str, float]]:
        """
        Evaluate cold-start performance
        
        Args:
            model: Trained model
            data: RecommendationData object
            thresholds: Interaction count thresholds
            
        Returns:
            Dictionary mapping threshold -> metrics
        """
        # Compute user interaction counts
        user_counts = defaultdict(int)
        for user_id in data.train_data['user_ids']:
            user_counts[user_id] += 1
        
        def get_cold_group(user_id):
            count = user_counts.get(user_id, 0)
            for t in thresholds:
                if count <= t:
                    return f"<={t}"
            return f">{thresholds[-1]}"
        
        return self.evaluate_by_group(model, data, get_cold_group)
    
    def evaluate_fairness(self, model, data,
                          provider_mapping: Dict[int, int]) -> Dict[str, float]:
        """
        Evaluate fairness metrics
        
        Args:
            model: Trained model
            data: RecommendationData object
            provider_mapping: Item ID -> Provider ID mapping
            
        Returns:
            Dictionary of fairness metrics
        """
        from fairness.metrics import (
            gini_coefficient, exposure_disparity, 
            provider_fairness as compute_provider_fairness
        )
        
        model.eval()
        
        all_recommendations = []
        
        with torch.no_grad():
            for user_id in list(data.test_set.keys())[:1000]:
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    all_recommendations.append(ranked_items)
                except:
                    continue
        
        # Compute fairness metrics
        fairness_results = compute_provider_fairness(
            all_recommendations, provider_mapping
        )
        
        return fairness_results


def evaluate_model(model, data, 
                   metrics: List[str] = None,
                   top_k: List[int] = None,
                   **kwargs) -> Dict[str, float]:
    """
    Convenience function to evaluate a model
    
    Args:
        model: Trained model
        data: RecommendationData object
        metrics: Metrics to compute
        top_k: Top-k values
        
    Returns:
        Dictionary of metrics
    """
    evaluator = Evaluator(
        metrics=metrics,
        top_k_list=top_k,
        **kwargs
    )
    
    return evaluator.evaluate(model, data)