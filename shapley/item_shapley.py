"""
Item Contribution Shapley Values
"""

import numpy as np
import torch
from typing import Dict, List, Set, Optional
import time

from .base_shapley import ShapleyResult
from .monte_carlo_shapley import MonteCarloShapley


class ItemShapleyComputer:
    """
    Compute Shapley values for item contributions to user satisfaction
    """
    
    def __init__(self, model):
        self.model = model
        self.model.eval()
    
    def compute_item_contribution(self,
                                   user_id: int,
                                   candidate_items: List[int],
                                   num_samples: int = 100) -> ShapleyResult:
        """
        Compute contribution of each item to user's expected utility
        
        Args:
            user_id: User ID
            candidate_items: List of candidate item IDs
            num_samples: Monte Carlo samples
            
        Returns:
            ShapleyResult with item contributions
        """
        start_time = time.time()
        
        device = next(self.model.parameters()).device
        
        # Precompute all scores
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=device)
            user_emb = self.model.get_user_embedding(user_tensor)
            
            item_tensors = torch.tensor(candidate_items, device=device)
            item_embs = self.model.get_item_embedding(item_tensors)
            
            all_scores = (user_emb * item_embs).sum(dim=1).cpu().numpy()
        
        item_to_score = dict(zip(candidate_items, all_scores))
        
        def value_function(coalition: Set[int]) -> float:
            if len(coalition) == 0:
                return 0.0
            
            # User utility = max score from available items
            scores = [item_to_score[item] for item in coalition]
            return max(scores)
        
        # Compute Shapley values
        computer = MonteCarloShapley(
            value_function, candidate_items, cache_enabled=True
        )
        result = computer.compute(num_samples=num_samples, show_progress=False)
        
        result.computation_time = time.time() - start_time
        result.method = "item_contribution"
        
        return result
    
    def compute_fair_allocation(self,
                                 users: List[int],
                                 items: List[int],
                                 slots_per_user: int = 10) -> Dict[int, float]:
        """
        Compute fair exposure allocation for items based on Shapley
        
        Args:
            users: List of user IDs
            items: List of item IDs
            slots_per_user: Recommendation slots per user
            
        Returns:
            Dictionary mapping item -> fair exposure share
        """
        item_contributions = {item: 0.0 for item in items}
        
        for user_id in users[:100]:  # Sample users
            result = self.compute_item_contribution(
                user_id, items, num_samples=50
            )
            
            for item, value in result.values.items():
                item_contributions[item] += max(0, value)
        
        # Normalize
        total = sum(item_contributions.values())
        if total > 0:
            item_contributions = {
                item: v / total 
                for item, v in item_contributions.items()
            }
        
        return item_contributions