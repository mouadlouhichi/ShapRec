"""
Feature-level Shapley Explanations for Recommendations
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Any
import time

from .base_shapley import ShapleyResult
from .monte_carlo_shapley import MonteCarloShapley


class FeatureShapleyExplainer:
    """
    Explain recommendations using feature-level Shapley values
    """
    
    def __init__(self, model, 
                 num_feature_groups: int = 8,
                 baseline: str = 'zero'):
        """
        Args:
            model: Trained recommendation model
            num_feature_groups: Number of feature groups
            baseline: Baseline type ('zero', 'mean', 'random')
        """
        self.model = model
        self.num_feature_groups = num_feature_groups
        self.baseline = baseline
        self.model.eval()
    
    def explain(self,
                user_id: int,
                item_id: int,
                num_samples: int = 100,
                feature_names: Optional[List[str]] = None) -> ShapleyResult:
        """
        Explain a recommendation
        
        Args:
            user_id: User ID
            item_id: Item ID
            num_samples: Monte Carlo samples
            feature_names: Optional feature names
            
        Returns:
            ShapleyResult with feature attributions
        """
        start_time = time.time()
        
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            # Get embeddings
            user_tensor = torch.tensor([user_id], device=device)
            item_tensor = torch.tensor([item_id], device=device)
            
            user_emb = self.model.get_user_embedding(user_tensor).squeeze()
            item_emb = self.model.get_item_embedding(item_tensor).squeeze()
        
        # Compute interaction features
        interaction = user_emb * item_emb
        interaction = interaction.cpu().numpy()
        
        # Group features
        dim = len(interaction)
        group_size = dim // self.num_feature_groups
        
        groups = list(range(self.num_feature_groups))
        
        # Define value function for groups
        def value_function(coalition):
            if len(coalition) == 0:
                return 0.0
            
            # Mask features
            mask = np.zeros(dim)
            for g in coalition:
                start = g * group_size
                end = (g + 1) * group_size if g < self.num_feature_groups - 1 else dim
                mask[start:end] = 1
            
            masked_interaction = interaction * mask
            return float(masked_interaction.sum())
        
        # Compute Shapley values
        computer = MonteCarloShapley(value_function, groups, cache_enabled=True)
        result = computer.compute(num_samples=num_samples, show_progress=False)
        
        # Rename groups if feature names provided
        if feature_names and len(feature_names) == self.num_feature_groups:
            result.values = {
                feature_names[g]: v for g, v in result.values.items()
            }
        else:
            result.values = {
                f'feature_group_{g}': v for g, v in result.values.items()
            }
        
        result.computation_time = time.time() - start_time
        result.method = "feature_shapley"
        
        return result
    
    def explain_batch(self,
                      user_ids: List[int],
                      item_ids: List[int],
                      num_samples: int = 50) -> List[ShapleyResult]:
        """Explain multiple recommendations"""
        results = []
        
        for user_id, item_id in zip(user_ids, item_ids):
            result = self.explain(user_id, item_id, num_samples)
            results.append(result)
        
        return results
    
    def get_top_features(self,
                          user_id: int,
                          item_id: int,
                          k: int = 5) -> List[tuple]:
        """Get top-k contributing features"""
        result = self.explain(user_id, item_id)
        return result.top_k(k)