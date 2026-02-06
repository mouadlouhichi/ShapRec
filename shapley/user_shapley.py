"""
User Contribution Shapley Values
"""

import numpy as np
import torch
from typing import Dict, List, Set, Optional
import time

from .base_shapley import ShapleyResult
from .monte_carlo_shapley import MonteCarloShapley


class UserShapleyComputer:
    """
    Compute Shapley values for user contributions to recommendations
    """
    
    def __init__(self, model):
        self.model = model
        self.model.eval()
    
    def compute_user_contribution(self,
                                   target_user: int,
                                   item_id: int,
                                   similar_users: List[int],
                                   num_samples: int = 100) -> ShapleyResult:
        """
        Compute contribution of similar users to target user's prediction
        
        Args:
            target_user: Target user ID
            item_id: Item being recommended
            similar_users: List of similar user IDs
            num_samples: Monte Carlo samples
            
        Returns:
            ShapleyResult with user contributions
        """
        start_time = time.time()
        
        device = next(self.model.parameters()).device
        
        def value_function(coalition: Set[int]) -> float:
            if len(coalition) == 0:
                return 0.0
            
            with torch.no_grad():
                # Get embeddings for coalition users
                user_tensors = torch.tensor(list(coalition), device=device)
                user_embs = self.model.get_user_embedding(user_tensors)
                
                # Average embedding
                avg_emb = user_embs.mean(dim=0, keepdim=True)
                
                # Get item embedding
                item_tensor = torch.tensor([item_id], device=device)
                item_emb = self.model.get_item_embedding(item_tensor)
                
                # Compute score
                score = (avg_emb * item_emb).sum().item()
            
            return score
        
        # Compute Shapley values
        computer = MonteCarloShapley(
            value_function, similar_users, cache_enabled=True
        )
        result = computer.compute(num_samples=num_samples, show_progress=False)
        
        result.computation_time = time.time() - start_time
        result.method = "user_contribution"
        
        return result
    
    def find_similar_users(self,
                            user_id: int,
                            num_similar: int = 20) -> List[int]:
        """Find similar users for Shapley computation"""
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            # Get target user embedding
            user_tensor = torch.tensor([user_id], device=device)
            target_emb = self.model.get_user_embedding(user_tensor)
            
            # Get all user embeddings
            all_users = torch.arange(self.model.num_users, device=device)
            all_embs = self.model.get_user_embedding(all_users)
            
            # Compute similarities
            similarities = torch.cosine_similarity(
                target_emb, all_embs, dim=1
            )
            
            # Get top similar (excluding self)
            similarities[user_id] = -float('inf')
            top_indices = similarities.topk(num_similar).indices
            
        return top_indices.cpu().numpy().tolist()