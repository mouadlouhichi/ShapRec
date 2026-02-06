"""
Popularity-based Recommender
Simple but strong baseline
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter

from models.base_model import BaseRecommender, ModelOutput


class PopularityRecommender(BaseRecommender):
    """
    Popularity-based recommendation baseline.
    
    Recommends the most popular items to all users.
    Non-personalized but often a strong baseline.
    """
    
    def __init__(self, num_users: int, num_items: int, **kwargs):
        # Don't call nn.Module init since we don't have parameters
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = 0
        self.config = kwargs
        
        self.item_popularity = None
        self.sorted_items = None
        self._num_parameters = 0
    
    def fit(self, item_ids: np.ndarray, weights: Optional[np.ndarray] = None):
        """
        Compute item popularity from training data
        
        Args:
            item_ids: Array of item IDs from interactions
            weights: Optional interaction weights
        """
        if weights is None:
            counter = Counter(item_ids)
        else:
            counter = Counter()
            for item, weight in zip(item_ids, weights):
                counter[item] += weight
        
        # Store popularity scores
        self.item_popularity = np.zeros(self.num_items)
        for item, count in counter.items():
            if item < self.num_items:
                self.item_popularity[item] = count
        
        # Normalize
        total = self.item_popularity.sum()
        if total > 0:
            self.item_popularity /= total
        
        # Pre-sort items by popularity
        self.sorted_items = np.argsort(-self.item_popularity)
    
    def forward(self, *args, **kwargs) -> ModelOutput:
        """Not used for popularity model"""
        raise NotImplementedError("Popularity model doesn't have forward pass")
    
    def predict(self, user_ids, item_ids) -> np.ndarray:
        """Return popularity scores for items"""
        if self.item_popularity is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if hasattr(item_ids, 'cpu'):
            item_ids = item_ids.cpu().numpy()
        
        return self.item_popularity[item_ids]
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """
        Recommend top-k most popular items
        
        Args:
            user_id: User ID (ignored for non-personalized)
            top_k: Number of recommendations
            exclude_items: Items to exclude
            
        Returns:
            List of (item_id, score) tuples
        """
        if self.sorted_items is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        exclude_set = set(exclude_items) if exclude_items else set()
        
        recommendations = []
        for item in self.sorted_items:
            if item not in exclude_set:
                recommendations.append((int(item), float(self.item_popularity[item])))
                if len(recommendations) >= top_k:
                    break
        
        return recommendations
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'model_name': 'Popularity',
            'num_users': self.num_users,
            'num_items': self.num_items,
            'num_parameters': 0,
            'type': 'non-personalized'
        }
    
    def parameters(self):
        """Return empty iterator (no parameters)"""
        return iter([])
    
    def eval(self):
        """No-op for compatibility"""
        pass
    
    def train(self, mode=True):
        """No-op for compatibility"""
        pass