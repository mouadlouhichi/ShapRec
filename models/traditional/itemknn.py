"""
Item-based K-Nearest Neighbors
Reference: Sarwar et al., "Item-based Collaborative Filtering Recommendation Algorithms", WWW 2001
"""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Optional, Dict, Any

from models.base_model import BaseRecommender, ModelOutput


class ItemKNN(BaseRecommender):
    """
    Item-based KNN collaborative filtering.
    
    Classic baseline for recommendation systems.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 k: int = 50, similarity: str = 'cosine',
                 shrinkage: float = 0.0, **kwargs):
        # Don't call parent __init__ as we don't have learnable parameters
        self.num_users = num_users
        self.num_items = num_items
        self.k = k
        self.similarity = similarity
        self.shrinkage = shrinkage
        self.config = kwargs
        
        self.item_similarity = None
        self.user_item_matrix = None
        self._num_parameters = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Fit the model by computing item similarity matrix
        
        Args:
            user_item_matrix: User-item interaction matrix [num_users x num_items]
        """
        self.user_item_matrix = csr_matrix(user_item_matrix)
        
        # Compute item similarity
        if self.similarity == 'cosine':
            item_matrix = self.user_item_matrix.T  # [num_items x num_users]
            self.item_similarity = cosine_similarity(item_matrix.toarray())
        elif self.similarity == 'jaccard':
            self._compute_jaccard_similarity()
        else:
            raise ValueError(f"Unknown similarity: {self.similarity}")
        
        # Apply shrinkage
        if self.shrinkage > 0:
            self._apply_shrinkage()
        
        # Zero out self-similarity
        np.fill_diagonal(self.item_similarity, 0)
    
    def _compute_jaccard_similarity(self):
        """Compute Jaccard similarity between items"""
        item_matrix = self.user_item_matrix.T.toarray() > 0  # Binary
        
        intersection = item_matrix @ item_matrix.T
        row_sum = item_matrix.sum(axis=1).reshape(-1, 1)
        union = row_sum + row_sum.T - intersection
        
        self.item_similarity = intersection / (union + 1e-8)
    
    def _apply_shrinkage(self):
        """Apply shrinkage to similarity scores"""
        item_matrix = self.user_item_matrix.T
        co_ratings = (item_matrix > 0).astype(float) @ (item_matrix > 0).T.toarray()
        shrinkage_factor = co_ratings / (co_ratings + self.shrinkage)
        self.item_similarity *= shrinkage_factor
    
    def forward(self, *args, **kwargs) -> ModelOutput:
        """Not used for ItemKNN"""
        raise NotImplementedError("ItemKNN doesn't have forward pass")
    
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        if self.item_similarity is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        user_ids_np = user_ids.cpu().numpy()
        item_ids_np = item_ids.cpu().numpy()
        
        scores = []
        for user_id, item_id in zip(user_ids_np, item_ids_np):
            # Get items rated by user
            user_ratings = self.user_item_matrix[user_id].toarray().flatten()
            rated_items = np.where(user_ratings > 0)[0]
            
            if len(rated_items) == 0:
                scores.append(0.0)
                continue
            
            # Get similarity with target item
            similarities = self.item_similarity[item_id, rated_items]
            
            # Get top-k similar items
            if len(similarities) > self.k:
                top_k_idx = np.argsort(similarities)[-self.k:]
                similarities = similarities[top_k_idx]
                ratings = user_ratings[rated_items[top_k_idx]]
            else:
                ratings = user_ratings[rated_items]
            
            # Weighted average
            if similarities.sum() > 0:
                score = (similarities * ratings).sum() / similarities.sum()
            else:
                score = 0.0
            
            scores.append(score)
        
        return torch.tensor(scores, dtype=torch.float32)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate top-k recommendations"""
        if self.item_similarity is None:
            raise ValueError("Model not fitted")
        
        # Get user's ratings
        user_ratings = self.user_item_matrix[user_id].toarray().flatten()
        rated_items = np.where(user_ratings > 0)[0]
        
        # Compute scores for all items
        scores = np.zeros(self.num_items)
        
        for item_id in range(self.num_items):
            if item_id in rated_items:
                continue
            
            similarities = self.item_similarity[item_id, rated_items]
            
            # Top-k similar
            if len(similarities) > self.k:
                top_k_idx = np.argsort(similarities)[-self.k:]
                sim_k = similarities[top_k_idx]
                rat_k = user_ratings[rated_items[top_k_idx]]
            else:
                sim_k = similarities
                rat_k = user_ratings[rated_items]
            
            if sim_k.sum() > 0:
                scores[item_id] = (sim_k * rat_k).sum() / sim_k.sum()
        
        # Exclude items
        if exclude_items:
            scores[exclude_items] = float('-inf')
        scores[rated_items] = float('-inf')
        
        # Get top-k
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices]
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'model_name': 'ItemKNN',
            'num_users': self.num_users,
            'num_items': self.num_items,
            'k': self.k,
            'similarity': self.similarity,
            'num_parameters': 0  # No learnable parameters
        }