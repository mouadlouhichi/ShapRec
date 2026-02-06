"""
User-based K-Nearest Neighbors Collaborative Filtering
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

from models.base_model import BaseRecommender, ModelOutput


class UserKNN(BaseRecommender):
    """
    User-based KNN collaborative filtering.
    
    Finds similar users and recommends items they liked.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 k: int = 50, similarity: str = 'cosine',
                 min_common_items: int = 1, **kwargs):
        self.num_users = num_users
        self.num_items = num_items
        self.k = k
        self.similarity = similarity
        self.min_common_items = min_common_items
        self.embedding_dim = 0
        self.config = kwargs
        
        self.user_similarity = None
        self.user_item_matrix = None
        self._num_parameters = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Compute user similarity matrix
        
        Args:
            user_item_matrix: User-item interaction matrix [num_users x num_items]
        """
        self.user_item_matrix = csr_matrix(user_item_matrix)
        
        # Compute user similarity
        if self.similarity == 'cosine':
            self.user_similarity = cosine_similarity(
                self.user_item_matrix.toarray()
            )
        elif self.similarity == 'pearson':
            self._compute_pearson_similarity()
        elif self.similarity == 'jaccard':
            self._compute_jaccard_similarity()
        else:
            raise ValueError(f"Unknown similarity: {self.similarity}")
        
        # Zero out self-similarity
        np.fill_diagonal(self.user_similarity, 0)
    
    def _compute_pearson_similarity(self):
        """Compute Pearson correlation similarity"""
        matrix = self.user_item_matrix.toarray()
        
        # Center ratings per user
        user_means = matrix.sum(axis=1) / (matrix > 0).sum(axis=1).clip(min=1)
        matrix_centered = matrix - user_means.reshape(-1, 1)
        matrix_centered[matrix == 0] = 0  # Keep zeros as zeros
        
        # Compute correlation
        norms = np.sqrt((matrix_centered ** 2).sum(axis=1))
        norms[norms == 0] = 1  # Avoid division by zero
        
        matrix_normalized = matrix_centered / norms.reshape(-1, 1)
        self.user_similarity = matrix_normalized @ matrix_normalized.T
    
    def _compute_jaccard_similarity(self):
        """Compute Jaccard similarity"""
        matrix = (self.user_item_matrix.toarray() > 0).astype(float)
        
        intersection = matrix @ matrix.T
        row_sum = matrix.sum(axis=1).reshape(-1, 1)
        union = row_sum + row_sum.T - intersection
        
        self.user_similarity = intersection / (union + 1e-8)
    
    def forward(self, *args, **kwargs) -> ModelOutput:
        raise NotImplementedError("UserKNN doesn't have forward pass")
    
    def predict(self, user_ids, item_ids) -> np.ndarray:
        """Predict scores for user-item pairs"""
        if self.user_similarity is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if hasattr(user_ids, 'cpu'):
            user_ids = user_ids.cpu().numpy()
            item_ids = item_ids.cpu().numpy()
        
        scores = []
        for user_id, item_id in zip(user_ids, item_ids):
            score = self._predict_single(user_id, item_id)
            scores.append(score)
        
        return np.array(scores)
    
    def _predict_single(self, user_id: int, item_id: int) -> float:
        """Predict score for a single user-item pair"""
        # Get users who rated this item
        item_ratings = self.user_item_matrix[:, item_id].toarray().flatten()
        rated_users = np.where(item_ratings > 0)[0]
        
        if len(rated_users) == 0:
            return 0.0
        
        # Get similarities to these users
        similarities = self.user_similarity[user_id, rated_users]
        
        # Get top-k similar users
        if len(similarities) > self.k:
            top_k_idx = np.argsort(similarities)[-self.k:]
            similarities = similarities[top_k_idx]
            ratings = item_ratings[rated_users[top_k_idx]]
        else:
            ratings = item_ratings[rated_users]
        
        # Weighted average
        if similarities.sum() > 0:
            return (similarities * ratings).sum() / similarities.sum()
        return 0.0
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate recommendations for a user"""
        if self.user_similarity is None:
            raise ValueError("Model not fitted")
        
        # Get user's ratings
        user_ratings = self.user_item_matrix[user_id].toarray().flatten()
        rated_items = set(np.where(user_ratings > 0)[0])
        
        if exclude_items:
            rated_items.update(exclude_items)
        
        # Get similar users
        similarities = self.user_similarity[user_id]
        top_similar_idx = np.argsort(similarities)[-self.k:]
        
        # Aggregate scores from similar users
        scores = np.zeros(self.num_items)
        sim_sum = np.zeros(self.num_items)
        
        for sim_user in top_similar_idx:
            sim = similarities[sim_user]
            if sim > 0:
                sim_ratings = self.user_item_matrix[sim_user].toarray().flatten()
                mask = sim_ratings > 0
                scores[mask] += sim * sim_ratings[mask]
                sim_sum[mask] += sim
        
        # Normalize
        valid = sim_sum > 0
        scores[valid] /= sim_sum[valid]
        
        # Exclude rated items
        for item in rated_items:
            scores[item] = float('-inf')
        
        # Get top-k
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices 
                if scores[idx] > float('-inf')]
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'model_name': 'UserKNN',
            'num_users': self.num_users,
            'num_items': self.num_items,
            'k': self.k,
            'similarity': self.similarity,
            'num_parameters': 0
        }
    
    def parameters(self):
        return iter([])
    
    def eval(self):
        pass
    
    def train(self, mode=True):
        pass