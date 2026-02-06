"""
SVD++ (SVD Plus Plus) for Collaborative Filtering
Reference: Koren, "Factorization Meets the Neighborhood", KDD 2008
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Any

from models.base_model import BaseRecommender, ModelOutput


class SVDPlusPlus(BaseRecommender):
    """
    SVD++ model combining matrix factorization with implicit feedback.
    
    Extends basic SVD with implicit feedback from user history.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 use_implicit: bool = True,
                 l2_reg: float = 0.02,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.use_implicit = use_implicit
        self.l2_reg = l2_reg
        
        # User and item biases
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        
        # Latent factors
        self.user_factors = nn.Embedding(num_users, embedding_dim)
        self.item_factors = nn.Embedding(num_items, embedding_dim)
        
        # Implicit feedback factors (y_j in SVD++)
        if use_implicit:
            self.implicit_factors = nn.Embedding(num_items, embedding_dim)
        
        # User history for implicit feedback
        self.user_history = None
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.item_factors.weight, std=0.01)
        
        if self.use_implicit:
            nn.init.normal_(self.implicit_factors.weight, std=0.01)
    
    def set_user_history(self, user_history: Dict[int, List[int]]):
        """Set user interaction history for implicit feedback"""
        self.user_history = user_history
    
    def _get_implicit_feedback(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Compute implicit feedback component for users"""
        if not self.use_implicit or self.user_history is None:
            return torch.zeros(
                user_ids.size(0), self.embedding_dim,
                device=user_ids.device
            )
        
        batch_implicit = []
        
        for user_id in user_ids.cpu().numpy():
            if user_id in self.user_history:
                history = self.user_history[user_id]
                if len(history) > 0:
                    # Limit history size for efficiency
                    history = history[:100]
                    history_tensor = torch.tensor(history, device=user_ids.device)
                    implicit_emb = self.implicit_factors(history_tensor)
                    
                    # Normalize by sqrt of history length
                    norm_factor = np.sqrt(len(history))
                    implicit_sum = implicit_emb.sum(dim=0) / norm_factor
                    batch_implicit.append(implicit_sum)
                else:
                    batch_implicit.append(torch.zeros(self.embedding_dim, device=user_ids.device))
            else:
                batch_implicit.append(torch.zeros(self.embedding_dim, device=user_ids.device))
        
        return torch.stack(batch_implicit)
    
    def forward(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                ratings: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            user_ids: User IDs
            item_ids: Item IDs
            ratings: Target ratings (for loss computation)
        """
        # Biases
        u_bias = self.user_bias(user_ids).squeeze()
        i_bias = self.item_bias(item_ids).squeeze()
        
        # Latent factors
        u_factors = self.user_factors(user_ids)
        i_factors = self.item_factors(item_ids)
        
        # Add implicit feedback
        if self.use_implicit:
            implicit = self._get_implicit_feedback(user_ids)
            u_factors = u_factors + implicit
        
        # Prediction
        interaction = (u_factors * i_factors).sum(dim=1)
        prediction = self.global_bias + u_bias + i_bias + interaction
        
        loss = None
        if ratings is not None:
            # MSE loss
            mse_loss = nn.functional.mse_loss(prediction, ratings)
            
            # L2 regularization
            l2_loss = self.l2_reg * (
                u_factors.norm(2).pow(2) +
                i_factors.norm(2).pow(2) +
                u_bias.norm(2).pow(2) +
                i_bias.norm(2).pow(2)
            ) / user_ids.size(0)
            
            loss = mse_loss + l2_loss
        
        return ModelOutput(
            predictions=prediction,
            loss=loss,
            embeddings={'user': u_factors, 'item': i_factors}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        output = self.forward(user_ids, item_ids)
        return output.predictions
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        u_factors = self.user_factors(user_ids)
        if self.use_implicit:
            implicit = self._get_implicit_feedback(user_ids)
            u_factors = u_factors + implicit
        return u_factors
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_factors(item_ids)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        self.eval()
        
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=self.device)
            
            # Get user representation
            u_bias = self.user_bias(user_tensor)
            u_factors = self.get_user_embedding(user_tensor)
            
            # Score all items
            all_items = torch.arange(self.num_items, device=self.device)
            i_bias = self.item_bias(all_items)
            i_factors = self.item_factors(all_items)
            
            scores = (
                self.global_bias +
                u_bias +
                i_bias.squeeze() +
                (u_factors @ i_factors.T).squeeze()
            )
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))