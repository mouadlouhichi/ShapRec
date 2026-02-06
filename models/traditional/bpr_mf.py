"""
Bayesian Personalized Ranking Matrix Factorization
Reference: Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit Feedback", UAI 2009
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple

from models.base_model import EmbeddingModel, ModelOutput


class BPRMF(EmbeddingModel):
    """
    BPR-MF: Matrix Factorization optimized with BPR loss
    
    Baseline for comparison with neural methods.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, l2_reg: float = 1e-4, **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.l2_reg = l2_reg
        
        # User and item biases
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        
        self._init_biases()
    
    def _init_biases(self):
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
    
    def forward(self, user_ids: torch.Tensor, 
                pos_item_ids: torch.Tensor,
                neg_item_ids: torch.Tensor) -> ModelOutput:
        """
        Forward pass for BPR training
        
        Args:
            user_ids: User IDs [batch_size]
            pos_item_ids: Positive item IDs [batch_size]
            neg_item_ids: Negative item IDs [batch_size]
        """
        # Get embeddings
        user_emb = self.user_embedding(user_ids)
        pos_emb = self.item_embedding(pos_item_ids)
        neg_emb = self.item_embedding(neg_item_ids)
        
        # Compute scores
        pos_scores = (user_emb * pos_emb).sum(dim=-1)
        pos_scores += self.user_bias(user_ids).squeeze()
        pos_scores += self.item_bias(pos_item_ids).squeeze()
        pos_scores += self.global_bias
        
        neg_scores = (user_emb * neg_emb).sum(dim=-1)
        neg_scores += self.user_bias(user_ids).squeeze()
        neg_scores += self.item_bias(neg_item_ids).squeeze()
        neg_scores += self.global_bias
        
        # BPR loss
        bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        
        # L2 regularization
        l2_loss = self.l2_reg * (
            user_emb.norm(2).pow(2) +
            pos_emb.norm(2).pow(2) +
            neg_emb.norm(2).pow(2)
        ) / user_ids.shape[0]
        
        total_loss = bpr_loss + l2_loss
        
        return ModelOutput(
            predictions=pos_scores - neg_scores,
            loss=total_loss,
            embeddings={'user': user_emb, 'pos_item': pos_emb, 'neg_item': neg_emb}
        )
    
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        scores = (user_emb * item_emb).sum(dim=-1)
        scores += self.user_bias(user_ids).squeeze(-1)
        scores += self.item_bias(item_ids).squeeze(-1)
        scores += self.global_bias
        
        return scores