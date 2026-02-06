"""
LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
Reference: He et al., "LightGCN: Simplifying and Powering Graph Convolution Network", SIGIR 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Optional, Tuple, Dict, Any

from models.base_model import BaseRecommender, ModelOutput


class LightGCN(BaseRecommender):
    """
    LightGCN model for collaborative filtering.
    
    State-of-the-art graph-based recommendation model.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.0,
                 l2_reg: float = 1e-5,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.l2_reg = l2_reg
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Graph will be set during training
        self.norm_adj_matrix = None
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def set_graph(self, user_item_matrix: np.ndarray):
        """
        Create normalized adjacency matrix from user-item interactions
        
        Args:
            user_item_matrix: [num_users x num_items] interaction matrix
        """
        # Create adjacency matrix
        # [num_users + num_items, num_users + num_items]
        n = self.num_users + self.num_items
        
        # Build sparse matrix
        user_item_sparse = csr_matrix(user_item_matrix)
        rows, cols = user_item_sparse.nonzero()
        
        # User-item edges
        row_indices = np.concatenate([rows, cols + self.num_users])
        col_indices = np.concatenate([cols + self.num_users, rows])
        
        values = np.ones(len(row_indices))
        
        adj_matrix = csr_matrix((values, (row_indices, col_indices)), shape=(n, n))
        
        # Normalize: D^(-1/2) * A * D^(-1/2)
        degree = np.array(adj_matrix.sum(axis=1)).flatten()
        degree_inv_sqrt = np.power(degree + 1e-8, -0.5)
        degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
        
        D_inv_sqrt = csr_matrix((degree_inv_sqrt, (range(n), range(n))), shape=(n, n))
        norm_adj = D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        # Convert to torch sparse tensor
        norm_adj_coo = norm_adj.tocoo()
        indices = torch.LongTensor([norm_adj_coo.row, norm_adj_coo.col])
        values = torch.FloatTensor(norm_adj_coo.data)
        
        self.norm_adj_matrix = torch.sparse_coo_tensor(
            indices, values, (n, n)
        ).to(self.device)
    
    def _propagate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform graph convolution propagation
        
        Returns:
            Final user and item embeddings after aggregation
        """
        if self.norm_adj_matrix is None:
            raise ValueError("Graph not set. Call set_graph() first.")
        
        # Initial embeddings
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        embeddings_list = [all_embeddings]
        
        # Multi-layer propagation
        for layer in range(self.num_layers):
            all_embeddings = torch.sparse.mm(self.norm_adj_matrix, all_embeddings)
            
            if self.dropout > 0 and self.training:
                all_embeddings = F.dropout(all_embeddings, p=self.dropout)
            
            embeddings_list.append(all_embeddings)
        
        # Average all layers
        all_embeddings = torch.stack(embeddings_list, dim=0).mean(dim=0)
        
        user_embeddings = all_embeddings[:self.num_users]
        item_embeddings = all_embeddings[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def forward(self, user_ids: torch.Tensor,
                pos_item_ids: torch.Tensor,
                neg_item_ids: torch.Tensor) -> ModelOutput:
        """
        Forward pass for BPR training
        """
        user_emb_all, item_emb_all = self._propagate()
        
        user_emb = user_emb_all[user_ids]
        pos_item_emb = item_emb_all[pos_item_ids]
        neg_item_emb = item_emb_all[neg_item_ids]
        
        # BPR scores
        pos_scores = (user_emb * pos_item_emb).sum(dim=-1)
        neg_scores = (user_emb * neg_item_emb).sum(dim=-1)
        
        # BPR loss
        bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        
        # L2 regularization on initial embeddings
        user_emb_init = self.user_embedding(user_ids)
        pos_item_emb_init = self.item_embedding(pos_item_ids)
        neg_item_emb_init = self.item_embedding(neg_item_ids)
        
        l2_loss = self.l2_reg * (
            user_emb_init.norm(2).pow(2) +
            pos_item_emb_init.norm(2).pow(2) +
            neg_item_emb_init.norm(2).pow(2)
        ) / user_ids.shape[0]
        
        total_loss = bpr_loss + l2_loss
        
        return ModelOutput(
            predictions=pos_scores - neg_scores,
            loss=total_loss,
            embeddings={
                'user': user_emb,
                'pos_item': pos_item_emb,
                'neg_item': neg_item_emb
            }
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        user_emb_all, item_emb_all = self._propagate()
        
        user_emb = user_emb_all[user_ids]
        item_emb = item_emb_all[item_ids]
        
        return (user_emb * item_emb).sum(dim=-1)
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        user_emb_all, _ = self._propagate()
        return user_emb_all[user_ids]
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        _, item_emb_all = self._propagate()
        return item_emb_all[item_ids]
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate top-k recommendations"""
        self.eval()
        
        with torch.no_grad():
            user_emb_all, item_emb_all = self._propagate()
            
            user_emb = user_emb_all[user_id]
            scores = torch.matmul(user_emb, item_emb_all.T)
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info['num_layers'] = self.num_layers
        return info