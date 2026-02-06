"""
Graph Convolution Collaborative Filtering
Reference: Chen et al., "Revisiting Graph Based Collaborative Filtering", 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class GCCF(BaseRecommender):
    """
    GCCF: Graph Convolution Collaborative Filtering.
    
    Simplified GCN without feature transformation,
    similar to LightGCN but with different normalization.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 num_layers: int = 2,
                 alpha: float = 0.1,
                 l2_reg: float = 1e-5,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.num_layers = num_layers
        self.alpha = alpha  # Residual connection weight
        self.l2_reg = l2_reg
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Layer-specific weights (optional)
        self.layer_weights = nn.Parameter(
            torch.ones(num_layers + 1) / (num_layers + 1)
        )
        
        # Graph adjacency
        self.norm_adj_matrix = None
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def set_graph(self, user_item_matrix: np.ndarray):
        """Create normalized adjacency matrix"""
        n = self.num_users + self.num_items
        
        user_item_sparse = csr_matrix(user_item_matrix)
        rows, cols = user_item_sparse.nonzero()
        
        row_indices = np.concatenate([rows, cols + self.num_users])
        col_indices = np.concatenate([cols + self.num_users, rows])
        values = np.ones(len(row_indices))
        
        adj_matrix = csr_matrix((values, (row_indices, col_indices)), shape=(n, n))
        
        # Row normalization: D^(-1) * A
        degree = np.array(adj_matrix.sum(axis=1)).flatten()
        degree_inv = np.power(degree + 1e-8, -1)
        degree_inv[np.isinf(degree_inv)] = 0.0
        
        D_inv = csr_matrix((degree_inv, (range(n), range(n))), shape=(n, n))
        norm_adj = D_inv @ adj_matrix
        
        # Convert to torch
        norm_adj_coo = norm_adj.tocoo()
        indices = torch.LongTensor([norm_adj_coo.row, norm_adj_coo.col])
        values = torch.FloatTensor(norm_adj_coo.data)
        
        self.norm_adj_matrix = torch.sparse_coo_tensor(
            indices, values, (n, n)
        ).to(self.device)
    
    def _propagate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Graph propagation with residual connections"""
        if self.norm_adj_matrix is None:
            raise ValueError("Graph not set")
        
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        # Initial embeddings
        embeddings_list = [all_embeddings]
        
        current = all_embeddings
        
        for layer in range(self.num_layers):
            # Aggregate neighbors
            neighbor_emb = torch.sparse.mm(self.norm_adj_matrix, current)
            
            # Residual connection
            current = (1 - self.alpha) * neighbor_emb + self.alpha * all_embeddings
            
            embeddings_list.append(current)
        
        # Weighted sum of layers
        layer_weights = F.softmax(self.layer_weights, dim=0)
        
        final_embeddings = torch.zeros_like(all_embeddings)
        for i, emb in enumerate(embeddings_list):
            final_embeddings += layer_weights[i] * emb
        
        user_embeddings = final_embeddings[:self.num_users]
        item_embeddings = final_embeddings[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def forward(self, user_ids: torch.Tensor,
                pos_item_ids: torch.Tensor,
                neg_item_ids: torch.Tensor) -> ModelOutput:
        user_emb_all, item_emb_all = self._propagate()
        
        user_emb = user_emb_all[user_ids]
        pos_item_emb = item_emb_all[pos_item_ids]
        neg_item_emb = item_emb_all[neg_item_ids]
        
        pos_scores = (user_emb * pos_item_emb).sum(dim=-1)
        neg_scores = (user_emb * neg_item_emb).sum(dim=-1)
        
        bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        
        l2_loss = self.l2_reg * (
            self.user_embedding(user_ids).norm(2).pow(2) +
            self.item_embedding(pos_item_ids).norm(2).pow(2) +
            self.item_embedding(neg_item_ids).norm(2).pow(2)
        ) / user_ids.size(0)
        
        return ModelOutput(
            predictions=pos_scores - neg_scores,
            loss=bpr_loss + l2_loss,
            embeddings={'user': user_emb, 'pos_item': pos_item_emb}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        user_emb_all, item_emb_all = self._propagate()
        return (user_emb_all[user_ids] * item_emb_all[item_ids]).sum(dim=-1)
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        user_emb_all, _ = self._propagate()
        return user_emb_all[user_ids]
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        _, item_emb_all = self._propagate()
        return item_emb_all[item_ids]
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        self.eval()
        
        with torch.no_grad():
            user_emb_all, item_emb_all = self._propagate()
            
            scores = torch.matmul(user_emb_all[user_id], item_emb_all.T)
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))