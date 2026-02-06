"""
Neural Graph Collaborative Filtering
Reference: Wang et al., "Neural Graph Collaborative Filtering", SIGIR 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class NGCF(BaseRecommender):
    """
    NGCF: Neural Graph Collaborative Filtering.
    
    Uses graph neural networks with feature transformation
    and non-linear activation for collaborative filtering.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 num_layers: int = 3,
                 hidden_dims: Optional[List[int]] = None,
                 dropout: float = 0.1,
                 message_dropout: float = 0.1,
                 l2_reg: float = 1e-5,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.message_dropout = message_dropout
        self.l2_reg = l2_reg
        
        if hidden_dims is None:
            hidden_dims = [embedding_dim] * num_layers
        self.hidden_dims = hidden_dims
        
        # Initial embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Graph convolution layers
        self.gc_layers = nn.ModuleList()
        self.bi_layers = nn.ModuleList()
        
        input_dim = embedding_dim
        for hidden_dim in hidden_dims:
            # W1 for self-connection
            self.gc_layers.append(nn.Linear(input_dim, hidden_dim))
            # W2 for bi-interaction
            self.bi_layers.append(nn.Linear(input_dim, hidden_dim))
            input_dim = hidden_dim
        
        # Dropout layers
        self.dropout_layer = nn.Dropout(dropout)
        self.message_dropout_layer = nn.Dropout(message_dropout)
        
        # Graph adjacency matrix
        self.norm_adj_matrix = None
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        for layer in self.gc_layers:
            nn.init.xavier_uniform_(layer.weight)
        for layer in self.bi_layers:
            nn.init.xavier_uniform_(layer.weight)
    
    def set_graph(self, user_item_matrix: np.ndarray):
        """Create normalized adjacency matrix"""
        n = self.num_users + self.num_items
        
        # Build adjacency matrix
        user_item_sparse = csr_matrix(user_item_matrix)
        rows, cols = user_item_sparse.nonzero()
        
        row_indices = np.concatenate([rows, cols + self.num_users])
        col_indices = np.concatenate([cols + self.num_users, rows])
        values = np.ones(len(row_indices))
        
        adj_matrix = csr_matrix((values, (row_indices, col_indices)), shape=(n, n))
        
        # Add self-loops
        adj_matrix = adj_matrix + csr_matrix(np.eye(n))
        
        # Normalize: D^(-1/2) * A * D^(-1/2)
        degree = np.array(adj_matrix.sum(axis=1)).flatten()
        degree_inv_sqrt = np.power(degree, -0.5)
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
        """Graph convolution propagation with feature transformation"""
        if self.norm_adj_matrix is None:
            raise ValueError("Graph not set. Call set_graph() first.")
        
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        embeddings_list = [all_embeddings]
        
        for layer_idx in range(self.num_layers):
            # Message aggregation
            side_embeddings = torch.sparse.mm(self.norm_adj_matrix, all_embeddings)
            
            # Self-connection term
            self_embeddings = self.gc_layers[layer_idx](all_embeddings)
            
            # Bi-interaction term
            bi_embeddings = self.bi_layers[layer_idx](all_embeddings * side_embeddings)
            
            # Combine with LeakyReLU
            all_embeddings = F.leaky_relu(self_embeddings + bi_embeddings)
            
            # Message dropout
            all_embeddings = self.message_dropout_layer(all_embeddings)
            
            # L2 normalize
            all_embeddings = F.normalize(all_embeddings, p=2, dim=1)
            
            embeddings_list.append(all_embeddings)
        
        # Concatenate all layers
        all_embeddings = torch.cat(embeddings_list, dim=1)
        
        user_embeddings = all_embeddings[:self.num_users]
        item_embeddings = all_embeddings[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def forward(self, user_ids: torch.Tensor,
                pos_item_ids: torch.Tensor,
                neg_item_ids: torch.Tensor) -> ModelOutput:
        """Forward pass for BPR training"""
        user_emb_all, item_emb_all = self._propagate()
        
        user_emb = user_emb_all[user_ids]
        pos_item_emb = item_emb_all[pos_item_ids]
        neg_item_emb = item_emb_all[neg_item_ids]
        
        # Apply dropout
        user_emb = self.dropout_layer(user_emb)
        pos_item_emb = self.dropout_layer(pos_item_emb)
        neg_item_emb = self.dropout_layer(neg_item_emb)
        
        # Compute scores
        pos_scores = (user_emb * pos_item_emb).sum(dim=-1)
        neg_scores = (user_emb * neg_item_emb).sum(dim=-1)
        
        # BPR loss
        bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        
        # L2 regularization on initial embeddings
        l2_loss = self.l2_reg * (
            self.user_embedding(user_ids).norm(2).pow(2) +
            self.item_embedding(pos_item_ids).norm(2).pow(2) +
            self.item_embedding(neg_item_ids).norm(2).pow(2)
        ) / user_ids.size(0)
        
        loss = bpr_loss + l2_loss
        
        return ModelOutput(
            predictions=pos_scores - neg_scores,
            loss=loss,
            embeddings={'user': user_emb, 'pos_item': pos_item_emb}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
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