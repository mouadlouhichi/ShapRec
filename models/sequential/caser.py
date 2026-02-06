"""
Caser: Personalized Top-N Sequential Recommendation via Convolutional Sequence Embedding
Reference: Tang & Wang, "Caser", WSDM 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class Caser(BaseRecommender):
    """
    Caser: Convolutional Sequence Embedding Recommendation.
    
    Uses horizontal and vertical convolutions to capture
    sequential patterns.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 seq_length: int = 5,
                 num_horizontal_filters: int = 16,
                 num_vertical_filters: int = 4,
                 filter_sizes: List[int] = [2, 3, 4],
                 dropout: float = 0.5,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.seq_length = seq_length
        self.num_horizontal = num_horizontal_filters
        self.num_vertical = num_vertical_filters
        self.filter_sizes = filter_sizes
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        
        # Horizontal convolutions (for union-level patterns)
        self.horizontal_convs = nn.ModuleList([
            nn.Conv2d(1, num_horizontal_filters, (h, embedding_dim))
            for h in filter_sizes
        ])
        
        # Vertical convolution (for point-level patterns)
        self.vertical_conv = nn.Conv2d(1, num_vertical_filters, (seq_length, 1))
        
        # Fully connected layers
        horizontal_dim = num_horizontal_filters * len(filter_sizes)
        vertical_dim = num_vertical_filters * embedding_dim
        
        self.fc1 = nn.Linear(horizontal_dim + vertical_dim, embedding_dim)
        self.fc2 = nn.Linear(embedding_dim * 2, num_items)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight[1:])
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
    
    def forward(self, user_ids: torch.Tensor,
                item_seq: torch.Tensor,
                targets: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            user_ids: User IDs [batch_size]
            item_seq: Item sequence [batch_size, seq_length]
            targets: Target items [batch_size]
        """
        batch_size = user_ids.size(0)
        
        # User embedding
        user_emb = self.user_embedding(user_ids)
        
        # Item sequence embedding
        item_emb = self.item_embedding(item_seq)  # [batch, seq_len, emb_dim]
        item_emb = item_emb.unsqueeze(1)  # [batch, 1, seq_len, emb_dim]
        
        # Horizontal convolutions
        horizontal_outputs = []
        for conv in self.horizontal_convs:
            h = F.relu(conv(item_emb))  # [batch, num_filters, seq_len-h+1, 1]
            h = h.squeeze(3)
            h = F.max_pool1d(h, h.size(2)).squeeze(2)  # [batch, num_filters]
            horizontal_outputs.append(h)
        
        horizontal_out = torch.cat(horizontal_outputs, dim=1)
        
        # Vertical convolution
        vertical_out = F.relu(self.vertical_conv(item_emb))  # [batch, num_filters, 1, emb_dim]
        vertical_out = vertical_out.view(batch_size, -1)  # [batch, num_filters * emb_dim]
        
        # Combine convolution outputs
        conv_out = torch.cat([horizontal_out, vertical_out], dim=1)
        conv_out = self.dropout(conv_out)
        
        # FC layer
        fc_out = F.relu(self.fc1(conv_out))
        
        # Combine with user embedding
        combined = torch.cat([fc_out, user_emb], dim=1)
        combined = self.dropout(combined)
        
        # Output
        logits = self.fc2(combined)
        
        # Loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits, targets)
        
        return ModelOutput(
            predictions=logits,
            loss=loss,
            embeddings={'user': user_emb, 'sequence': fc_out}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                user_sequences: Optional[Dict[int, List[int]]] = None) -> torch.Tensor:
        if user_sequences is None:
            raise ValueError("Caser requires user sequences")
        
        sequences = []
        
        for user_id in user_ids.cpu().numpy():
            seq = user_sequences.get(int(user_id), [])
            
            if len(seq) >= self.seq_length:
                seq = seq[-self.seq_length:]
            else:
                seq = [0] * (self.seq_length - len(seq)) + seq
            
            sequences.append(seq)
        
        item_seq = torch.tensor(sequences, device=self.device)
        
        output = self.forward(user_ids, item_seq)
        
        batch_size = len(user_ids)
        scores = output.predictions[torch.arange(batch_size), item_ids]
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  user_sequence: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        if user_sequence is None:
            user_sequence = []
        
        self.eval()
        
        with torch.no_grad():
            # Prepare sequence
            if len(user_sequence) >= self.seq_length:
                seq = user_sequence[-self.seq_length:]
            else:
                seq = [0] * (self.seq_length - len(user_sequence)) + user_sequence
            
            user_tensor = torch.tensor([user_id], device=self.device)
            item_seq = torch.tensor([seq], device=self.device)
            
            output = self.forward(user_tensor, item_seq)
            scores = output.predictions.squeeze()
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))