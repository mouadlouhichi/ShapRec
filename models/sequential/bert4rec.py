"""
BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations
Reference: Sun et al., "BERT4Rec: Sequential Recommendation with Bidirectional Encoder", CIKM 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class BERT4Rec(BaseRecommender):
    """
    BERT4Rec: Bidirectional Encoder for Sequential Recommendation.
    
    Uses masked language modeling objective for training.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 max_seq_length: int = 50,
                 num_heads: int = 2,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 mask_prob: float = 0.2,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.max_seq_length = max_seq_length
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mask_prob = mask_prob
        
        # Special tokens
        self.mask_token = num_items  # Use num_items as mask token
        self.pad_token = 0
        
        # Item embedding (add 2 for padding and mask)
        self.item_embedding = nn.Embedding(
            num_items + 2, embedding_dim, padding_idx=0
        )
        
        # Positional embedding
        self.position_embedding = nn.Embedding(max_seq_length, embedding_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Output projection
        self.output_layer = nn.Linear(embedding_dim, num_items + 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_embedding.weight[1:])
        nn.init.xavier_uniform_(self.position_embedding.weight)
        nn.init.xavier_uniform_(self.output_layer.weight)
    
    def _mask_sequence(self, item_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Mask items in sequence for training
        
        Returns:
            masked_seq, labels, mask positions
        """
        batch_size, seq_length = item_seq.shape
        
        masked_seq = item_seq.clone()
        labels = torch.full_like(item_seq, -100)  # Ignore index for loss
        
        for i in range(batch_size):
            for j in range(seq_length):
                if item_seq[i, j] != self.pad_token:
                    if np.random.random() < self.mask_prob:
                        labels[i, j] = item_seq[i, j]
                        
                        prob = np.random.random()
                        if prob < 0.8:
                            # 80% mask
                            masked_seq[i, j] = self.mask_token
                        elif prob < 0.9:
                            # 10% random
                            masked_seq[i, j] = np.random.randint(1, self.num_items)
                        # 10% keep original
        
        return masked_seq, labels
    
    def forward(self, item_seq: torch.Tensor,
                masked: bool = True) -> ModelOutput:
        """
        Forward pass
        
        Args:
            item_seq: Item sequence [batch_size, seq_length]
            masked: Whether to apply masking for training
        """
        batch_size, seq_length = item_seq.shape
        
        # Masking for training
        if masked and self.training:
            input_seq, labels = self._mask_sequence(item_seq)
        else:
            input_seq = item_seq
            labels = None
        
        # Padding mask
        padding_mask = (input_seq == self.pad_token)
        
        # Embeddings
        item_emb = self.item_embedding(input_seq)
        
        positions = torch.arange(seq_length, device=item_seq.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)
        
        hidden = self.layer_norm(self.dropout(item_emb + pos_emb))
        
        # Transformer
        hidden = self.transformer(
            hidden,
            src_key_padding_mask=padding_mask
        )
        
        # Output logits
        logits = self.output_layer(hidden)
        
        # Compute loss
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.num_items + 1),
                labels.view(-1),
                ignore_index=-100
            )
        
        return ModelOutput(
            predictions=logits,
            loss=loss,
            embeddings={'hidden': hidden}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                user_sequences: Optional[Dict[int, List[int]]] = None) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        if user_sequences is None:
            raise ValueError("BERT4Rec requires user sequences")
        
        batch_size = len(user_ids)
        sequences = []
        
        for user_id in user_ids.cpu().numpy():
            seq = user_sequences.get(int(user_id), [])
            
            if len(seq) >= self.max_seq_length:
                seq = seq[-self.max_seq_length + 1:] + [self.mask_token]
            else:
                seq = [0] * (self.max_seq_length - len(seq) - 1) + seq + [self.mask_token]
            
            sequences.append(seq)
        
        item_seq = torch.tensor(sequences, device=self.device)
        
        output = self.forward(item_seq, masked=False)
        
        # Get logits at mask position (last position)
        last_logits = output.predictions[:, -1, :]
        
        # Get scores for target items
        scores = last_logits[torch.arange(batch_size), item_ids]
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  user_sequence: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate recommendations"""
        if user_sequence is None:
            raise ValueError("BERT4Rec requires user sequence")
        
        self.eval()
        
        with torch.no_grad():
            # Prepare sequence with mask at end
            if len(user_sequence) >= self.max_seq_length:
                seq = user_sequence[-self.max_seq_length + 1:] + [self.mask_token]
            else:
                seq = [0] * (self.max_seq_length - len(user_sequence) - 1) + user_sequence + [self.mask_token]
            
            item_seq = torch.tensor([seq], device=self.device)
            
            output = self.forward(item_seq, masked=False)
            
            # Get predictions at mask position
            scores = output.predictions[0, -1, :self.num_items]
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(item_ids + 1)  # Shift for padding