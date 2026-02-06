"""
Self-Attentive Sequential Recommendation (SASRec)
Reference: Kang & McAuley, "Self-Attentive Sequential Recommendation", ICDM 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Dict, Any

from models.base_model import BaseRecommender, ModelOutput


class SASRec(BaseRecommender):
    """
    SASRec: Self-Attention based Sequential Recommendation
    
    State-of-the-art sequential recommendation model.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 max_seq_length: int = 50,
                 num_heads: int = 2,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.max_seq_length = max_seq_length
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Item embedding (add 1 for padding)
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        
        # Positional embedding
        self.position_embedding = nn.Embedding(max_seq_length, embedding_dim)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_embedding.weight[1:])  # Skip padding
        nn.init.xavier_uniform_(self.position_embedding.weight)
    
    def _create_attention_mask(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask"""
        mask = torch.triu(
            torch.ones(seq_length, seq_length, device=device),
            diagonal=1
        ).bool()
        return mask
    
    def forward(self, item_seq: torch.Tensor,
                pos_items: Optional[torch.Tensor] = None,
                neg_items: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            item_seq: Item sequence [batch_size, seq_length]
            pos_items: Positive next items [batch_size]
            neg_items: Negative items [batch_size]
        """
        batch_size, seq_length = item_seq.shape
        
        # Create padding mask
        padding_mask = (item_seq == 0)
        
        # Get embeddings
        item_emb = self.item_embedding(item_seq)
        
        # Add positional embeddings
        positions = torch.arange(seq_length, device=item_seq.device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)
        
        hidden = self.dropout(item_emb + pos_emb)
        hidden = self.layer_norm(hidden)
        
        # Causal attention mask
        attn_mask = self._create_attention_mask(seq_length, item_seq.device)
        
        # Transformer encoding
        hidden = self.transformer_encoder(
            hidden,
            mask=attn_mask,
            src_key_padding_mask=padding_mask
        )
        
        # Get last hidden state for each sequence
        # Find the last non-padding position
        seq_lengths = (item_seq != 0).sum(dim=1) - 1
        seq_lengths = seq_lengths.clamp(min=0)
        
        batch_indices = torch.arange(batch_size, device=item_seq.device)
        final_hidden = hidden[batch_indices, seq_lengths]
        
        loss = None
        predictions = None
        
        if pos_items is not None:
            pos_emb = self.item_embedding(pos_items)
            pos_scores = (final_hidden * pos_emb).sum(dim=-1)
            
            if neg_items is not None:
                neg_emb = self.item_embedding(neg_items)
                neg_scores = (final_hidden * neg_emb).sum(dim=-1)
                
                # BPR loss
                loss = -F.logsigmoid(pos_scores - neg_scores).mean()
                predictions = pos_scores - neg_scores
            else:
                predictions = pos_scores
        
        return ModelOutput(
            predictions=predictions,
            loss=loss,
            embeddings={'sequence': final_hidden},
            attention_weights=None  # Could extract from transformer
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                user_sequences: Optional[Dict[int, List[int]]] = None) -> torch.Tensor:
        """
        Predict scores for user-item pairs
        
        Args:
            user_ids: User IDs
            item_ids: Item IDs
            user_sequences: Dict mapping user_id -> item sequence
        """
        if user_sequences is None:
            raise ValueError("SASRec requires user sequences for prediction")
        
        batch_size = len(user_ids)
        sequences = []
        
        for user_id in user_ids.cpu().numpy():
            seq = user_sequences.get(int(user_id), [])
            # Pad or truncate
            if len(seq) >= self.max_seq_length:
                seq = seq[-self.max_seq_length:]
            else:
                seq = [0] * (self.max_seq_length - len(seq)) + seq
            sequences.append(seq)
        
        item_seq = torch.tensor(sequences, device=self.device)
        
        # Get sequence representations
        output = self.forward(item_seq)
        seq_repr = output.embeddings['sequence']
        
        # Get item embeddings
        item_emb = self.item_embedding(item_ids)
        
        # Compute scores
        scores = (seq_repr * item_emb).sum(dim=-1)
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  user_sequence: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate top-k recommendations for a user"""
        if user_sequence is None:
            raise ValueError("SASRec requires user sequence for recommendation")
        
        self.eval()
        
        with torch.no_grad():
            # Prepare sequence
            if len(user_sequence) >= self.max_seq_length:
                seq = user_sequence[-self.max_seq_length:]
            else:
                seq = [0] * (self.max_seq_length - len(user_sequence)) + user_sequence
            
            item_seq = torch.tensor([seq], device=self.device)
            
            # Get sequence representation
            output = self.forward(item_seq)
            seq_repr = output.embeddings['sequence'].squeeze(0)
            
            # Compute scores for all items
            all_item_emb = self.item_embedding.weight[1:]  # Exclude padding
            scores = torch.matmul(seq_repr, all_item_emb.T)
            
            # Exclude items
            if exclude_items:
                # Adjust indices (items are 1-indexed in embedding)
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        # Add 1 because 0 is padding
        return self.item_embedding(item_ids + 1)