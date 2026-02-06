"""
GRU4Rec: Session-based Recommendations with Recurrent Neural Networks
Reference: Hidasi et al., "Session-based Recommendations with RNNs", ICLR 2016
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class GRU4Rec(BaseRecommender):
    """
    GRU4Rec: GRU-based Sequential Recommendation.
    
    Uses GRU to model user interaction sequences.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 hidden_dim: int = 128,
                 num_layers: int = 1,
                 dropout: float = 0.2,
                 loss_type: str = 'bpr',
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.loss_type = loss_type
        
        # Item embedding
        self.item_embedding = nn.Embedding(
            num_items + 1, embedding_dim, padding_idx=0
        )
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, num_items)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_embedding.weight[1:])
        nn.init.xavier_uniform_(self.output_layer.weight)
        
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, item_seq: torch.Tensor,
                seq_lengths: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None,
                neg_items: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            item_seq: Item sequence [batch_size, seq_length]
            seq_lengths: Actual sequence lengths
            targets: Target items [batch_size]
            neg_items: Negative items [batch_size, num_neg]
        """
        batch_size, seq_length = item_seq.shape
        
        # Embedding
        item_emb = self.item_embedding(item_seq)
        item_emb = self.dropout(item_emb)
        
        # GRU encoding
        if seq_lengths is not None:
            # Pack padded sequence
            packed = nn.utils.rnn.pack_padded_sequence(
                item_emb, seq_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, hidden = self.gru(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        else:
            output, hidden = self.gru(item_emb)
        
        # Get last hidden state
        if seq_lengths is not None:
            # Get hidden at actual sequence end
            idx = (seq_lengths - 1).view(-1, 1, 1).expand(-1, 1, self.hidden_dim)
            final_hidden = output.gather(1, idx.to(output.device)).squeeze(1)
        else:
            final_hidden = output[:, -1, :]
        
        # Output logits
        logits = self.output_layer(final_hidden)
        
        # Compute loss
        loss = None
        if targets is not None:
            if self.loss_type == 'ce':
                loss = F.cross_entropy(logits, targets)
            elif self.loss_type == 'bpr' and neg_items is not None:
                pos_scores = logits[torch.arange(batch_size), targets]
                neg_scores = logits.gather(1, neg_items).mean(dim=1)
                loss = -F.logsigmoid(pos_scores - neg_scores).mean()
            else:
                loss = F.cross_entropy(logits, targets)
        
        return ModelOutput(
            predictions=logits,
            loss=loss,
            embeddings={'hidden': final_hidden}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                user_sequences: Optional[Dict[int, List[int]]] = None) -> torch.Tensor:
        if user_sequences is None:
            raise ValueError("GRU4Rec requires user sequences")
        
        sequences = []
        lengths = []
        
        for user_id in user_ids.cpu().numpy():
            seq = user_sequences.get(int(user_id), [0])
            sequences.append(seq[-50:])  # Limit length
            lengths.append(len(sequences[-1]))
        
        # Pad sequences
        max_len = max(lengths)
        padded = []
        for seq in sequences:
            padded.append([0] * (max_len - len(seq)) + seq)
        
        item_seq = torch.tensor(padded, device=self.device)
        seq_lengths = torch.tensor(lengths)
        
        output = self.forward(item_seq, seq_lengths)
        
        # Get scores for target items
        batch_size = len(user_ids)
        scores = output.predictions[torch.arange(batch_size), item_ids]
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  user_sequence: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        if user_sequence is None or len(user_sequence) == 0:
            user_sequence = [0]
        
        self.eval()
        
        with torch.no_grad():
            item_seq = torch.tensor([user_sequence[-50:]], device=self.device)
            
            output = self.forward(item_seq)
            scores = output.predictions.squeeze()
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))