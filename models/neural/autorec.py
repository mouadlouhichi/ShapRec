"""
AutoRec: Autoencoders Meet Collaborative Filtering
Reference: Sedhain et al., "AutoRec: Autoencoders Meet Collaborative Filtering", WWW 2015
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class AutoRec(BaseRecommender):
    """
    AutoRec: Autoencoder-based Collaborative Filtering.
    
    Two variants:
    - I-AutoRec: Item-based (reconstructs item rating vectors)
    - U-AutoRec: User-based (reconstructs user rating vectors)
    """
    
    def __init__(self, num_users: int, num_items: int,
                 hidden_dim: int = 256,
                 mode: str = 'item',  # 'item' or 'user'
                 dropout: float = 0.0,
                 l2_reg: float = 0.001,
                 **kwargs):
        # Set embedding_dim based on hidden_dim
        super().__init__(num_users, num_items, hidden_dim, **kwargs)
        
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.dropout_rate = dropout
        self.l2_reg = l2_reg
        
        if mode == 'item':
            input_dim = num_users
        else:  # user
            input_dim = num_items
        
        # Encoder
        self.encoder = nn.Linear(input_dim, hidden_dim)
        
        # Decoder
        self.decoder = nn.Linear(hidden_dim, input_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.zeros_(self.decoder.bias)
    
    def forward(self, ratings: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            ratings: Rating vectors [batch_size, input_dim]
            mask: Binary mask for observed ratings [batch_size, input_dim]
        """
        # Encode
        hidden = torch.sigmoid(self.encoder(ratings))
        hidden = self.dropout(hidden)
        
        # Decode
        recon = self.decoder(hidden)
        
        # Compute loss only on observed ratings
        if mask is None:
            mask = (ratings != 0).float()
        
        # MSE loss on observed entries
        diff = (recon - ratings) * mask
        recon_loss = (diff ** 2).sum() / mask.sum()
        
        # L2 regularization
        l2_loss = self.l2_reg * (
            self.encoder.weight.norm(2).pow(2) +
            self.decoder.weight.norm(2).pow(2)
        )
        
        loss = recon_loss + l2_loss
        
        return ModelOutput(
            predictions=recon,
            loss=loss,
            embeddings={'hidden': hidden}
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                rating_matrix: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        self.eval()
        
        with torch.no_grad():
            if self.mode == 'item':
                # Item-based: input is item rating vector across all users
                item_ratings = rating_matrix[:, item_ids].T  # [num_items_batch, num_users]
                output = self.forward(item_ratings)
                # Get predictions for specific users
                scores = output.predictions[torch.arange(len(item_ids)), user_ids]
            else:
                # User-based: input is user rating vector across all items
                user_ratings = rating_matrix[user_ids]  # [num_users_batch, num_items]
                output = self.forward(user_ratings)
                # Get predictions for specific items
                scores = output.predictions[torch.arange(len(user_ids)), item_ids]
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  rating_matrix: Optional[torch.Tensor] = None) -> List[Tuple[int, float]]:
        """Generate recommendations"""
        if rating_matrix is None:
            raise ValueError("AutoRec requires rating matrix for prediction")
        
        self.eval()
        
        with torch.no_grad():
            if self.mode == 'user':
                # Get user's rating vector
                user_ratings = rating_matrix[user_id].unsqueeze(0)
                output = self.forward(user_ratings.to(self.device))
                scores = output.predictions.squeeze()
            else:
                # Item-based: need to predict for all items
                all_item_ratings = rating_matrix.T.to(self.device)  # [num_items, num_users]
                output = self.forward(all_item_ratings)
                scores = output.predictions[:, user_id]
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))


class DeepAutoRec(BaseRecommender):
    """
    Deep AutoRec: Multi-layer autoencoder for CF
    """
    
    def __init__(self, num_users: int, num_items: int,
                 hidden_dims: List[int] = [256, 128],
                 mode: str = 'user',
                 dropout: float = 0.2,
                 **kwargs):
        super().__init__(num_users, num_items, hidden_dims[-1], **kwargs)
        
        self.mode = mode
        
        if mode == 'item':
            input_dim = num_users
        else:
            input_dim = num_items
        
        # Encoder
        encoder_layers = []
        current_dim = input_dim
        
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder (mirror of encoder)
        decoder_layers = []
        
        for hidden_dim in reversed(hidden_dims[:-1]):
            decoder_layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(current_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, ratings: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> ModelOutput:
        hidden = self.encoder(ratings)
        recon = self.decoder(hidden)
        
        if mask is None:
            mask = (ratings != 0).float()
        
        diff = (recon - ratings) * mask
        loss = (diff ** 2).sum() / mask.sum()
        
        return ModelOutput(
            predictions=recon,
            loss=loss,
            embeddings={'hidden': hidden}
        )