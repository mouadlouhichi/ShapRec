"""
Variational Autoencoder for Collaborative Filtering
Reference: Liang et al., "Variational Autoencoders for Collaborative Filtering", WWW 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional

from models.base_model import BaseRecommender, ModelOutput


class VAECF(BaseRecommender):
    """
    Variational Autoencoder for Collaborative Filtering (VAE-CF).
    
    Uses variational inference to learn user representations.
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 hidden_dims: List[int] = [256, 128],
                 dropout: float = 0.5,
                 beta: float = 0.2,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.beta = beta  # KL divergence weight
        
        # Encoder
        encoder_layers = []
        input_dim = num_items
        
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(hidden_dims[-1], embedding_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], embedding_dim)
        
        # Decoder
        decoder_layers = []
        input_dim = embedding_dim
        
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh()
            ])
            input_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], num_items))
        self.decoder = nn.Sequential(*decoder_layers)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution parameters"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, 
                       logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling"""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to reconstruction"""
        return self.decoder(z)
    
    def forward(self, user_ratings: torch.Tensor,
                user_ids: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass
        
        Args:
            user_ratings: User rating vectors [batch_size, num_items]
            user_ids: Optional user IDs
        """
        # Normalize input
        x = F.normalize(user_ratings, p=2, dim=1)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Encode
        mu, logvar = self.encode(x)
        
        # Sample latent
        z = self.reparameterize(mu, logvar)
        
        # Decode
        recon = self.decode(z)
        
        # Compute loss
        # Reconstruction loss (multinomial likelihood)
        recon_loss = -torch.mean(
            torch.sum(F.log_softmax(recon, dim=1) * user_ratings, dim=1)
        )
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(
            torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )
        
        # Total loss with beta-VAE weighting
        loss = recon_loss + self.beta * kl_loss
        
        return ModelOutput(
            predictions=recon,
            loss=loss,
            embeddings={'z': z, 'mu': mu},
            auxiliary_outputs={
                'recon_loss': recon_loss,
                'kl_loss': kl_loss
            }
        )
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                user_ratings: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        if user_ratings is None:
            raise ValueError("VAE-CF requires user rating vectors for prediction")
        
        output = self.forward(user_ratings)
        
        # Extract scores for specific items
        batch_size = user_ids.size(0)
        scores = output.predictions[torch.arange(batch_size), item_ids]
        
        return scores
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None,
                  user_ratings: Optional[torch.Tensor] = None) -> List[Tuple[int, float]]:
        """Generate recommendations"""
        if user_ratings is None:
            raise ValueError("VAE-CF requires user rating vector")
        
        self.eval()
        
        with torch.no_grad():
            if user_ratings.dim() == 1:
                user_ratings = user_ratings.unsqueeze(0)
            
            output = self.forward(user_ratings.to(self.device))
            scores = output.predictions.squeeze()
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))
    
    def get_user_embedding(self, user_ratings: torch.Tensor) -> torch.Tensor:
        """Get user embedding from rating vector"""
        x = F.normalize(user_ratings, p=2, dim=-1)
        mu, _ = self.encode(x)
        return mu


class MultiVAE(VAECF):
    """
    Multi-VAE: Multinomial VAE for implicit feedback
    Same as VAECF but with different naming convention
    """
    pass