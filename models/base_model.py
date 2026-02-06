"""
Base model class for all recommendation models
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from dataclasses import dataclass


@dataclass
class ModelOutput:
    """Standard output format for all models"""
    predictions: torch.Tensor
    loss: Optional[torch.Tensor] = None
    embeddings: Optional[Dict[str, torch.Tensor]] = None
    attention_weights: Optional[torch.Tensor] = None
    auxiliary_outputs: Optional[Dict[str, Any]] = None


class BaseRecommender(nn.Module, ABC):
    """
    Abstract base class for all recommendation models.
    Ensures consistent interface for fair comparison.
    """
    
    def __init__(self, num_users: int, num_items: int, 
                 embedding_dim: int = 64, **kwargs):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.config = kwargs
        
        # Track model statistics
        self._num_parameters = None
        self._training_time = 0
        self._inference_time = 0
    
    @abstractmethod
    def forward(self, *args, **kwargs) -> ModelOutput:
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        pass
    
    @abstractmethod
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate top-k recommendations for a user"""
        pass
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Get user embeddings - override if model has user embeddings"""
        raise NotImplementedError
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Get item embeddings - override if model has item embeddings"""
        raise NotImplementedError
    
    def get_all_item_embeddings(self) -> torch.Tensor:
        """Get embeddings for all items"""
        item_ids = torch.arange(self.num_items).to(self.device)
        return self.get_item_embedding(item_ids)
    
    @property
    def device(self) -> torch.device:
        """Get model device"""
        return next(self.parameters()).device
    
    @property
    def num_parameters(self) -> int:
        """Count trainable parameters"""
        if self._num_parameters is None:
            self._num_parameters = sum(
                p.numel() for p in self.parameters() if p.requires_grad
            )
        return self._num_parameters
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information for logging"""
        return {
            'model_name': self.__class__.__name__,
            'num_users': self.num_users,
            'num_items': self.num_items,
            'embedding_dim': self.embedding_dim,
            'num_parameters': self.num_parameters,
            'config': self.config
        }
    
    def save(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_info': self.get_model_info(),
            'config': self.config
        }
        torch.save(checkpoint, path)
    
    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """Load model from checkpoint"""
        checkpoint = torch.load(path, map_location=device)
        model_info = checkpoint['model_info']
        
        model = cls(
            num_users=model_info['num_users'],
            num_items=model_info['num_items'],
            embedding_dim=model_info['embedding_dim'],
            **checkpoint.get('config', {})
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        return model


class EmbeddingModel(BaseRecommender):
    """Base class for embedding-based models"""
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        self._init_embeddings()
    
    def _init_embeddings(self):
        """Initialize embeddings"""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_embedding(user_ids)
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(item_ids)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate recommendations"""
        self.eval()
        
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=self.device)
            user_emb = self.get_user_embedding(user_tensor)
            
            all_items = torch.arange(self.num_items, device=self.device)
            item_embs = self.get_item_embedding(all_items)
            
            # Compute scores
            scores = torch.matmul(user_emb, item_embs.T).squeeze()
            
            # Exclude items
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            # Get top-k
            top_scores, top_indices = torch.topk(scores, min(top_k, self.num_items))
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))