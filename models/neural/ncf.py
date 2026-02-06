"""
Neural Collaborative Filtering
Reference: He et al., "Neural Collaborative Filtering", WWW 2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from models.base_model import BaseRecommender, ModelOutput


class GMF(BaseRecommender):
    """Generalized Matrix Factorization"""
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.xavier_uniform_(self.output_layer.weight)
    
    def forward(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> ModelOutput:
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        element_product = user_emb * item_emb
        logits = self.output_layer(element_product).squeeze(-1)
        
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        
        return ModelOutput(
            predictions=torch.sigmoid(logits),
            loss=loss,
            embeddings={'user': user_emb, 'item': item_emb}
        )
    
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        output = self.forward(user_ids, item_ids)
        return output.predictions
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_embedding(user_ids)
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(item_ids)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        self.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_id] * self.num_items, device=self.device)
            item_tensor = torch.arange(self.num_items, device=self.device)
            
            scores = self.predict(user_tensor, item_tensor)
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))


class MLP(BaseRecommender):
    """Multi-Layer Perceptron for CF"""
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 hidden_dims: List[int] = [256, 128, 64],
                 dropout: float = 0.1, **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP layers
        layers = []
        input_dim = embedding_dim * 2
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
    
    def forward(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> ModelOutput:
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        concat = torch.cat([user_emb, item_emb], dim=-1)
        hidden = self.mlp(concat)
        logits = self.output_layer(hidden).squeeze(-1)
        
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        
        return ModelOutput(
            predictions=torch.sigmoid(logits),
            loss=loss,
            embeddings={'user': user_emb, 'item': item_emb}
        )
    
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        output = self.forward(user_ids, item_ids)
        return output.predictions
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_embedding(user_ids)
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(item_ids)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        self.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_id] * self.num_items, device=self.device)
            item_tensor = torch.arange(self.num_items, device=self.device)
            
            scores = self.predict(user_tensor, item_tensor)
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))


class NeuMF(BaseRecommender):
    """
    Neural Matrix Factorization (NeuMF)
    Combines GMF and MLP for better performance
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 hidden_dims: List[int] = [256, 128, 64],
                 dropout: float = 0.1,
                 pretrained_gmf: Optional[GMF] = None,
                 pretrained_mlp: Optional[MLP] = None,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        # GMF embeddings
        self.gmf_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.gmf_item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP embeddings
        self.mlp_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.mlp_item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP layers
        layers = []
        input_dim = embedding_dim * 2
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Final prediction layer
        self.output_layer = nn.Linear(embedding_dim + hidden_dims[-1], 1)
        
        self._init_weights()
        
        # Load pretrained if provided
        if pretrained_gmf:
            self._load_pretrained_gmf(pretrained_gmf)
        if pretrained_mlp:
            self._load_pretrained_mlp(pretrained_mlp)
    
    def _init_weights(self):
        for embedding in [self.gmf_user_embedding, self.gmf_item_embedding,
                         self.mlp_user_embedding, self.mlp_item_embedding]:
            nn.init.normal_(embedding.weight, std=0.01)
        
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        
        nn.init.xavier_uniform_(self.output_layer.weight)
    
    def _load_pretrained_gmf(self, gmf: GMF):
        self.gmf_user_embedding.weight.data.copy_(gmf.user_embedding.weight.data)
        self.gmf_item_embedding.weight.data.copy_(gmf.item_embedding.weight.data)
    
    def _load_pretrained_mlp(self, mlp: MLP):
        self.mlp_user_embedding.weight.data.copy_(mlp.user_embedding.weight.data)
        self.mlp_item_embedding.weight.data.copy_(mlp.item_embedding.weight.data)
        
        for (name1, param1), (name2, param2) in zip(
            self.mlp.named_parameters(), mlp.mlp.named_parameters()
        ):
            param1.data.copy_(param2.data)
    
    def forward(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> ModelOutput:
        # GMF part
        gmf_user = self.gmf_user_embedding(user_ids)
        gmf_item = self.gmf_item_embedding(item_ids)
        gmf_output = gmf_user * gmf_item
        
        # MLP part
        mlp_user = self.mlp_user_embedding(user_ids)
        mlp_item = self.mlp_item_embedding(item_ids)
        mlp_input = torch.cat([mlp_user, mlp_item], dim=-1)
        mlp_output = self.mlp(mlp_input)
        
        # Combine
        concat = torch.cat([gmf_output, mlp_output], dim=-1)
        logits = self.output_layer(concat).squeeze(-1)
        
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        
        return ModelOutput(
            predictions=torch.sigmoid(logits),
            loss=loss,
            embeddings={
                'gmf_user': gmf_user, 'gmf_item': gmf_item,
                'mlp_user': mlp_user, 'mlp_item': mlp_item
            }
        )
    
    def predict(self, user_ids: torch.Tensor, 
                item_ids: torch.Tensor) -> torch.Tensor:
        output = self.forward(user_ids, item_ids)
        return output.predictions
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        gmf = self.gmf_user_embedding(user_ids)
        mlp = self.mlp_user_embedding(user_ids)
        return torch.cat([gmf, mlp], dim=-1)
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        gmf = self.gmf_item_embedding(item_ids)
        mlp = self.mlp_item_embedding(item_ids)
        return torch.cat([gmf, mlp], dim=-1)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        self.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_id] * self.num_items, device=self.device)
            item_tensor = torch.arange(self.num_items, device=self.device)
            
            scores = self.predict(user_tensor, item_tensor)
            
            if exclude_items:
                scores[exclude_items] = float('-inf')
            
            top_scores, top_indices = torch.topk(scores, top_k)
            
            return list(zip(
                top_indices.cpu().numpy().tolist(),
                top_scores.cpu().numpy().tolist()
            ))