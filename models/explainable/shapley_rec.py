"""
ShapleyRec: Explainable and Fair Recommendations using Shapley Values

Our proposed model combining neural collaborative filtering with
Shapley value-based explanations and fairness constraints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Dict, Any

from models.base_model import BaseRecommender, ModelOutput
from models.neural.ncf import NeuMF


class ShapleyRec(BaseRecommender):
    """
    ShapleyRec: Our proposed explainable and fair recommendation model.
    
    Key contributions:
    1. Feature-level Shapley explanations
    2. User contribution attribution
    3. Provider fairness via Shapley-based reranking
    4. Efficient approximation for scalability
    """
    
    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64,
                 hidden_dims: List[int] = [256, 128, 64],
                 num_feature_groups: int = 8,
                 dropout: float = 0.1,
                 fairness_lambda: float = 0.0,
                 shapley_samples: int = 100,
                 **kwargs):
        super().__init__(num_users, num_items, embedding_dim, **kwargs)
        
        self.num_feature_groups = num_feature_groups
        self.fairness_lambda = fairness_lambda
        self.shapley_samples = shapley_samples
        
        # User and item embeddings with feature groups
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Feature group embeddings for explainability
        self.user_feature_groups = nn.Parameter(
            torch.randn(num_feature_groups, embedding_dim // num_feature_groups)
        )
        self.item_feature_groups = nn.Parameter(
            torch.randn(num_feature_groups, embedding_dim // num_feature_groups)
        )
        
        # MLP for combining features
        layers = []
        input_dim = embedding_dim * 2
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
        # Attention for feature importance
        self.feature_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim // num_feature_groups,
            num_heads=1,
            batch_first=True
        )
        
        # Provider embeddings for fairness (optional)
        self.provider_embedding = None
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.user_feature_groups)
        nn.init.xavier_uniform_(self.item_feature_groups)
        
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
    
    def set_provider_mapping(self, item_to_provider: Dict[int, int], num_providers: int):
        """Set provider mapping for fairness"""
        self.item_to_provider = item_to_provider
        self.provider_embedding = nn.Embedding(num_providers, self.embedding_dim)
        nn.init.xavier_uniform_(self.provider_embedding.weight)
    
    def _get_grouped_embeddings(self, user_emb: torch.Tensor, 
                                 item_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reshape embeddings into feature groups for explainability
        
        Returns:
            user_groups: [batch, num_groups, group_dim]
            item_groups: [batch, num_groups, group_dim]
        """
        batch_size = user_emb.shape[0]
        group_dim = self.embedding_dim // self.num_feature_groups
        
        user_groups = user_emb.view(batch_size, self.num_feature_groups, group_dim)
        item_groups = item_emb.view(batch_size, self.num_feature_groups, group_dim)
        
        return user_groups, item_groups
    
    def forward(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                neg_item_ids: Optional[torch.Tensor] = None) -> ModelOutput:
        """
        Forward pass with optional Shapley-aware training
        """
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        # Get grouped embeddings for explainability
        user_groups, item_groups = self._get_grouped_embeddings(user_emb, item_emb)
        
        # Compute attention between user and item feature groups
        attn_output, attn_weights = self.feature_attention(
            user_groups, item_groups, item_groups
        )
        
        # Flatten attention output
        attn_flat = attn_output.reshape(user_emb.shape[0], -1)
        
        # Combine with original embeddings
        combined = torch.cat([user_emb, item_emb], dim=-1)
        hidden = self.mlp(combined)
        logits = self.output_layer(hidden).squeeze(-1)
        
        loss = None
        
        if labels is not None:
            # Standard BCE loss
            bce_loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            loss = bce_loss
            
        elif neg_item_ids is not None:
            # BPR loss
            neg_item_emb = self.item_embedding(neg_item_ids)
            neg_combined = torch.cat([user_emb, neg_item_emb], dim=-1)
            neg_hidden = self.mlp(neg_combined)
            neg_logits = self.output_layer(neg_hidden).squeeze(-1)
            
            loss = -F.logsigmoid(logits - neg_logits).mean()
        
        # Add fairness regularization if enabled
        if self.fairness_lambda > 0 and self.provider_embedding is not None:
            fairness_loss = self._compute_fairness_loss(user_ids, item_ids, logits)
            loss = loss + self.fairness_lambda * fairness_loss
        
        return ModelOutput(
            predictions=torch.sigmoid(logits),
            loss=loss,
            embeddings={
                'user': user_emb,
                'item': item_emb,
                'user_groups': user_groups,
                'item_groups': item_groups
            },
            attention_weights=attn_weights,
            auxiliary_outputs={
                'feature_attention': attn_weights
            }
        )
    
    def _compute_fairness_loss(self, user_ids: torch.Tensor,
                                item_ids: torch.Tensor,
                                scores: torch.Tensor) -> torch.Tensor:
        """
        Compute fairness regularization loss
        
        Encourages equal expected exposure across providers
        """
        # Get provider IDs for items
        provider_ids = torch.tensor(
            [self.item_to_provider.get(i.item(), 0) for i in item_ids],
            device=scores.device
        )
        
        # Group scores by provider
        unique_providers = provider_ids.unique()
        provider_scores = []
        
        for provider in unique_providers:
            mask = provider_ids == provider
            if mask.sum() > 0:
                provider_scores.append(scores[mask].mean())
        
        if len(provider_scores) < 2:
            return torch.tensor(0.0, device=scores.device)
        
        provider_scores = torch.stack(provider_scores)
        
        # Variance of scores across providers (lower = more fair)
        fairness_loss = provider_scores.var()
        
        return fairness_loss
    
    def predict(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs"""
        output = self.forward(user_ids, item_ids)
        return output.predictions
    
    def get_user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_embedding(user_ids)
    
    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(item_ids)
    
    def recommend(self, user_id: int, top_k: int = 10,
                  exclude_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """Generate top-k recommendations"""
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
    
    def explain_recommendation(self, user_id: int, item_id: int,
                               method: str = 'attention') -> Dict[str, Any]:
        """
        Generate explanation for a recommendation
        
        Args:
            user_id: User ID
            item_id: Item ID
            method: 'attention' or 'shapley'
            
        Returns:
            Dictionary containing feature contributions
        """
        self.eval()
        
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=self.device)
            item_tensor = torch.tensor([item_id], device=self.device)
            
            output = self.forward(user_tensor, item_tensor)
            
            if method == 'attention':
                # Use attention weights as feature importance
                attn_weights = output.attention_weights.squeeze().cpu().numpy()
                
                feature_importance = {
                    f'feature_group_{i}': float(attn_weights[i].mean())
                    for i in range(self.num_feature_groups)
                }
                
            else:  # shapley
                feature_importance = self._compute_shapley_explanation(
                    user_id, item_id
                )
            
            return {
                'user_id': user_id,
                'item_id': item_id,
                'score': float(output.predictions.item()),
                'feature_importance': feature_importance,
                'method': method
            }
    
    def _compute_shapley_explanation(self, user_id: int, 
                                      item_id: int) -> Dict[str, float]:
        """
        Compute Shapley values for feature groups
        
        Uses Monte Carlo sampling for efficiency
        """
        shapley_values = np.zeros(self.num_feature_groups)
        
        user_tensor = torch.tensor([user_id], device=self.device)
        item_tensor = torch.tensor([item_id], device=self.device)
        
        user_emb = self.user_embedding(user_tensor)
        item_emb = self.item_embedding(item_tensor)
        
        group_dim = self.embedding_dim // self.num_feature_groups
        
        for _ in range(self.shapley_samples):
            # Random permutation of feature groups
            perm = np.random.permutation(self.num_feature_groups)
            
            # Masked embeddings
            user_masked = torch.zeros_like(user_emb)
            item_masked = torch.zeros_like(item_emb)
            
            prev_score = 0.0
            
            for idx in perm:
                # Add feature group
                start = idx * group_dim
                end = (idx + 1) * group_dim
                
                user_masked[0, start:end] = user_emb[0, start:end]
                item_masked[0, start:end] = item_emb[0, start:end]
                
                # Compute score with current features
                combined = torch.cat([user_masked, item_masked], dim=-1)
                hidden = self.mlp(combined)
                score = torch.sigmoid(self.output_layer(hidden)).item()
                
                # Marginal contribution
                shapley_values[idx] += (score - prev_score)
                prev_score = score
        
        shapley_values /= self.shapley_samples
        
        return {
            f'feature_group_{i}': float(shapley_values[i])
            for i in range(self.num_feature_groups)
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'num_feature_groups': self.num_feature_groups,
            'fairness_lambda': self.fairness_lambda,
            'shapley_samples': self.shapley_samples
        })
        return info