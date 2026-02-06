"""
Loss functions for recommendation models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BPRLoss(nn.Module):
    """
    Bayesian Personalized Ranking Loss
    
    Reference: Rendle et al., "BPR: Bayesian Personalized Ranking", UAI 2009
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pos_scores: torch.Tensor, 
                neg_scores: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pos_scores: Scores for positive items
            neg_scores: Scores for negative items
            
        Returns:
            BPR loss
        """
        loss = -F.logsigmoid(pos_scores - neg_scores)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class BCELoss(nn.Module):
    """Binary Cross-Entropy Loss for implicit feedback"""
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)
    
    def forward(self, predictions: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(predictions, targets.float())


class MSELoss(nn.Module):
    """Mean Squared Error Loss for explicit ratings"""
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.loss_fn = nn.MSELoss(reduction=reduction)
    
    def forward(self, predictions: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(predictions, targets.float())


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for self-supervised learning
    
    Reference: Chen et al., "SimCLR", ICML 2020
    """
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z1: First view embeddings [batch_size, dim]
            z2: Second view embeddings [batch_size, dim]
            
        Returns:
            Contrastive loss
        """
        batch_size = z1.size(0)
        
        # Normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Compute similarity
        sim_matrix = torch.matmul(z1, z2.T) / self.temperature
        
        # Labels: diagonal elements are positives
        labels = torch.arange(batch_size, device=z1.device)
        
        # Cross entropy loss
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss


class MarginLoss(nn.Module):
    """Margin-based ranking loss"""
    
    def __init__(self, margin: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.margin = margin
        self.reduction = reduction
    
    def forward(self, pos_scores: torch.Tensor,
                neg_scores: torch.Tensor) -> torch.Tensor:
        loss = torch.clamp(self.margin - pos_scores + neg_scores, min=0)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class ShapleyLoss(nn.Module):
    """
    Loss function incorporating Shapley value-based fairness
    
    Combines recommendation accuracy with fairness regularization
    """
    
    def __init__(self, 
                 base_loss: str = 'bpr',
                 fairness_lambda: float = 0.1,
                 reduction: str = 'mean'):
        super().__init__()
        
        if base_loss == 'bpr':
            self.base_loss = BPRLoss(reduction=reduction)
        elif base_loss == 'bce':
            self.base_loss = BCELoss(reduction=reduction)
        else:
            self.base_loss = BPRLoss(reduction=reduction)
        
        self.fairness_lambda = fairness_lambda
    
    def forward(self, pos_scores: torch.Tensor,
                neg_scores: torch.Tensor,
                shapley_values: Optional[torch.Tensor] = None,
                provider_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            pos_scores: Positive scores
            neg_scores: Negative scores
            shapley_values: Shapley values for fairness
            provider_ids: Provider IDs for fairness computation
            
        Returns:
            Combined loss
        """
        # Base loss
        loss = self.base_loss(pos_scores, neg_scores)
        
        # Fairness regularization
        if shapley_values is not None and provider_ids is not None:
            fairness_loss = self._compute_fairness_loss(
                pos_scores, shapley_values, provider_ids
            )
            loss = loss + self.fairness_lambda * fairness_loss
        
        return loss
    
    def _compute_fairness_loss(self, scores: torch.Tensor,
                                shapley_values: torch.Tensor,
                                provider_ids: torch.Tensor) -> torch.Tensor:
        """Compute fairness regularization loss"""
        
        unique_providers = provider_ids.unique()
        
        if len(unique_providers) <= 1:
            return torch.tensor(0.0, device=scores.device)
        
        provider_scores = []
        provider_shapley = []
        
        for provider in unique_providers:
            mask = provider_ids == provider
            if mask.sum() > 0:
                provider_scores.append(scores[mask].mean())
                provider_shapley.append(shapley_values[mask].mean())
        
        if len(provider_scores) < 2:
            return torch.tensor(0.0, device=scores.device)
        
        provider_scores = torch.stack(provider_scores)
        provider_shapley = torch.stack(provider_shapley)
        
        # Normalize
        provider_scores = F.softmax(provider_scores, dim=0)
        provider_shapley = F.softmax(provider_shapley, dim=0)
        
        # KL divergence between score distribution and Shapley distribution
        fairness_loss = F.kl_div(
            provider_scores.log(), 
            provider_shapley, 
            reduction='batchmean'
        )
        
        return fairness_loss


class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss for contrastive learning
    
    Reference: Oord et al., "CPC", 2018
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, query: torch.Tensor,
                positive_key: torch.Tensor,
                negative_keys: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query: Query embeddings [batch_size, dim]
            positive_key: Positive key embeddings [batch_size, dim]
            negative_keys: Negative key embeddings [batch_size, num_neg, dim]
            
        Returns:
            InfoNCE loss
        """
        batch_size = query.size(0)
        
        # Normalize
        query = F.normalize(query, dim=1)
        positive_key = F.normalize(positive_key, dim=1)
        negative_keys = F.normalize(negative_keys, dim=2)
        
        # Positive scores
        pos_scores = (query * positive_key).sum(dim=1, keepdim=True)
        
        # Negative scores
        neg_scores = torch.bmm(negative_keys, query.unsqueeze(2)).squeeze(2)
        
        # Concatenate
        logits = torch.cat([pos_scores, neg_scores], dim=1) / self.temperature
        
        # Labels: first position is positive
        labels = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        
        return F.cross_entropy(logits, labels)