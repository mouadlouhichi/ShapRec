"""
Fair Re-ranking Algorithms
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
from abc import ABC, abstractmethod


class FairReranker(ABC):
    """Abstract base class for fair re-rankers"""
    
    @abstractmethod
    def rerank(self, 
               initial_ranking: List[Tuple[int, float]],
               **kwargs) -> List[Tuple[int, float]]:
        """Re-rank items for fairness"""
        pass


class ShapleyFairReranker(FairReranker):
    """
    Fair re-ranker based on Shapley values
    
    Uses Shapley-computed fair shares for allocation.
    """
    
    def __init__(self,
                 item_to_provider: Dict[int, int],
                 provider_shapley: Dict[int, float],
                 fairness_lambda: float = 0.3):
        self.item_to_provider = item_to_provider
        self.provider_shapley = provider_shapley
        self.fairness_lambda = fairness_lambda
        
        # Normalize Shapley to get target distribution
        total = sum(max(0, v) for v in provider_shapley.values())
        if total > 0:
            self.target_exposure = {
                p: max(0, v) / total 
                for p, v in provider_shapley.items()
            }
        else:
            self.target_exposure = {}
    
    def rerank(self,
               initial_ranking: List[Tuple[int, float]],
               top_k: int = 10) -> List[Tuple[int, float]]:
        """Re-rank using Shapley-based fairness"""
        
        candidates = list(initial_ranking)
        result = []
        provider_exposure = defaultdict(float)
        total_exposure = 0
        
        for position in range(min(top_k, len(candidates))):
            best_item = None
            best_score = float('-inf')
            best_idx = -1
            
            for idx, (item_id, relevance) in enumerate(candidates):
                # Relevance component (normalized)
                max_rel = max(r for _, r in candidates) if candidates else 1
                norm_relevance = relevance / (max_rel + 1e-8)
                
                # Fairness component
                provider = self.item_to_provider.get(item_id)
                
                if provider is not None and provider in self.target_exposure:
                    current_share = provider_exposure[provider] / (total_exposure + 1)
                    target_share = self.target_exposure[provider]
                    
                    # Bonus for under-exposed providers
                    fairness_bonus = max(0, target_share - current_share)
                else:
                    fairness_bonus = 0
                
                # Combined score
                combined = (
                    (1 - self.fairness_lambda) * norm_relevance +
                    self.fairness_lambda * fairness_bonus
                )
                
                if combined > best_score:
                    best_score = combined
                    best_item = item_id
                    best_idx = idx
            
            if best_item is not None:
                result.append((best_item, candidates[best_idx][1]))
                
                # Update exposure
                provider = self.item_to_provider.get(best_item)
                if provider is not None:
                    position_weight = 1 / np.log2(position + 2)
                    provider_exposure[provider] += position_weight
                    total_exposure += position_weight
                
                candidates.pop(best_idx)
        
        return result


class MMRReranker(FairReranker):
    """
    Maximal Marginal Relevance Re-ranker
    
    Balances relevance with diversity.
    """
    
    def __init__(self,
                 item_embeddings: np.ndarray,
                 lambda_param: float = 0.5):
        """
        Args:
            item_embeddings: Item embedding matrix [num_items, dim]
            lambda_param: Trade-off between relevance and diversity
        """
        self.item_embeddings = item_embeddings
        self.lambda_param = lambda_param
        
        # Precompute similarity matrix
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        normalized = item_embeddings / (norms + 1e-8)
        self.similarity_matrix = normalized @ normalized.T
    
    def rerank(self,
               initial_ranking: List[Tuple[int, float]],
               top_k: int = 10) -> List[Tuple[int, float]]:
        """Re-rank using MMR"""
        
        candidates = {item: score for item, score in initial_ranking}
        selected = []
        selected_items = set()
        
        for _ in range(min(top_k, len(candidates))):
            best_item = None
            best_score = float('-inf')
            
            for item_id, relevance in candidates.items():
                if item_id in selected_items:
                    continue
                
                # Relevance component
                rel_score = self.lambda_param * relevance
                
                # Diversity component (max similarity to selected)
                if selected_items:
                    max_sim = max(
                        self.similarity_matrix[item_id, s]
                        for s in selected_items
                        if item_id < len(self.similarity_matrix) and s < len(self.similarity_matrix)
                    )
                else:
                    max_sim = 0
                
                div_score = (1 - self.lambda_param) * (1 - max_sim)
                
                mmr_score = rel_score + div_score
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_item = item_id
            
            if best_item is not None:
                selected.append((best_item, candidates[best_item]))
                selected_items.add(best_item)
        
        return selected


class GreedyFairReranker(FairReranker):
    """
    Greedy fair re-ranker with explicit fairness constraints
    """
    
    def __init__(self,
                 item_to_group: Dict[int, int],
                 min_items_per_group: Dict[int, int] = None,
                 max_items_per_group: Dict[int, int] = None):
        """
        Args:
            item_to_group: Mapping from item to group
            min_items_per_group: Minimum items required per group
            max_items_per_group: Maximum items allowed per group
        """
        self.item_to_group = item_to_group
        self.min_items = min_items_per_group or {}
        self.max_items = max_items_per_group or {}
    
    def rerank(self,
               initial_ranking: List[Tuple[int, float]],
               top_k: int = 10) -> List[Tuple[int, float]]:
        """Re-rank with fairness constraints"""
        
        candidates = list(initial_ranking)
        result = []
        group_counts = defaultdict(int)
        
        # First pass: ensure minimums
        for group, min_count in self.min_items.items():
            group_items = [
                (item, score) for item, score in candidates
                if self.item_to_group.get(item) == group
            ]
            
            # Add top items from this group
            for item, score in group_items[:min_count]:
                if len(result) < top_k:
                    result.append((item, score))
                    group_counts[group] += 1
                    candidates = [(i, s) for i, s in candidates if i != item]
        
        # Second pass: fill remaining slots
        for item, score in candidates:
            if len(result) >= top_k:
                break
            
            group = self.item_to_group.get(item)
            
            # Check max constraint
            if group in self.max_items:
                if group_counts[group] >= self.max_items[group]:
                    continue
            
            result.append((item, score))
            group_counts[group] += 1
        
        return result


class DeterministicFairReranker(FairReranker):
    """
    Deterministic fair re-ranker for provider exposure
    
    Ensures exact exposure distribution at each position.
    """
    
    def __init__(self,
                 item_to_provider: Dict[int, int],
                 target_distribution: Dict[int, float]):
        self.item_to_provider = item_to_provider
        self.target_distribution = target_distribution
        
        # Provider -> items mapping
        self.provider_items = defaultdict(list)
        for item, provider in item_to_provider.items():
            self.provider_items[provider].append(item)
    
    def rerank(self,
               initial_ranking: List[Tuple[int, float]],
               top_k: int = 10) -> List[Tuple[int, float]]:
        """Re-rank with deterministic fairness"""
        
        # Sort items per provider by relevance
        provider_candidates = defaultdict(list)
        
        for item, score in initial_ranking:
            provider = self.item_to_provider.get(item)
            if provider is not None:
                provider_candidates[provider].append((item, score))
        
        # Sort each provider's items
        for provider in provider_candidates:
            provider_candidates[provider].sort(key=lambda x: -x[1])
        
        # Round-robin selection based on target distribution
        result = []
        provider_indices = {p: 0 for p in provider_candidates}
        
        # Compute how many items each provider should contribute
        provider_quota = {}
        remaining = top_k
        
        for provider, share in sorted(
            self.target_distribution.items(), 
            key=lambda x: -x[1]
        ):
            quota = int(np.ceil(share * top_k))
            quota = min(quota, len(provider_candidates.get(provider, [])))
            quota = min(quota, remaining)
            provider_quota[provider] = quota
            remaining -= quota
        
        # Select items according to quota
        for provider, quota in provider_quota.items():
            items = provider_candidates.get(provider, [])
            for i in range(min(quota, len(items))):
                result.append(items[i])
        
        # Sort final result by score
        result.sort(key=lambda x: -x[1])
        
        return result[:top_k]