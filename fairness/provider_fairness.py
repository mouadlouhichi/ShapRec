"""
Provider/Supplier Fairness for Two-Sided Marketplaces
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict

from .metrics import gini_coefficient, exposure_disparity


class ProviderFairnessManager:
    """
    Manage provider fairness in recommendations
    
    Ensures fair exposure for item providers/suppliers
    based on their Shapley-computed contributions.
    """
    
    def __init__(self,
                 item_to_provider: Dict[int, int],
                 fairness_lambda: float = 0.3,
                 min_exposure: float = 0.01,
                 max_exposure: float = 0.5):
        """
        Args:
            item_to_provider: Mapping from item ID to provider ID
            fairness_lambda: Trade-off between relevance and fairness
            min_exposure: Minimum exposure guarantee per provider
            max_exposure: Maximum exposure cap per provider
        """
        self.item_to_provider = item_to_provider
        self.fairness_lambda = fairness_lambda
        self.min_exposure = min_exposure
        self.max_exposure = max_exposure
        
        # Build provider -> items mapping
        self.provider_items = defaultdict(set)
        for item, provider in item_to_provider.items():
            self.provider_items[provider].add(item)
        
        self.num_providers = len(self.provider_items)
        
        # Shapley values for providers
        self.provider_shapley: Dict[int, float] = {}
        
        # Target exposure distribution
        self.target_exposure: Dict[int, float] = {}
        
        # Track actual exposure
        self.actual_exposure: Dict[int, float] = defaultdict(float)
        self.total_recommendations = 0
    
    def set_provider_shapley(self, shapley_values: Dict[int, float]):
        """
        Set Shapley values for providers
        
        Args:
            shapley_values: Dict mapping provider -> Shapley value
        """
        self.provider_shapley = shapley_values
        
        # Compute target exposure from Shapley values
        self._compute_target_exposure()
    
    def _compute_target_exposure(self):
        """Compute target exposure distribution from Shapley values"""
        # Normalize Shapley values to get target distribution
        total_shapley = sum(max(0, v) for v in self.provider_shapley.values())
        
        if total_shapley == 0:
            # Equal distribution if no Shapley values
            self.target_exposure = {
                p: 1.0 / self.num_providers 
                for p in self.provider_items.keys()
            }
        else:
            self.target_exposure = {
                p: max(0, self.provider_shapley.get(p, 0)) / total_shapley
                for p in self.provider_items.keys()
            }
        
        # Apply min/max constraints
        for provider in self.target_exposure:
            self.target_exposure[provider] = np.clip(
                self.target_exposure[provider],
                self.min_exposure,
                self.max_exposure
            )
        
        # Renormalize
        total = sum(self.target_exposure.values())
        if total > 0:
            for provider in self.target_exposure:
                self.target_exposure[provider] /= total
    
    def compute_fairness_score(self, item_id: int, 
                                current_ranking: List[int]) -> float:
        """
        Compute fairness bonus for adding an item
        
        Args:
            item_id: Item to evaluate
            current_ranking: Items already in ranking
            
        Returns:
            Fairness bonus score
        """
        if item_id not in self.item_to_provider:
            return 0.0
        
        provider = self.item_to_provider[item_id]
        
        if provider not in self.target_exposure:
            return 0.0
        
        # Compute current provider distribution in ranking
        provider_counts = defaultdict(int)
        for item in current_ranking:
            if item in self.item_to_provider:
                p = self.item_to_provider[item]
                provider_counts[p] += 1
        
        total_items = len(current_ranking) + 1
        
        # Current exposure for this provider
        current_exposure = provider_counts[provider] / total_items
        target = self.target_exposure[provider]
        
        # Fairness bonus: higher if under-represented
        if current_exposure < target:
            return (target - current_exposure) * self.fairness_lambda
        else:
            return 0.0
    
    def rerank_for_fairness(self, 
                            initial_ranking: List[Tuple[int, float]],
                            top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Re-rank items to improve provider fairness
        
        Args:
            initial_ranking: List of (item_id, relevance_score)
            top_k: Number of items to return
            
        Returns:
            Fair re-ranked list
        """
        if not self.target_exposure:
            return initial_ranking[:top_k]
        
        candidates = list(initial_ranking)
        result = []
        current_provider_counts = defaultdict(int)
        
        for position in range(min(top_k, len(candidates))):
            best_item = None
            best_score = float('-inf')
            best_idx = -1
            
            for idx, (item_id, relevance) in enumerate(candidates):
                # Relevance component
                relevance_score = (1 - self.fairness_lambda) * relevance
                
                # Fairness component
                provider = self.item_to_provider.get(item_id)
                if provider is not None:
                    current_count = current_provider_counts[provider]
                    total = position + 1
                    current_share = current_count / total
                    target_share = self.target_exposure.get(provider, 0)
                    
                    # Bonus for under-represented providers
                    fairness_bonus = max(0, target_share - current_share)
                    fairness_score = self.fairness_lambda * fairness_bonus
                else:
                    fairness_score = 0
                
                combined = relevance_score + fairness_score
                
                if combined > best_score:
                    best_score = combined
                    best_item = item_id
                    best_idx = idx
            
            if best_item is not None:
                result.append((best_item, candidates[best_idx][1]))
                
                provider = self.item_to_provider.get(best_item)
                if provider is not None:
                    current_provider_counts[provider] += 1
                
                candidates.pop(best_idx)
        
        return result
    
    def update_exposure(self, recommendations: List[int]):
        """Update tracked exposure from recommendations"""
        self.total_recommendations += 1
        
        for rank, item in enumerate(recommendations):
            provider = self.item_to_provider.get(item)
            if provider is not None:
                # Position-weighted exposure
                exposure = 1.0 / np.log2(rank + 2)
                self.actual_exposure[provider] += exposure
    
    def get_fairness_metrics(self) -> Dict[str, float]:
        """Get current fairness metrics"""
        if self.total_recommendations == 0:
            return {'gini': 0.0, 'disparity': 0.0}
        
        # Normalize actual exposure
        total_exposure = sum(self.actual_exposure.values())
        normalized_exposure = {
            p: e / total_exposure if total_exposure > 0 else 0
            for p, e in self.actual_exposure.items()
        }
        
        exposures = np.array(list(normalized_exposure.values()))
        
        return {
            'gini': gini_coefficient(exposures),
            'disparity': exposure_disparity(normalized_exposure, self.target_exposure),
            'min_exposure': float(exposures.min()) if len(exposures) > 0 else 0,
            'max_exposure': float(exposures.max()) if len(exposures) > 0 else 0,
            'num_active_providers': len(self.actual_exposure)
        }
    
    def reset_tracking(self):
        """Reset exposure tracking"""
        self.actual_exposure = defaultdict(float)
        self.total_recommendations = 0


def compute_provider_shapley(model,
                             users: List[int],
                             provider_items: Dict[int, Set[int]],
                             num_samples: int = 100) -> Dict[int, float]:
    """
    Compute Shapley values for providers
    
    Args:
        model: Recommendation model
        users: List of users to evaluate on
        provider_items: Dict mapping provider -> set of items
        num_samples: Monte Carlo samples
        
    Returns:
        Dict mapping provider -> Shapley value
    """
    providers = list(provider_items.keys())
    n_providers = len(providers)
    
    shapley_values = {p: 0.0 for p in providers}
    
    for _ in range(num_samples):
        # Random permutation of providers
        perm = np.random.permutation(providers)
        
        prev_quality = 0.0
        included_items = set()
        
        for provider in perm:
            # Add this provider's items
            included_items.update(provider_items[provider])
            
            # Evaluate quality with current item set
            quality = _evaluate_with_items(model, users, included_items)
            
            # Marginal contribution
            shapley_values[provider] += (quality - prev_quality)
            prev_quality = quality
    
    # Average over samples
    for provider in shapley_values:
        shapley_values[provider] /= num_samples
    
    return shapley_values


def _evaluate_with_items(model, users: List[int], 
                         available_items: Set[int]) -> float:
    """Evaluate recommendation quality with limited item set"""
    if len(available_items) == 0:
        return 0.0
    
    total_score = 0.0
    count = 0
    
    for user_id in users[:100]:  # Sample users
        try:
            recs = model.recommend(user_id, top_k=10)
            
            # Filter to available items
            filtered = [(item, score) for item, score in recs 
                       if item in available_items]
            
            if filtered:
                total_score += filtered[0][1]  # Top item score
                count += 1
        except:
            continue
    
    return total_score / count if count > 0 else 0.0