"""
Calibrated Recommendations
Ensures recommendations match user preference distributions
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class CalibrationManager:
    """
    Manager for calibrated recommendations
    
    Ensures category distribution in recommendations
    matches user's historical preferences.
    """
    
    def __init__(self,
                 item_categories: Dict[int, str],
                 calibration_lambda: float = 0.5):
        """
        Args:
            item_categories: Mapping from item ID to category
            calibration_lambda: Trade-off between relevance and calibration
        """
        self.item_categories = item_categories
        self.calibration_lambda = calibration_lambda
        
        # All unique categories
        self.all_categories = set(item_categories.values())
        
        # User preference distributions
        self.user_preferences: Dict[int, Dict[str, float]] = {}
    
    def compute_user_preferences(self, user_history: Dict[int, List[int]]):
        """
        Compute preference distribution for each user
        
        Args:
            user_history: Dict mapping user -> list of interacted items
        """
        for user_id, items in user_history.items():
            category_counts = defaultdict(int)
            
            for item in items:
                if item in self.item_categories:
                    cat = self.item_categories[item]
                    category_counts[cat] += 1
            
            total = sum(category_counts.values())
            
            if total > 0:
                self.user_preferences[user_id] = {
                    cat: count / total 
                    for cat, count in category_counts.items()
                }
            else:
                # Uniform distribution
                self.user_preferences[user_id] = {
                    cat: 1.0 / len(self.all_categories) 
                    for cat in self.all_categories
                }
    
    def get_target_distribution(self, user_id: int) -> Dict[str, float]:
        """Get target category distribution for a user"""
        return self.user_preferences.get(user_id, {})
    
    def compute_kl_divergence(self, p: Dict[str, float], 
                               q: Dict[str, float]) -> float:
        """Compute KL divergence between two distributions"""
        kl = 0.0
        
        for cat in p:
            p_val = p.get(cat, 1e-10)
            q_val = q.get(cat, 1e-10)
            
            if p_val > 0:
                kl += p_val * np.log(p_val / q_val)
        
        return kl
    
    def calibrate_ranking(self,
                          user_id: int,
                          initial_ranking: List[Tuple[int, float]],
                          top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Re-rank items for calibration
        
        Args:
            user_id: User ID
            initial_ranking: List of (item_id, score)
            top_k: Number of items to return
            
        Returns:
            Calibrated ranking
        """
        if user_id not in self.user_preferences:
            return initial_ranking[:top_k]
        
        target_dist = self.user_preferences[user_id]
        
        candidates = list(initial_ranking)
        result = []
        current_counts = defaultdict(int)
        
        for position in range(min(top_k, len(candidates))):
            best_item = None
            best_score = float('-inf')
            best_idx = -1
            
            for idx, (item_id, relevance) in enumerate(candidates):
                # Compute current distribution if we add this item
                cat = self.item_categories.get(item_id)
                
                test_counts = current_counts.copy()
                if cat:
                    test_counts[cat] += 1
                
                total = sum(test_counts.values())
                if total > 0:
                    current_dist = {
                        c: test_counts[c] / total 
                        for c in test_counts
                    }
                else:
                    current_dist = {}
                
                # Calibration score (negative KL divergence)
                kl = self.compute_kl_divergence(target_dist, current_dist)
                calibration_score = -kl
                
                # Combined score
                combined = (
                    (1 - self.calibration_lambda) * relevance + 
                    self.calibration_lambda * calibration_score
                )
                
                if combined > best_score:
                    best_score = combined
                    best_item = item_id
                    best_idx = idx
            
            if best_item is not None:
                result.append((best_item, candidates[best_idx][1]))
                
                cat = self.item_categories.get(best_item)
                if cat:
                    current_counts[cat] += 1
                
                candidates.pop(best_idx)
        
        return result
    
    def compute_calibration_error(self,
                                   user_id: int,
                                   recommendations: List[int]) -> float:
        """
        Compute calibration error for recommendations
        
        Args:
            user_id: User ID
            recommendations: List of recommended items
            
        Returns:
            Calibration error (KL divergence)
        """
        if user_id not in self.user_preferences:
            return 0.0
        
        target_dist = self.user_preferences[user_id]
        
        # Compute recommended distribution
        category_counts = defaultdict(int)
        for item in recommendations:
            if item in self.item_categories:
                cat = self.item_categories[item]
                category_counts[cat] += 1
        
        total = sum(category_counts.values())
        
        if total == 0:
            return 0.0
        
        rec_dist = {cat: count / total for cat, count in category_counts.items()}
        
        return self.compute_kl_divergence(target_dist, rec_dist)


def calibrate_recommendations(recommendations: List[Tuple[int, float]],
                               user_preferences: Dict[str, float],
                               item_categories: Dict[int, str],
                               calibration_lambda: float = 0.5,
                               top_k: int = 10) -> List[Tuple[int, float]]:
    """
    Standalone function to calibrate recommendations
    
    Args:
        recommendations: Initial ranking
        user_preferences: Target category distribution
        item_categories: Item -> category mapping
        calibration_lambda: Trade-off parameter
        top_k: Number of items to return
        
    Returns:
        Calibrated ranking
    """
    manager = CalibrationManager(
        item_categories=item_categories,
        calibration_lambda=calibration_lambda
    )
    
    # Manually set preferences
    manager.user_preferences[0] = user_preferences
    
    return manager.calibrate_ranking(0, recommendations, top_k)