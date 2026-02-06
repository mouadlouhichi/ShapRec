"""
Permutation-based Shapley Value Computation
"""

import numpy as np
from typing import List, Dict, Any, Optional, Callable, Set
import time
from itertools import permutations

from .base_shapley import BaseShapleyComputer, ShapleyResult


class PermutationShapley(BaseShapleyComputer):
    """
    Permutation-based Shapley value computation
    
    Similar to Monte Carlo but with more structured sampling.
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 players: List[Any],
                 cache_enabled: bool = True):
        super().__init__(value_function, players, cache_enabled)
    
    def compute(self,
                num_samples: int = 1000,
                antithetic: bool = True,
                stratified: bool = False,
                seed: Optional[int] = None) -> ShapleyResult:
        """
        Compute Shapley values with permutation sampling
        
        Args:
            num_samples: Number of permutation samples
            antithetic: Use antithetic sampling for variance reduction
            stratified: Use stratified sampling
            seed: Random seed
            
        Returns:
            ShapleyResult
        """
        if seed is not None:
            np.random.seed(seed)
        
        start_time = time.time()
        
        marginals = {p: [] for p in self.players}
        
        if stratified:
            samples = self._stratified_sampling(num_samples)
        else:
            samples = [np.random.permutation(self.players) for _ in range(num_samples)]
        
        for perm in samples:
            self._process_permutation(perm, marginals)
            
            # Antithetic variate
            if antithetic:
                anti_perm = perm[::-1]
                self._process_permutation(anti_perm, marginals)
        
        # Compute means and standard errors
        shapley_values = {}
        shapley_std = {}
        
        for player in self.players:
            values = marginals[player]
            shapley_values[player] = np.mean(values)
            shapley_std[player] = np.std(values) / np.sqrt(len(values))
        
        return ShapleyResult(
            values=shapley_values,
            std=shapley_std,
            computation_time=time.time() - start_time,
            num_samples=len(samples) * (2 if antithetic else 1),
            method="permutation"
        )
    
    def _process_permutation(self, perm: np.ndarray, 
                              marginals: Dict[Any, List[float]]):
        """Process a single permutation"""
        coalition = set()
        prev_value = self._get_coalition_value(coalition)
        
        for player in perm:
            coalition.add(player)
            curr_value = self._get_coalition_value(coalition)
            
            marginal = curr_value - prev_value
            marginals[player].append(marginal)
            
            prev_value = curr_value
    
    def _stratified_sampling(self, num_samples: int) -> List[np.ndarray]:
        """Generate stratified permutation samples"""
        n = self.n_players
        samples = []
        
        # For small n, use all permutations
        if n <= 6 and np.math.factorial(n) <= num_samples:
            for perm in permutations(self.players):
                samples.append(np.array(perm))
            return samples
        
        # Stratify by first element
        samples_per_start = num_samples // n
        
        for start_player in self.players:
            others = [p for p in self.players if p != start_player]
            
            for _ in range(samples_per_start):
                perm = [start_player] + list(np.random.permutation(others))
                samples.append(np.array(perm))
        
        return samples
    
    def compute_confidence_interval(self,
                                     result: ShapleyResult,
                                     confidence: float = 0.95) -> Dict[Any, tuple]:
        """
        Compute confidence intervals for Shapley values
        
        Args:
            result: ShapleyResult from compute()
            confidence: Confidence level
            
        Returns:
            Dict mapping player -> (lower, upper) bounds
        """
        from scipy import stats
        
        z = stats.norm.ppf((1 + confidence) / 2)
        
        intervals = {}
        for player in self.players:
            mean = result.values[player]
            std = result.std.get(player, 0) if result.std else 0
            
            intervals[player] = (
                mean - z * std,
                mean + z * std
            )
        
        return intervals