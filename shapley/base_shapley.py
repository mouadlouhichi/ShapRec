"""
Base classes for Shapley value computation
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Set, Callable, Optional, Any
from dataclasses import dataclass
import time


@dataclass
class ShapleyResult:
    """Container for Shapley value results"""
    values: Dict[Any, float]
    std: Optional[Dict[Any, float]] = None
    convergence: Optional[float] = None
    computation_time: float = 0.0
    num_samples: int = 0
    method: str = "unknown"
    
    def to_array(self, keys: Optional[List] = None) -> np.ndarray:
        """Convert to numpy array"""
        if keys is None:
            keys = sorted(self.values.keys())
        return np.array([self.values.get(k, 0) for k in keys])
    
    def top_k(self, k: int = 10, absolute: bool = True) -> List[tuple]:
        """Get top-k contributors"""
        if absolute:
            sorted_items = sorted(
                self.values.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )
        else:
            sorted_items = sorted(
                self.values.items(),
                key=lambda x: x[1],
                reverse=True
            )
        return sorted_items[:k]
    
    def normalize(self) -> 'ShapleyResult':
        """Normalize values to sum to 1"""
        total = sum(abs(v) for v in self.values.values())
        if total > 0:
            normalized = {k: v / total for k, v in self.values.items()}
            return ShapleyResult(
                values=normalized,
                std=self.std,
                convergence=self.convergence,
                computation_time=self.computation_time,
                num_samples=self.num_samples,
                method=self.method
            )
        return self


class BaseShapleyComputer(ABC):
    """
    Abstract base class for Shapley value computation
    
    Implements the Shapley value formula:
    φ_i(v) = Σ_{S⊆N\{i}} [|S|!(n-|S|-1)!/n!] * [v(S∪{i}) - v(S)]
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 players: List[Any],
                 cache_enabled: bool = True):
        """
        Args:
            value_function: Function v(S) that returns value for coalition S
            players: List of player identifiers
            cache_enabled: Whether to cache coalition values
        """
        self.value_function = value_function
        self.players = list(players)
        self.n_players = len(players)
        self.player_to_idx = {p: i for i, p in enumerate(players)}
        
        self.cache_enabled = cache_enabled
        self._cache: Dict[frozenset, float] = {}
    
    def _get_coalition_value(self, coalition: Set) -> float:
        """Get value for a coalition (with caching)"""
        if self.cache_enabled:
            key = frozenset(coalition)
            if key not in self._cache:
                self._cache[key] = self.value_function(coalition)
            return self._cache[key]
        return self.value_function(coalition)
    
    @abstractmethod
    def compute(self, **kwargs) -> ShapleyResult:
        """Compute Shapley values"""
        pass
    
    def compute_exact(self) -> ShapleyResult:
        """
        Compute exact Shapley values (exponential complexity)
        Only feasible for small number of players (< 15)
        """
        import math
        from itertools import combinations
        
        if self.n_players > 15:
            raise ValueError("Exact computation not feasible for > 15 players")
        
        start_time = time.time()
        
        shapley_values = {p: 0.0 for p in self.players}
        n = self.n_players
        
        for player in self.players:
            others = [p for p in self.players if p != player]
            
            for size in range(len(others) + 1):
                for coalition in combinations(others, size):
                    coalition_set = set(coalition)
                    coalition_with_player = coalition_set | {player}
                    
                    # Shapley weight
                    weight = (
                        math.factorial(size) * 
                        math.factorial(n - size - 1) / 
                        math.factorial(n)
                    )
                    
                    # Marginal contribution
                    value_with = self._get_coalition_value(coalition_with_player)
                    value_without = self._get_coalition_value(coalition_set)
                    marginal = value_with - value_without
                    
                    shapley_values[player] += weight * marginal
        
        return ShapleyResult(
            values=shapley_values,
            computation_time=time.time() - start_time,
            num_samples=2 ** self.n_players,
            method="exact"
        )
    
    def verify_efficiency(self, result: ShapleyResult) -> float:
        """
        Verify efficiency axiom: Σ φ_i = v(N)
        
        Returns:
            Efficiency error (should be close to 0)
        """
        total_shapley = sum(result.values.values())
        grand_coalition_value = self._get_coalition_value(set(self.players))
        
        return abs(total_shapley - grand_coalition_value)
    
    def clear_cache(self):
        """Clear the coalition value cache"""
        self._cache.clear()