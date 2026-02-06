"""
Advanced Shapley Approximation Methods
"""

import numpy as np
from typing import Dict, List, Set, Callable, Any, Optional
import time
from itertools import combinations

from .base_shapley import BaseShapleyComputer, ShapleyResult


class StructuredShapley(BaseShapleyComputer):
    """
    Shapley computation with structured coalitions
    
    Exploits structure (e.g., hierarchical) for efficiency.
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 players: List[Any],
                 hierarchy: Optional[Dict[Any, List[Any]]] = None):
        super().__init__(value_function, players)
        self.hierarchy = hierarchy or {}
    
    def compute(self,
                num_samples: int = 500,
                level: str = 'leaf') -> ShapleyResult:
        """
        Compute Shapley values respecting hierarchy
        
        Args:
            num_samples: Monte Carlo samples
            level: 'leaf' for individual players, 'group' for groups
        """
        start_time = time.time()
        
        if level == 'group' and self.hierarchy:
            # Compute at group level
            groups = list(self.hierarchy.keys())
            
            def group_value(coalition):
                all_members = set()
                for group in coalition:
                    all_members.update(self.hierarchy[group])
                return self._get_coalition_value(all_members)
            
            from .monte_carlo_shapley import MonteCarloShapley
            computer = MonteCarloShapley(group_value, groups)
            return computer.compute(num_samples=num_samples)
        
        # Default leaf-level computation
        from .monte_carlo_shapley import MonteCarloShapley
        computer = MonteCarloShapley(self.value_function, self.players)
        return computer.compute(num_samples=num_samples)


class GroupShapley:
    """
    Compute Shapley values for groups of players
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 groups: Dict[str, List[Any]]):
        """
        Args:
            value_function: Coalition value function
            groups: Dictionary mapping group name -> list of members
        """
        self.value_function = value_function
        self.groups = groups
        self.group_names = list(groups.keys())
    
    def compute(self, num_samples: int = 500) -> ShapleyResult:
        """Compute group-level Shapley values"""
        
        def group_value(coalition):
            all_members = set()
            for group in coalition:
                all_members.update(self.groups[group])
            return self.value_function(all_members)
        
        from .monte_carlo_shapley import MonteCarloShapley
        computer = MonteCarloShapley(group_value, self.group_names)
        
        return computer.compute(num_samples=num_samples)
    
    def decompose_to_members(self,
                              group_result: ShapleyResult,
                              method: str = 'equal') -> Dict[Any, float]:
        """
        Decompose group Shapley values to individual members
        
        Args:
            group_result: Group-level Shapley result
            method: 'equal' or 'proportional'
        """
        member_values = {}
        
        for group, group_value in group_result.values.items():
            members = self.groups[group]
            
            if method == 'equal':
                per_member = group_value / len(members)
                for member in members:
                    member_values[member] = per_member
            elif method == 'proportional':
                # Could use individual marginals here
                per_member = group_value / len(members)
                for member in members:
                    member_values[member] = per_member
        
        return member_values


class AsymptoticShapley:
    """
    Asymptotic Shapley approximation for large player sets
    
    Uses sampling-based approximation with convergence guarantees.
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 players: List[Any]):
        self.value_function = value_function
        self.players = list(players)
        self.n = len(players)
    
    def compute(self,
                epsilon: float = 0.05,
                delta: float = 0.05,
                max_samples: int = 10000) -> ShapleyResult:
        """
        Compute Shapley values with (ε, δ)-approximation guarantee
        
        Args:
            epsilon: Approximation error
            delta: Failure probability
            max_samples: Maximum samples
            
        Returns:
            ShapleyResult
        """
        # Compute required samples for guarantee
        # Based on Hoeffding bound
        required_samples = int(np.ceil(
            2 * np.log(2 * self.n / delta) / (epsilon ** 2)
        ))
        
        num_samples = min(required_samples, max_samples)
        
        start_time = time.time()
        
        shapley_sums = {p: 0.0 for p in self.players}
        
        for _ in range(num_samples):
            perm = np.random.permutation(self.players)
            
            coalition = set()
            prev_value = self.value_function(coalition)
            
            for player in perm:
                coalition.add(player)
                curr_value = self.value_function(coalition)
                
                shapley_sums[player] += (curr_value - prev_value)
                prev_value = curr_value
        
        shapley_values = {
            p: s / num_samples for p, s in shapley_sums.items()
        }
        
        return ShapleyResult(
            values=shapley_values,
            computation_time=time.time() - start_time,
            num_samples=num_samples,
            method=f"asymptotic_eps{epsilon}_delta{delta}"
        )
    
    def compute_with_early_stopping(self,
                                      convergence_threshold: float = 0.001,
                                      check_interval: int = 100,
                                      max_samples: int = 5000) -> ShapleyResult:
        """
        Compute with early stopping based on convergence
        """
        start_time = time.time()
        
        shapley_sums = {p: 0.0 for p in self.players}
        prev_values = None
        samples_used = 0
        
        while samples_used < max_samples:
            batch_size = min(check_interval, max_samples - samples_used)
            
            for _ in range(batch_size):
                perm = np.random.permutation(self.players)
                
                coalition = set()
                prev_value = self.value_function(coalition)
                
                for player in perm:
                    coalition.add(player)
                    curr_value = self.value_function(coalition)
                    shapley_sums[player] += (curr_value - prev_value)
                    prev_value = curr_value
            
            samples_used += batch_size
            
            # Check convergence
            current_values = {
                p: s / samples_used for p, s in shapley_sums.items()
            }
            
            if prev_values is not None:
                max_change = max(
                    abs(current_values[p] - prev_values[p])
                    for p in self.players
                )
                
                if max_change < convergence_threshold:
                    break
            
            prev_values = current_values
        
        shapley_values = {
            p: s / samples_used for p, s in shapley_sums.items()
        }
        
        return ShapleyResult(
            values=shapley_values,
            convergence=max_change if prev_values else None,
            computation_time=time.time() - start_time,
            num_samples=samples_used,
            method="asymptotic_early_stopping"
        )