"""
Monte Carlo Shapley Value Approximation
"""

import numpy as np
from typing import Set, List, Dict, Any, Optional, Callable
import time
from tqdm import tqdm

from .base_shapley import BaseShapleyComputer, ShapleyResult


class MonteCarloShapley(BaseShapleyComputer):
    """
    Monte Carlo approximation for Shapley values
    
    Uses random permutation sampling to estimate Shapley values.
    """
    
    def __init__(self,
                 value_function: Callable[[Set], float],
                 players: List[Any],
                 cache_enabled: bool = True):
        super().__init__(value_function, players, cache_enabled)
    
    def compute(self,
                num_samples: int = 1000,
                convergence_threshold: float = 0.01,
                max_samples: int = 10000,
                early_stopping: bool = True,
                show_progress: bool = True,
                seed: Optional[int] = None) -> ShapleyResult:
        """
        Compute Shapley values using Monte Carlo sampling
        
        Args:
            num_samples: Number of permutation samples
            convergence_threshold: Stop if values converge within this threshold
            max_samples: Maximum number of samples
            early_stopping: Whether to stop early on convergence
            show_progress: Show progress bar
            seed: Random seed
            
        Returns:
            ShapleyResult with computed values
        """
        if seed is not None:
            np.random.seed(seed)
        
        start_time = time.time()
        
        # Running sums for each player
        shapley_sums = {p: 0.0 for p in self.players}
        shapley_sq_sums = {p: 0.0 for p in self.players}  # For variance
        
        samples_used = 0
        prev_values = None
        
        iterator = range(num_samples)
        if show_progress:
            iterator = tqdm(iterator, desc="Monte Carlo Shapley")
        
        for sample_idx in iterator:
            # Random permutation
            perm = np.random.permutation(self.players)
            
            coalition = set()
            prev_value = self._get_coalition_value(coalition)
            
            for player in perm:
                coalition.add(player)
                curr_value = self._get_coalition_value(coalition)
                
                # Marginal contribution
                marginal = curr_value - prev_value
                shapley_sums[player] += marginal
                shapley_sq_sums[player] += marginal ** 2
                
                prev_value = curr_value
            
            samples_used += 1
            
            # Check convergence
            if early_stopping and sample_idx > 0 and (sample_idx + 1) % 100 == 0:
                current_values = {
                    p: shapley_sums[p] / samples_used 
                    for p in self.players
                }
                
                if prev_values is not None:
                    max_change = max(
                        abs(current_values[p] - prev_values[p])
                        for p in self.players
                    )
                    
                    if max_change < convergence_threshold:
                        if show_progress:
                            print(f"\nConverged at sample {sample_idx + 1}")
                        break
                
                prev_values = current_values
            
            if samples_used >= max_samples:
                break
        
        # Compute final values
        shapley_values = {
            p: shapley_sums[p] / samples_used 
            for p in self.players
        }
        
        # Compute standard deviation
        shapley_std = {}
        for p in self.players:
            mean = shapley_values[p]
            variance = (shapley_sq_sums[p] / samples_used) - (mean ** 2)
            shapley_std[p] = np.sqrt(max(0, variance) / samples_used)
        
        # Compute convergence metric
        if prev_values is not None:
            convergence = max(
                abs(shapley_values[p] - prev_values[p])
                for p in self.players
            )
        else:
            convergence = None
        
        return ShapleyResult(
            values=shapley_values,
            std=shapley_std,
            convergence=convergence,
            computation_time=time.time() - start_time,
            num_samples=samples_used,
            method="monte_carlo"
        )
    
    def compute_parallel(self,
                         num_samples: int = 1000,
                         num_workers: int = 4,
                         seed: Optional[int] = None) -> ShapleyResult:
        """
        Parallel Monte Carlo computation
        
        Args:
            num_samples: Total number of samples
            num_workers: Number of parallel workers
            seed: Random seed
            
        Returns:
            ShapleyResult
        """
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        
        samples_per_worker = num_samples // num_workers
        
        # Create seeds for each worker
        if seed is not None:
            np.random.seed(seed)
        worker_seeds = np.random.randint(0, 2**31, size=num_workers)
        
        start_time = time.time()
        
        def worker_compute(args):
            n_samples, worker_seed = args
            worker = MonteCarloShapley(
                self.value_function, 
                self.players,
                cache_enabled=False
            )
            return worker.compute(
                num_samples=n_samples,
                early_stopping=False,
                show_progress=False,
                seed=worker_seed
            )
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(
                worker_compute,
                [(samples_per_worker, s) for s in worker_seeds]
            ))
        
        # Aggregate results
        aggregated = {p: 0.0 for p in self.players}
        total_samples = 0
        
        for result in results:
            for player, value in result.values.items():
                aggregated[player] += value * result.num_samples
            total_samples += result.num_samples
        
        shapley_values = {
            p: v / total_samples for p, v in aggregated.items()
        }
        
        return ShapleyResult(
            values=shapley_values,
            computation_time=time.time() - start_time,
            num_samples=total_samples,
            method="monte_carlo_parallel"
        )