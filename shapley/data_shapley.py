"""
Data Shapley: Valuing Training Data Points
Reference: Ghorbani & Zou, "Data Shapley: Equitable Valuation of Data", ICML 2019
"""

import numpy as np
import torch
from typing import Dict, List, Set, Callable, Optional, Any
import time
from tqdm import tqdm

from .base_shapley import ShapleyResult


class DataShapley:
    """
    Compute Shapley values for training data points
    
    Measures the contribution of each training example
    to model performance.
    """
    
    def __init__(self,
                 model_factory: Callable,
                 train_function: Callable,
                 eval_function: Callable,
                 train_data: List[Any]):
        """
        Args:
            model_factory: Function that creates a new model instance
            train_function: Function(model, data_indices) that trains model
            eval_function: Function(model) that returns performance score
            train_data: List of training data points
        """
        self.model_factory = model_factory
        self.train_function = train_function
        self.eval_function = eval_function
        self.train_data = train_data
        self.n_data = len(train_data)
    
    def compute(self,
                num_samples: int = 100,
                truncation: Optional[float] = None,
                show_progress: bool = True) -> ShapleyResult:
        """
        Compute Data Shapley values
        
        Args:
            num_samples: Number of Monte Carlo samples
            truncation: Truncation threshold for efficiency
            show_progress: Show progress bar
            
        Returns:
            ShapleyResult with data point values
        """
        start_time = time.time()
        
        shapley_values = np.zeros(self.n_data)
        
        iterator = range(num_samples)
        if show_progress:
            iterator = tqdm(iterator, desc="Data Shapley")
        
        for _ in iterator:
            # Random permutation of data indices
            perm = np.random.permutation(self.n_data)
            
            prev_score = 0.0
            included_indices = []
            
            for idx in perm:
                included_indices.append(idx)
                
                # Skip if below truncation threshold
                if truncation and len(included_indices) < truncation * self.n_data:
                    continue
                
                # Train model on subset
                model = self.model_factory()
                self.train_function(model, included_indices)
                
                # Evaluate
                score = self.eval_function(model)
                
                # Marginal contribution
                shapley_values[idx] += (score - prev_score)
                prev_score = score
        
        # Average
        shapley_values /= num_samples
        
        result_dict = {i: float(shapley_values[i]) for i in range(self.n_data)}
        
        return ShapleyResult(
            values=result_dict,
            computation_time=time.time() - start_time,
            num_samples=num_samples,
            method="data_shapley"
        )
    
    def compute_truncated(self,
                          num_samples: int = 100,
                          tolerance: float = 0.01) -> ShapleyResult:
        """
        Truncated Monte Carlo Data Shapley for efficiency
        """
        start_time = time.time()
        
        shapley_values = np.zeros(self.n_data)
        counts = np.zeros(self.n_data)
        
        for _ in tqdm(range(num_samples), desc="Truncated Data Shapley"):
            perm = np.random.permutation(self.n_data)
            
            prev_score = 0.0
            included = []
            
            for idx in perm:
                included.append(idx)
                
                # Train on subset
                model = self.model_factory()
                self.train_function(model, included)
                score = self.eval_function(model)
                
                marginal = score - prev_score
                shapley_values[idx] += marginal
                counts[idx] += 1
                
                prev_score = score
                
                # Early stopping if marginals are small
                if abs(marginal) < tolerance:
                    break
        
        # Average
        shapley_values = np.divide(
            shapley_values, counts, 
            out=np.zeros_like(shapley_values),
            where=counts > 0
        )
        
        return ShapleyResult(
            values={i: float(shapley_values[i]) for i in range(self.n_data)},
            computation_time=time.time() - start_time,
            num_samples=num_samples,
            method="truncated_data_shapley"
        )
    
    def identify_valuable_data(self,
                                result: ShapleyResult,
                                top_k: int = 100) -> List[int]:
        """Identify most valuable training points"""
        sorted_indices = sorted(
            result.values.keys(),
            key=lambda x: result.values[x],
            reverse=True
        )
        return sorted_indices[:top_k]
    
    def identify_harmful_data(self,
                               result: ShapleyResult,
                               bottom_k: int = 100) -> List[int]:
        """Identify potentially harmful training points"""
        sorted_indices = sorted(
            result.values.keys(),
            key=lambda x: result.values[x]
        )
        return sorted_indices[:bottom_k]