"""
Kernel SHAP Implementation
Based on: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017
"""

import numpy as np
from typing import List, Dict, Any, Optional, Callable
from scipy.special import comb
import time

from .base_shapley import BaseShapleyComputer, ShapleyResult


class KernelSHAP(BaseShapleyComputer):
    """
    Kernel SHAP for Shapley value approximation
    
    Uses weighted linear regression to approximate Shapley values.
    """
    
    def __init__(self,
                 value_function: Callable,
                 players: List[Any],
                 cache_enabled: bool = True):
        super().__init__(value_function, players, cache_enabled)
    
    def _shapley_kernel(self, M: int, s: int) -> float:
        """
        Compute Shapley kernel weight
        
        w(z) = (M-1) / (C(M, |z|) * |z| * (M - |z|))
        """
        if s == 0 or s == M:
            return 10000  # Large weight for empty/full coalition
        
        return (M - 1) / (comb(M, s) * s * (M - s))
    
    def compute(self,
                num_samples: int = 2048,
                l1_reg: float = 0.0,
                show_progress: bool = True) -> ShapleyResult:
        """
        Compute Shapley values using Kernel SHAP
        
        Args:
            num_samples: Number of coalition samples
            l1_reg: L1 regularization parameter
            show_progress: Show progress bar
            
        Returns:
            ShapleyResult
        """
        start_time = time.time()
        
        M = self.n_players
        
        # Empty and full coalition values
        null_value = self._get_coalition_value(set())
        full_value = self._get_coalition_value(set(self.players))
        
        # Sample coalitions
        Z = []  # Binary masks
        W = []  # Weights
        Y = []  # Values
        
        for _ in range(num_samples):
            # Sample coalition size
            s = np.random.randint(1, M)
            
            # Sample s players
            mask = np.zeros(M)
            selected = np.random.choice(M, s, replace=False)
            mask[selected] = 1
            
            # Create coalition
            coalition = {self.players[i] for i in range(M) if mask[i] == 1}
            
            # Get value
            value = self._get_coalition_value(coalition)
            
            # Shapley kernel weight
            weight = self._shapley_kernel(M, s)
            
            Z.append(mask)
            W.append(weight)
            Y.append(value - null_value)
        
        Z = np.array(Z)
        W = np.diag(W)
        Y = np.array(Y)
        
        # Solve weighted linear regression
        # min ||W^0.5 (Zφ - Y)||^2 + λ||φ||_1
        
        try:
            if l1_reg > 0:
                # Use LASSO
                from sklearn.linear_model import Lasso
                model = Lasso(alpha=l1_reg, fit_intercept=False)
                model.fit(Z * np.sqrt(np.diag(W)).reshape(-1, 1), 
                         Y * np.sqrt(np.diag(W)))
                shapley_array = model.coef_
            else:
                # Weighted least squares
                ZtWZ = Z.T @ W @ Z
                ZtWY = Z.T @ W @ Y
                
                # Add small regularization for stability
                ZtWZ += 1e-8 * np.eye(M)
                
                shapley_array = np.linalg.solve(ZtWZ, ZtWY)
        except:
            # Fallback to simple average
            shapley_array = np.zeros(M)
            for i in range(M):
                mask = Z[:, i] == 1
                if mask.sum() > 0:
                    shapley_array[i] = Y[mask].mean()
        
        # Adjust to satisfy efficiency
        shapley_sum = shapley_array.sum()
        target_sum = full_value - null_value
        
        if abs(shapley_sum) > 1e-8:
            shapley_array = shapley_array * (target_sum / shapley_sum)
        
        shapley_values = {
            self.players[i]: float(shapley_array[i]) 
            for i in range(M)
        }
        
        return ShapleyResult(
            values=shapley_values,
            computation_time=time.time() - start_time,
            num_samples=num_samples,
            method="kernel_shap"
        )