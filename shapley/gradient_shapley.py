"""
Gradient-based Shapley Value Computation
For neural network models with differentiable operations
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional, Callable
import time

from .base_shapley import ShapleyResult


class GradientShapley:
    """
    Gradient-based Shapley approximation for neural networks
    
    Uses integrated gradients as basis for Shapley attribution.
    """
    
    def __init__(self,
                 model: nn.Module,
                 baseline: Optional[torch.Tensor] = None):
        """
        Args:
            model: PyTorch model
            baseline: Baseline input (defaults to zeros)
        """
        self.model = model
        self.baseline = baseline
        self.model.eval()
    
    def compute(self,
                inputs: torch.Tensor,
                target_idx: Optional[int] = None,
                num_steps: int = 50,
                method: str = 'integrated_gradients') -> ShapleyResult:
        """
        Compute gradient-based Shapley values
        
        Args:
            inputs: Input tensor [batch, features] or [features]
            target_idx: Index of output to explain
            num_steps: Number of interpolation steps
            method: 'integrated_gradients' or 'expected_gradients'
            
        Returns:
            ShapleyResult
        """
        start_time = time.time()
        
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(0)
        
        if self.baseline is None:
            baseline = torch.zeros_like(inputs)
        else:
            baseline = self.baseline
        
        if method == 'integrated_gradients':
            attributions = self._integrated_gradients(
                inputs, baseline, target_idx, num_steps
            )
        elif method == 'expected_gradients':
            attributions = self._expected_gradients(
                inputs, baseline, target_idx, num_steps
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Convert to dictionary
        shapley_values = {
            i: float(attributions[0, i].item())
            for i in range(attributions.shape[1])
        }
        
        return ShapleyResult(
            values=shapley_values,
            computation_time=time.time() - start_time,
            num_samples=num_steps,
            method=f"gradient_{method}"
        )
    
    def _integrated_gradients(self,
                               inputs: torch.Tensor,
                               baseline: torch.Tensor,
                               target_idx: Optional[int],
                               num_steps: int) -> torch.Tensor:
        """
        Integrated Gradients attribution
        
        IG(x)_i = (x_i - x'_i) * ∫_{α=0}^{1} ∂F(x' + α(x - x'))/∂x_i dα
        """
        inputs = inputs.clone().requires_grad_(True)
        
        # Interpolation
        scaled_inputs = []
        for step in range(num_steps + 1):
            alpha = step / num_steps
            scaled = baseline + alpha * (inputs - baseline)
            scaled_inputs.append(scaled)
        
        scaled_inputs = torch.cat(scaled_inputs, dim=0)
        scaled_inputs.requires_grad_(True)
        
        # Forward pass
        outputs = self.model(scaled_inputs)
        
        if target_idx is not None:
            outputs = outputs[:, target_idx]
        elif outputs.dim() > 1:
            outputs = outputs.sum(dim=1)
        
        # Backward pass
        gradients = torch.autograd.grad(
            outputs=outputs.sum(),
            inputs=scaled_inputs,
            create_graph=False
        )[0]
        
        # Average gradients
        avg_gradients = gradients.mean(dim=0, keepdim=True)
        
        # Integrated gradients
        integrated_grads = (inputs - baseline) * avg_gradients
        
        return integrated_grads.detach()
    
    def _expected_gradients(self,
                            inputs: torch.Tensor,
                            baseline: torch.Tensor,
                            target_idx: Optional[int],
                            num_samples: int) -> torch.Tensor:
        """
        Expected Gradients (sampling-based approximation)
        """
        all_grads = []
        
        for _ in range(num_samples):
            # Random interpolation point
            alpha = torch.rand(1).item()
            scaled = baseline + alpha * (inputs - baseline)
            scaled.requires_grad_(True)
            
            # Forward
            output = self.model(scaled)
            
            if target_idx is not None:
                output = output[:, target_idx]
            
            # Backward
            grad = torch.autograd.grad(
                outputs=output.sum(),
                inputs=scaled,
                create_graph=False
            )[0]
            
            all_grads.append(grad)
        
        avg_grad = torch.stack(all_grads).mean(dim=0)
        
        return (inputs - baseline) * avg_grad
    
    def compute_for_embedding(self,
                               user_emb: torch.Tensor,
                               item_emb: torch.Tensor,
                               predict_fn: Callable,
                               num_groups: int = 8) -> ShapleyResult:
        """
        Compute Shapley values for embedding dimensions
        grouped for efficiency
        
        Args:
            user_emb: User embedding
            item_emb: Item embedding
            predict_fn: Function that takes embeddings and returns score
            num_groups: Number of feature groups
            
        Returns:
            ShapleyResult with group attributions
        """
        start_time = time.time()
        
        dim = user_emb.shape[-1]
        group_size = dim // num_groups
        
        user_emb = user_emb.clone().requires_grad_(True)
        item_emb = item_emb.clone().requires_grad_(True)
        
        # Get prediction and gradients
        score = predict_fn(user_emb, item_emb)
        
        grads = torch.autograd.grad(
            outputs=score.sum(),
            inputs=[user_emb, item_emb],
            create_graph=False
        )
        
        user_grad = grads[0]
        item_grad = grads[1]
        
        # Group attributions
        group_values = {}
        
        for g in range(num_groups):
            start = g * group_size
            end = (g + 1) * group_size if g < num_groups - 1 else dim
            
            user_attr = (user_emb[..., start:end] * user_grad[..., start:end]).sum()
            item_attr = (item_emb[..., start:end] * item_grad[..., start:end]).sum()
            
            group_values[f'group_{g}'] = float((user_attr + item_attr).item())
        
        return ShapleyResult(
            values=group_values,
            computation_time=time.time() - start_time,
            num_samples=1,
            method="gradient_embedding"
        )