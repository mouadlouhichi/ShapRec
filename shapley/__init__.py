"""
Shapley Value Computation Module for ShapleyRec
"""

from .base_shapley import BaseShapleyComputer, ShapleyResult
from .monte_carlo_shapley import MonteCarloShapley
from .kernel_shap import KernelSHAP
from .permutation_shapley import PermutationShapley
from .gradient_shapley import GradientShapley
from .feature_shapley import FeatureShapleyExplainer
from .user_shapley import UserShapleyComputer
from .item_shapley import ItemShapleyComputer
from .data_shapley import DataShapley
from .approximations import (
    StructuredShapley,
    GroupShapley,
    AsymptoticShapley
)

__all__ = [
    # Base
    'BaseShapleyComputer',
    'ShapleyResult',
    
    # Methods
    'MonteCarloShapley',
    'KernelSHAP',
    'PermutationShapley',
    'GradientShapley',
    
    # Application-specific
    'FeatureShapleyExplainer',
    'UserShapleyComputer',
    'ItemShapleyComputer',
    'DataShapley',
    
    # Approximations
    'StructuredShapley',
    'GroupShapley',
    'AsymptoticShapley',
]