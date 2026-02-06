"""
Fairness module for ShapleyRec
Implements fairness metrics, constraints, and re-ranking algorithms
"""

from .metrics import (
    gini_coefficient,
    exposure_disparity,
    demographic_parity,
    equal_opportunity,
    calibration_error,
    envy_freeness,
    proportional_fairness
)
from .provider_fairness import ProviderFairnessManager, compute_provider_shapley
from .user_fairness import UserFairnessManager, compute_user_group_fairness
from .calibration import CalibrationManager, calibrate_recommendations
from .fair_reranking import (
    FairReranker,
    ShapleyFairReranker,
    MMRReranker,
    GreedyFairReranker
)

__all__ = [
    # Metrics
    'gini_coefficient',
    'exposure_disparity',
    'demographic_parity',
    'equal_opportunity',
    'calibration_error',
    'envy_freeness',
    'proportional_fairness',
    
    # Provider fairness
    'ProviderFairnessManager',
    'compute_provider_shapley',
    
    # User fairness
    'UserFairnessManager',
    'compute_user_group_fairness',
    
    # Calibration
    'CalibrationManager',
    'calibrate_recommendations',
    
    # Re-ranking
    'FairReranker',
    'ShapleyFairReranker',
    'MMRReranker',
    'GreedyFairReranker',
]