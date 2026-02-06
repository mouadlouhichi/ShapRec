"""
Convenience imports for running experiments programmatically.
"""

from .baseline_comparison import run_baseline_comparison
from .ablation_study import run_ablation_study
from .cold_start_analysis import run_cold_start_analysis
from .temporal_analysis import run_temporal_analysis
from .long_tail_analysis import run_long_tail_analysis
from .scalability_analysis import run_scalability_analysis

# Newly completed experiments
from .case_study import run_case_study
from .cross_domain_analysis import run_cross_domain_analysis
from .efficiency_analysis import run_efficiency_analysis
from .fairness_evaluation import run_fairness_evaluation
from .hyperparameter_sensitivity import run_hyperparameter_sensitivity
from .robustness_analysis import run_robustness_analysis
from .sparsity_analysis import run_sparsity_analysis

__all__ = [
    "run_baseline_comparison",
    "run_ablation_study",
    "run_cold_start_analysis",
    "run_temporal_analysis",
    "run_long_tail_analysis",
    "run_scalability_analysis",
    "run_case_study",
    "run_cross_domain_analysis",
    "run_efficiency_analysis",
    "run_fairness_evaluation",
    "run_hyperparameter_sensitivity",
    "run_robustness_analysis",
    "run_sparsity_analysis",
]
