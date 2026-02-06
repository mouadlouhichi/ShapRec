"""
Configuration module for ShapleyRec
"""

from .config import Config, config, ModelConfig, TrainingConfig, ShapleyConfig
from .config import FairnessConfig, EvaluationConfig, ExperimentConfig
from .config import BASELINE_CONFIGS

__all__ = [
    'Config', 'config',
    'ModelConfig', 'TrainingConfig', 'ShapleyConfig',
    'FairnessConfig', 'EvaluationConfig', 'ExperimentConfig',
    'BASELINE_CONFIGS'
]