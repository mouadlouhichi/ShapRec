"""
Comprehensive configuration for Q1 paper experiments
"""

import os
import torch
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime


@dataclass
class DataConfig:
    """Dataset configuration"""
    name: str = "ml-1m"
    path: str = "datasets"
    test_ratio: float = 0.2
    val_ratio: float = 0.1
    min_user_interactions: int = 10
    min_item_interactions: int = 10
    max_seq_length: int = 50
    negative_sampling_ratio: int = 4
    

@dataclass
class ModelConfig:
    """Model hyperparameters"""
    embedding_dim: int = 64
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = 0.1
    l2_reg: float = 1e-5
    

@dataclass 
class TrainingConfig:
    """Training configuration"""
    batch_size: int = 1024
    learning_rate: float = 0.001
    epochs: int = 100
    patience: int = 10
    optimizer: str = "adam"
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    gradient_clip: float = 1.0
    

@dataclass
class ShapleyConfig:
    """Shapley computation configuration"""
    method: str = "monte_carlo"  # monte_carlo, kernel, permutation, gradient
    num_samples: int = 500
    convergence_threshold: float = 0.01
    batch_size: int = 64
    cache_enabled: bool = True
    

@dataclass
class FairnessConfig:
    """Fairness configuration"""
    enabled: bool = True
    lambda_fairness: float = 0.3
    fairness_type: str = "provider"  # provider, user, group
    min_exposure: float = 0.05
    

@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    metrics: List[str] = field(default_factory=lambda: [
        "ndcg", "recall", "hit_rate", "mrr", "precision", "map", "auc"
    ])
    top_k_list: List[int] = field(default_factory=lambda: [5, 10, 20, 50])
    num_neg_samples: int = 99
    

@dataclass
class ExperimentConfig:
    """Experiment configuration"""
    seed: int = 42
    num_runs: int = 5  # Multiple runs for statistical significance
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    save_model: bool = True
    log_wandb: bool = False
    experiment_name: str = "shapleyrec"
    

class Config:
    """Main configuration class"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.ROOT_DIR = Path(__file__).parent.parent
        self.DATA_DIR = self.ROOT_DIR / "datasets"
        self.MODEL_DIR = self.ROOT_DIR / "saved_models"
        self.RESULTS_DIR = self.ROOT_DIR / "results"
        self.LOG_DIR = self.ROOT_DIR / "logs"
        self.PAPER_DIR = self.ROOT_DIR / "paper"
        
        # Create directories
        for d in [self.DATA_DIR, self.MODEL_DIR, self.RESULTS_DIR, 
                  self.LOG_DIR, self.PAPER_DIR]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Sub-configs
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.shapley = ShapleyConfig()
        self.fairness = FairnessConfig()
        self.evaluation = EvaluationConfig()
        self.experiment = ExperimentConfig()
        
        if config_path:
            self.load_yaml(config_path)
    
    def load_yaml(self, path: str):
        """Load config from YAML"""
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
        
        for section, values in cfg.items():
            if hasattr(self, section):
                section_obj = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
    
    def save_yaml(self, path: str):
        """Save config to YAML"""
        cfg = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'shapley': self.shapley.__dict__,
            'fairness': self.fairness.__dict__,
            'evaluation': self.evaluation.__dict__,
            'experiment': self.experiment.__dict__
        }
        
        with open(path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)
    
    def get_experiment_id(self) -> str:
        """Generate unique experiment ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.experiment.experiment_name}_{self.data.name}_{timestamp}"


# Baseline configurations for fair comparison
BASELINE_CONFIGS = {
    "Pop": {"type": "traditional"},
    "ItemKNN": {"type": "traditional", "k": 50, "similarity": "cosine"},
    "UserKNN": {"type": "traditional", "k": 50, "similarity": "cosine"},
    "BPR-MF": {"type": "traditional", "embedding_dim": 64, "l2_reg": 1e-4},
    "SVD++": {"type": "traditional", "embedding_dim": 64},
    "GMF": {"type": "neural", "embedding_dim": 64},
    "MLP": {"type": "neural", "embedding_dim": 64, "hidden_dims": [256, 128, 64]},
    "NeuMF": {"type": "neural", "embedding_dim": 64, "hidden_dims": [256, 128, 64]},
    "VAE-CF": {"type": "neural", "embedding_dim": 64, "hidden_dims": [256, 128]},
    "AutoRec": {"type": "neural", "hidden_dim": 256},
    "NGCF": {"type": "graph", "embedding_dim": 64, "num_layers": 3},
    "LightGCN": {"type": "graph", "embedding_dim": 64, "num_layers": 3},
    "GCCF": {"type": "graph", "embedding_dim": 64, "num_layers": 2},
    "GRU4Rec": {"type": "sequential", "embedding_dim": 64, "hidden_dim": 128},
    "Caser": {"type": "sequential", "embedding_dim": 64, "num_filters": 16},
    "SASRec": {"type": "sequential", "embedding_dim": 64, "num_heads": 2},
    "BERT4Rec": {"type": "sequential", "embedding_dim": 64, "num_heads": 2},
    "ShapleyRec": {"type": "explainable", "embedding_dim": 64, "shapley_samples": 500}
}

config = Config()