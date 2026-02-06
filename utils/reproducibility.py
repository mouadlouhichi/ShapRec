"""
Reproducibility utilities for consistent experiments
"""

import os
import random
import numpy as np
import torch
from typing import Optional, Dict, Any
import hashlib
import json


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # For hash-based operations
    os.environ['PYTHONHASHSEED'] = str(seed)


def ensure_reproducibility(seed: int = 42, 
                          deterministic: bool = True,
                          benchmark: bool = False):
    """
    Ensure full reproducibility of experiments
    
    Args:
        seed: Random seed
        deterministic: Use deterministic algorithms
        benchmark: Enable cuDNN benchmark (faster but less reproducible)
    """
    set_seed(seed)
    
    if torch.cuda.is_available():
        # Deterministic behavior
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark
        
        # For newer PyTorch versions
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(deterministic)
            except:
                pass
    
    # Set environment variables
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_random_state() -> Dict[str, Any]:
    """
    Get current random state for all random generators
    
    Returns:
        Dictionary containing random states
    """
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    
    return state


def set_random_state(state: Dict[str, Any]):
    """
    Restore random state from a saved state
    
    Args:
        state: State dictionary from get_random_state()
    """
    if 'python' in state:
        random.setstate(state['python'])
    
    if 'numpy' in state:
        np.random.set_state(state['numpy'])
    
    if 'torch' in state:
        torch.set_rng_state(state['torch'])
    
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def save_random_state(path: str):
    """Save random state to file"""
    state = get_random_state()
    
    # Convert to serializable format
    serializable_state = {
        'python': state['python'],
        'numpy': {
            'keys': state['numpy'][0],
            'values': state['numpy'][1].tolist(),
            'pos': state['numpy'][2],
            'has_gauss': state['numpy'][3],
            'cached_gaussian': state['numpy'][4]
        },
        'torch': state['torch'].numpy().tolist()
    }
    
    with open(path, 'w') as f:
        json.dump(serializable_state, f)


def get_experiment_hash(config: Dict[str, Any]) -> str:
    """
    Generate a unique hash for an experiment configuration
    
    Args:
        config: Experiment configuration
        
    Returns:
        Hash string
    """
    config_str = json.dumps(config, sort_keys=True, default=str)
    return hashlib.md5(config_str.encode()).hexdigest()[:12]


class ExperimentTracker:
    """Track experiment configuration and results for reproducibility"""
    
    def __init__(self, experiment_name: str, 
                 base_dir: str = 'experiments'):
        self.experiment_name = experiment_name
        self.base_dir = base_dir
        self.experiment_dir = None
        self.config = {}
        self.results = {}
    
    def setup(self, config: Dict[str, Any], seed: int = 42):
        """Setup experiment with configuration"""
        self.config = config
        self.config['seed'] = seed
        
        # Generate experiment ID
        exp_hash = get_experiment_hash(config)
        exp_id = f"{self.experiment_name}_{exp_hash}"
        
        # Create experiment directory
        self.experiment_dir = os.path.join(self.base_dir, exp_id)
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # Save configuration
        config_path = os.path.join(self.experiment_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        # Set seed
        ensure_reproducibility(seed)
        
        return exp_id
    
    def log_result(self, name: str, value: Any):
        """Log a result"""
        self.results[name] = value
    
    def save_results(self):
        """Save all results"""
        if self.experiment_dir:
            results_path = os.path.join(self.experiment_dir, 'results.json')
            with open(results_path, 'w') as f:
                json.dump(self.results, f, indent=2, default=str)
    
    def save_model(self, model, filename: str = 'model.pt'):
        """Save model checkpoint"""
        if self.experiment_dir:
            model_path = os.path.join(self.experiment_dir, filename)
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': self.config,
                'results': self.results
            }, model_path)


def worker_init_fn(worker_id: int):
    """
    Initialize worker with unique seed for DataLoader
    
    Usage:
        DataLoader(..., worker_init_fn=worker_init_fn)
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)