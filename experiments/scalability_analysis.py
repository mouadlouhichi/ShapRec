"""
Scalability Analysis Experiment
Evaluates computational efficiency across different scales
"""

import numpy as np
import json
import time
import gc
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import tracemalloc

import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from utils import set_seed, get_logger


logger = get_logger(__name__)


class ScalabilityAnalyzer:
    """
    Scalability analysis for recommendation models
    
    Measures:
    1. Training time complexity
    2. Inference time complexity
    3. Memory consumption
    4. Scaling with users/items/interactions
    """
    
    def __init__(self,
                 models: List[str],
                 scale_factors: List[float] = [0.1, 0.25, 0.5, 0.75, 1.0],
                 num_runs: int = 3,
                 device: str = 'cuda'):
        self.models = models
        self.scale_factors = scale_factors
        self.num_runs = num_runs
        self.device = device
        
        self.results = {
            'training_time': defaultdict(lambda: defaultdict(list)),
            'inference_time': defaultdict(lambda: defaultdict(list)),
            'memory_usage': defaultdict(lambda: defaultdict(list)),
            'model_size': defaultdict(list)
        }
    
    def run(self, dataset_name: str, output_dir: str = 'results/scalability'):
        """Run scalability analysis"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load full data
        full_data = load_dataset(dataset_name, str(config.DATA_DIR))
        
        logger.info(f"Full dataset: {full_data.num_users} users, {full_data.num_items} items")
        
        for scale in self.scale_factors:
            logger.info(f"\n--- Scale: {scale*100:.0f}% ---")
            
            # Sample data
            scaled_data = self._sample_data(full_data, scale)
            
            logger.info(f"Scaled: {scaled_data.num_users} users, {scaled_data.num_items} items")
            
            for model_name in self.models:
                logger.info(f"  Model: {model_name}")
                
                for run_id in range(self.num_runs):
                    set_seed(config.experiment.seed + run_id)
                    
                    # Clear GPU memory
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    
                    # Measure training
                    train_time, peak_memory = self._measure_training(
                        model_name, scaled_data
                    )
                    
                    # Measure inference
                    infer_time = self._measure_inference(model_name, scaled_data)
                    
                    # Store results
                    scale_key = f"scale_{scale}"
                    self.results['training_time'][model_name][scale_key].append(train_time)
                    self.results['inference_time'][model_name][scale_key].append(infer_time)
                    self.results['memory_usage'][model_name][scale_key].append(peak_memory)
        
        # Model size analysis
        self._analyze_model_size(full_data)
        
        # Save results
        self._save_results(output_path, dataset_name)
        
        # Generate analysis
        self._generate_analysis(output_path, dataset_name)
        
        return self.results
    
    def _sample_data(self, data, scale: float):
        """Sample a subset of the data"""
        from copy import deepcopy
        
        if scale >= 1.0:
            return data
        
        # Sample users
        num_sampled_users = max(100, int(data.num_users * scale))
        sampled_users = set(np.random.choice(
            data.num_users, num_sampled_users, replace=False
        ))
        
        # Filter interactions
        mask = np.array([
            u in sampled_users 
            for u in data.train_data['user_ids']
        ])
        
        # Get items that appear in sampled interactions
        sampled_items = set(data.train_data['item_ids'][mask])
        
        # Create new data
        sampled_data = deepcopy(data)
        
        # Reindex users and items
        user_mapping = {old: new for new, old in enumerate(sorted(sampled_users))}
        item_mapping = {old: new for new, old in enumerate(sorted(sampled_items))}
        
        # Filter and reindex training data
        new_user_ids = []
        new_item_ids = []
        new_ratings = []
        
        for u, i, r in zip(
            data.train_data['user_ids'][mask],
            data.train_data['item_ids'][mask],
            data.train_data['ratings'][mask]
        ):
            if u in user_mapping and i in item_mapping:
                new_user_ids.append(user_mapping[u])
                new_item_ids.append(item_mapping[i])
                new_ratings.append(r)
        
        sampled_data.train_data = {
            'user_ids': np.array(new_user_ids),
            'item_ids': np.array(new_item_ids),
            'ratings': np.array(new_ratings)
        }
        
        sampled_data.num_users = len(user_mapping)
        sampled_data.num_items = len(item_mapping)
        
        # Update test set
        sampled_data.test_set = {}
        for u in sampled_users:
            if u in data.test_set:
                new_u = user_mapping[u]
                sampled_data.test_set[new_u] = [
                    item_mapping[i] for i in data.test_set[u] 
                    if i in item_mapping
                ]
        
        # Update user history
        sampled_data.user_history = {}
        for u in sampled_users:
            if u in data.user_history:
                new_u = user_mapping[u]
                sampled_data.user_history[new_u] = [
                    item_mapping[i] for i in data.user_history[u]
                    if i in item_mapping
                ]
        
        return sampled_data
    
    def _measure_training(self, model_name: str, 
                          data) -> Tuple[float, float]:
        """Measure training time and memory"""
        from config import BASELINE_CONFIGS
        
        model_config = BASELINE_CONFIGS.get(model_name, {})
        
        # Start memory tracking
        tracemalloc.start()
        
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        model = get_model(
            model_name,
            num_users=data.num_users,
            num_items=data.num_items,
            **model_config
        ).to(self.device)
        
        trainer = Trainer(
            model=model,
            data=data,
            device=self.device,
            config=config.training
        )
        
        # Measure training time
        start_time = time.time()
        trainer.train(max_epochs=5)  # Reduced epochs for scalability test
        train_time = time.time() - start_time
        
        # Get peak memory
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB
        else:
            current, peak = tracemalloc.get_traced_memory()
            peak_memory = peak / (1024 ** 3)  # GB
        
        tracemalloc.stop()
        
        return train_time, peak_memory
    
    def _measure_inference(self, model_name: str, data) -> float:
        """Measure inference time"""
        from config import BASELINE_CONFIGS
        
        model_config = BASELINE_CONFIGS.get(model_name, {})
        
        model = get_model(
            model_name,
            num_users=data.num_users,
            num_items=data.num_items,
            **model_config
        ).to(self.device)
        
        # Quick training
        trainer = Trainer(
            model=model,
            data=data,
            device=self.device,
            config=config.training
        )
        trainer.train(max_epochs=3)
        
        model.eval()
        
        # Sample users for inference
        test_users = list(data.test_set.keys())[:100]
        
        # Warm up
        with torch.no_grad():
            for user_id in test_users[:5]:
                model.recommend(user_id, top_k=10)
        
        # Measure inference time
        start_time = time.time()
        
        with torch.no_grad():
            for user_id in test_users:
                model.recommend(user_id, top_k=10)
        
        infer_time = (time.time() - start_time) / len(test_users)  # Per-user time
        
        return infer_time
    
    def _analyze_model_size(self, data):
        """Analyze model size (number of parameters)"""
        from config import BASELINE_CONFIGS
        
        for model_name in self.models:
            model_config = BASELINE_CONFIGS.get(model_name, {})
            
            model = get_model(
                model_name,
                num_users=data.num_users,
                num_items=data.num_items,
                **model_config
            )
            
            num_params = sum(p.numel() for p in model.parameters())
            self.results['model_size'][model_name] = num_params
    
    def _save_results(self, output_path: Path, dataset_name: str):
        """Save results"""
        output = {
            'model_size': dict(self.results['model_size'])
        }
        
        for metric in ['training_time', 'inference_time', 'memory_usage']:
            output[metric] = {}
            for model_name, scales in self.results[metric].items():
                output[metric][model_name] = {
                    scale: {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values))
                    }
                    for scale, values in scales.items()
                }
        
        with open(output_path / f"{dataset_name}_scalability.json", 'w') as f:
            json.dump(output, f, indent=2)
    
    def _generate_analysis(self, output_path: Path, dataset_name: str):
        """Generate analysis and LaTeX table"""
        
        latex = self._generate_scalability_table()
        with open(output_path / f"{dataset_name}_scalability.tex", 'w') as f:
            f.write(latex)
        
        # Compute complexity estimates
        complexity = self._estimate_complexity()
        with open(output_path / f"{dataset_name}_complexity.json", 'w') as f:
            json.dump(complexity, f, indent=2)
        
        logger.info(f"Scalability analysis saved to {output_path}")
    
    def _generate_scalability_table(self) -> str:
        """Generate LaTeX table"""
        
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Computational Efficiency Comparison}\n"
        latex += "\\label{tab:efficiency}\n"
        latex += "\\begin{tabular}{lccc}\n"
        latex += "\\toprule\n"
        latex += "Model & \\#Params & Train Time (s) & Infer Time (ms) \\\\\n"
        latex += "\\midrule\n"
        
        for model_name in self.models:
            num_params = self.results['model_size'].get(model_name, 0)
            
            train_times = self.results['training_time'][model_name].get('scale_1.0', [])
            infer_times = self.results['inference_time'][model_name].get('scale_1.0', [])
            
            train_mean = np.mean(train_times) if train_times else 0
            infer_mean = np.mean(infer_times) * 1000 if infer_times else 0  # Convert to ms
            
            params_str = f"{num_params/1e6:.2f}M" if num_params > 1e6 else f"{num_params/1e3:.1f}K"
            
            latex += f"{model_name} & {params_str} & {train_mean:.1f} & {infer_mean:.2f} \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex
    
    def _estimate_complexity(self) -> Dict[str, Dict[str, str]]:
        """Estimate time complexity from empirical data"""
        
        complexity = {}
        
        for model_name in self.models:
            train_times = []
            scales = []
            
            for scale in self.scale_factors:
                scale_key = f"scale_{scale}"
                times = self.results['training_time'][model_name].get(scale_key, [])
                if times:
                    train_times.append(np.mean(times))
                    scales.append(scale)
            
            if len(scales) >= 3:
                # Fit power law: time = a * scale^b
                log_scales = np.log(scales)
                log_times = np.log(train_times)
                
                # Linear regression in log space
                slope, intercept = np.polyfit(log_scales, log_times, 1)
                
                if slope < 1.2:
                    complexity_class = "O(n)"
                elif slope < 2.2:
                    complexity_class = "O(n^2)"
                else:
                    complexity_class = f"O(n^{slope:.1f})"
                
                complexity[model_name] = {
                    'estimated_exponent': float(slope),
                    'complexity_class': complexity_class
                }
        
        return complexity


def run_scalability_analysis():
    """Run scalability analysis"""
    
    analyzer = ScalabilityAnalyzer(
        models=['ItemKNN', 'BPR-MF', 'NeuMF', 'LightGCN', 'SASRec', 'ShapleyRec'],
        scale_factors=[0.1, 0.25, 0.5, 0.75, 1.0],
        num_runs=3
    )
    
    results = analyzer.run('ml-1m')
    
    return results


if __name__ == "__main__":
    run_scalability_analysis()