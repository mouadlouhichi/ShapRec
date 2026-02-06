"""
Cold-Start Analysis Experiment
Evaluates model performance on new users and new items
Critical for Q1 paper to demonstrate practical applicability
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm

import torch

from config import config
from data import load_dataset, RecommendationData
from models import get_model
from training import Trainer
from evaluation import MetricsCalculator
from utils import set_seed, get_logger, Timer


logger = get_logger(__name__)


class ColdStartAnalyzer:
    """
    Comprehensive cold-start analysis for recommendation models
    
    Analyzes performance across:
    1. User cold-start (new users with few interactions)
    2. Item cold-start (new items with few interactions)
    3. System cold-start (both new users and items)
    """
    
    def __init__(self, 
                 models: List[str],
                 interaction_thresholds: List[int] = [1, 3, 5, 10, 20],
                 num_runs: int = 5,
                 device: str = 'cuda'):
        self.models = models
        self.interaction_thresholds = interaction_thresholds
        self.num_runs = num_runs
        self.device = device
        
        self.metrics_calculator = MetricsCalculator(
            metrics=['ndcg', 'recall', 'hit_rate'],
            top_k_list=[10, 20]
        )
        
        self.results = {
            'user_cold_start': defaultdict(lambda: defaultdict(list)),
            'item_cold_start': defaultdict(lambda: defaultdict(list)),
            'combined_cold_start': defaultdict(lambda: defaultdict(list))
        }
    
    def run(self, dataset_name: str, output_dir: str = 'results/cold_start'):
        """Run comprehensive cold-start analysis"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load data
        data = load_dataset(dataset_name, str(config.DATA_DIR))
        
        # Compute user and item interaction counts
        user_counts = self._compute_interaction_counts(data, 'user')
        item_counts = self._compute_interaction_counts(data, 'item')
        
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"User interaction distribution: min={min(user_counts.values())}, "
                   f"max={max(user_counts.values())}, mean={np.mean(list(user_counts.values())):.2f}")
        logger.info(f"Item interaction distribution: min={min(item_counts.values())}, "
                   f"max={max(item_counts.values())}, mean={np.mean(list(item_counts.values())):.2f}")
        
        for model_name in self.models:
            logger.info(f"\n--- Model: {model_name} ---")
            
            for run_id in range(self.num_runs):
                seed = config.experiment.seed + run_id
                set_seed(seed)
                
                logger.info(f"Run {run_id + 1}/{self.num_runs}")
                
                # Train model
                model = self._train_model(model_name, data)
                
                # Evaluate cold-start scenarios
                self._evaluate_user_cold_start(
                    model, model_name, data, user_counts
                )
                self._evaluate_item_cold_start(
                    model, model_name, data, item_counts
                )
                self._evaluate_combined_cold_start(
                    model, model_name, data, user_counts, item_counts
                )
        
        # Save results
        self._save_results(output_path, dataset_name)
        
        # Generate analysis
        self._generate_analysis(output_path, dataset_name)
        
        return self.results
    
    def _compute_interaction_counts(self, data: RecommendationData, 
                                     entity: str) -> Dict[int, int]:
        """Compute number of interactions per user/item"""
        counts = defaultdict(int)
        
        if entity == 'user':
            for user_id in data.train_data['user_ids']:
                counts[user_id] += 1
        else:  # item
            for item_id in data.train_data['item_ids']:
                counts[item_id] += 1
        
        return counts
    
    def _train_model(self, model_name: str, data: RecommendationData):
        """Train a model"""
        from models import get_model
        from config import BASELINE_CONFIGS
        
        model_config = BASELINE_CONFIGS.get(model_name, {})
        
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
        trainer.train()
        
        return model
    
    def _evaluate_user_cold_start(self, model, model_name: str,
                                   data: RecommendationData,
                                   user_counts: Dict[int, int]):
        """Evaluate on users with different numbers of interactions"""
        
        model.eval()
        
        for threshold in self.interaction_thresholds:
            # Get users with <= threshold interactions
            cold_users = [u for u, count in user_counts.items() 
                         if count <= threshold and u in data.test_set]
            
            if len(cold_users) == 0:
                continue
            
            metrics_list = []
            
            with torch.no_grad():
                for user_id in cold_users:
                    ground_truth = set(data.test_set[user_id])
                    exclude = list(data.user_history.get(user_id, []))
                    
                    try:
                        recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                        ranked_items = [item for item, _ in recs]
                        
                        user_metrics = self.metrics_calculator.compute_metrics(
                            ranked_items, ground_truth
                        )
                        metrics_list.append(user_metrics)
                    except:
                        continue
            
            if len(metrics_list) > 0:
                aggregated = self.metrics_calculator.aggregate_metrics(metrics_list)
                
                key = f"threshold_{threshold}"
                for metric, value in aggregated.items():
                    self.results['user_cold_start'][model_name][f"{key}_{metric}"].append(value)
                
                # Store count
                self.results['user_cold_start'][model_name][f"{key}_count"].append(len(cold_users))
    
    def _evaluate_item_cold_start(self, model, model_name: str,
                                   data: RecommendationData,
                                   item_counts: Dict[int, int]):
        """Evaluate recommendations containing cold items"""
        
        model.eval()
        
        for threshold in self.interaction_thresholds:
            # Get items with <= threshold interactions
            cold_items = set(i for i, count in item_counts.items() if count <= threshold)
            
            if len(cold_items) == 0:
                continue
            
            # Evaluate: how often do cold items appear in recommendations?
            cold_item_recalls = []
            cold_item_in_recs = []
            
            with torch.no_grad():
                for user_id in list(data.test_set.keys())[:500]:  # Sample users
                    ground_truth = set(data.test_set[user_id])
                    cold_ground_truth = ground_truth & cold_items
                    
                    if len(cold_ground_truth) == 0:
                        continue
                    
                    exclude = list(data.user_history.get(user_id, []))
                    
                    try:
                        recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                        ranked_items = set(item for item, _ in recs)
                        
                        # Recall of cold items
                        hits = len(ranked_items & cold_ground_truth)
                        recall = hits / len(cold_ground_truth)
                        cold_item_recalls.append(recall)
                        
                        # Proportion of cold items in recommendations
                        cold_in_recs = len(ranked_items & cold_items) / len(ranked_items)
                        cold_item_in_recs.append(cold_in_recs)
                    except:
                        continue
            
            if len(cold_item_recalls) > 0:
                key = f"threshold_{threshold}"
                self.results['item_cold_start'][model_name][f"{key}_recall"].append(
                    np.mean(cold_item_recalls)
                )
                self.results['item_cold_start'][model_name][f"{key}_coverage"].append(
                    np.mean(cold_item_in_recs)
                )
                self.results['item_cold_start'][model_name][f"{key}_num_cold_items"].append(
                    len(cold_items)
                )
    
    def _evaluate_combined_cold_start(self, model, model_name: str,
                                       data: RecommendationData,
                                       user_counts: Dict[int, int],
                                       item_counts: Dict[int, int]):
        """Evaluate on cold users with cold items in test set"""
        
        model.eval()
        
        user_threshold = 5
        item_threshold = 5
        
        cold_users = set(u for u, count in user_counts.items() if count <= user_threshold)
        cold_items = set(i for i, count in item_counts.items() if count <= item_threshold)
        
        # Find cold users whose test items are also cold
        target_users = []
        for user_id in cold_users:
            if user_id in data.test_set:
                test_items = set(data.test_set[user_id])
                if len(test_items & cold_items) > 0:
                    target_users.append(user_id)
        
        if len(target_users) == 0:
            return
        
        metrics_list = []
        
        with torch.no_grad():
            for user_id in target_users:
                ground_truth = set(data.test_set[user_id]) & cold_items
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    metrics_list.append(user_metrics)
                except:
                    continue
        
        if len(metrics_list) > 0:
            aggregated = self.metrics_calculator.aggregate_metrics(metrics_list)
            
            for metric, value in aggregated.items():
                self.results['combined_cold_start'][model_name][metric].append(value)
            
            self.results['combined_cold_start'][model_name]['num_pairs'].append(len(target_users))
    
    def _save_results(self, output_path: Path, dataset_name: str):
        """Save results to JSON"""
        
        output = {}
        
        for scenario in ['user_cold_start', 'item_cold_start', 'combined_cold_start']:
            output[scenario] = {}
            for model_name, metrics in self.results[scenario].items():
                output[scenario][model_name] = {
                    key: {
                        'mean': float(np.mean(values)) if len(values) > 0 else 0,
                        'std': float(np.std(values)) if len(values) > 0 else 0
                    }
                    for key, values in metrics.items()
                }
        
        with open(output_path / f"{dataset_name}_cold_start.json", 'w') as f:
            json.dump(output, f, indent=2)
    
    def _generate_analysis(self, output_path: Path, dataset_name: str):
        """Generate LaTeX tables and analysis"""
        
        # User cold-start table
        latex = self._generate_user_cold_start_table()
        with open(output_path / f"{dataset_name}_user_cold_start.tex", 'w') as f:
            f.write(latex)
        
        # Item cold-start table
        latex = self._generate_item_cold_start_table()
        with open(output_path / f"{dataset_name}_item_cold_start.tex", 'w') as f:
            f.write(latex)
        
        logger.info(f"Cold-start analysis saved to {output_path}")
    
    def _generate_user_cold_start_table(self) -> str:
        """Generate LaTeX table for user cold-start"""
        
        latex = "\\begin{table*}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{User Cold-Start Performance (NDCG@10)}\n"
        latex += "\\label{tab:user_cold_start}\n"
        latex += "\\begin{tabular}{l" + "c" * len(self.interaction_thresholds) + "}\n"
        latex += "\\toprule\n"
        
        # Header
        header = "Model"
        for threshold in self.interaction_thresholds:
            header += f" & $\\leq${threshold} interactions"
        latex += header + " \\\\\n"
        latex += "\\midrule\n"
        
        # Model rows
        for model_name in self.models:
            row = model_name
            for threshold in self.interaction_thresholds:
                key = f"threshold_{threshold}_ndcg@10"
                if key in self.results['user_cold_start'][model_name]:
                    values = self.results['user_cold_start'][model_name][key]
                    mean = np.mean(values)
                    std = np.std(values)
                    row += f" & {mean:.4f}$\\pm${std:.4f}"
                else:
                    row += " & -"
            latex += row + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table*}\n"
        
        return latex
    
    def _generate_item_cold_start_table(self) -> str:
        """Generate LaTeX table for item cold-start"""
        
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Item Cold-Start Performance}\n"
        latex += "\\label{tab:item_cold_start}\n"
        latex += "\\begin{tabular}{lcc}\n"
        latex += "\\toprule\n"
        latex += "Model & Cold Item Recall & Cold Item Coverage \\\\\n"
        latex += "\\midrule\n"
        
        threshold = 5
        for model_name in self.models:
            recall_key = f"threshold_{threshold}_recall"
            coverage_key = f"threshold_{threshold}_coverage"
            
            recall_values = self.results['item_cold_start'][model_name].get(recall_key, [])
            coverage_values = self.results['item_cold_start'][model_name].get(coverage_key, [])
            
            recall_mean = np.mean(recall_values) if recall_values else 0
            coverage_mean = np.mean(coverage_values) if coverage_values else 0
            
            latex += f"{model_name} & {recall_mean:.4f} & {coverage_mean:.4f} \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex


def run_cold_start_analysis():
    """Run cold-start analysis"""
    
    analyzer = ColdStartAnalyzer(
        models=['ItemKNN', 'BPR-MF', 'NeuMF', 'LightGCN', 'SASRec', 'ShapleyRec'],
        interaction_thresholds=[1, 3, 5, 10, 20],
        num_runs=5
    )
    
    results = analyzer.run('ml-1m')
    
    return results


if __name__ == "__main__":
    run_cold_start_analysis()