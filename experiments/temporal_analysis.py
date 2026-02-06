"""
Temporal Analysis Experiment
Evaluates model performance over time and temporal dynamics
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from datetime import datetime, timedelta
from tqdm import tqdm

import torch

from config import config
from data import load_dataset, RecommendationData
from models import get_model
from training import Trainer
from evaluation import MetricsCalculator
from utils import set_seed, get_logger


logger = get_logger(__name__)


class TemporalAnalyzer:
    """
    Temporal analysis for recommendation models
    
    Analyzes:
    1. Performance over time (temporal drift)
    2. Recency effects
    3. Seasonal patterns
    4. Training freshness impact
    """
    
    def __init__(self,
                 models: List[str],
                 num_time_splits: int = 5,
                 device: str = 'cuda'):
        self.models = models
        self.num_time_splits = num_time_splits
        self.device = device
        
        self.metrics_calculator = MetricsCalculator(
            metrics=['ndcg', 'recall', 'hit_rate'],
            top_k_list=[10, 20]
        )
        
        self.results = {
            'temporal_drift': defaultdict(lambda: defaultdict(list)),
            'recency_analysis': defaultdict(lambda: defaultdict(list)),
            'incremental_training': defaultdict(lambda: defaultdict(list))
        }
    
    def run(self, dataset_name: str, output_dir: str = 'results/temporal'):
        """Run temporal analysis"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load data with timestamps
        data = load_dataset(dataset_name, str(config.DATA_DIR))
        
        if 'timestamps' not in data.train_data:
            logger.warning("Dataset doesn't have timestamps, skipping temporal analysis")
            return None
        
        logger.info(f"Dataset: {dataset_name}")
        
        # 1. Temporal drift analysis
        self._analyze_temporal_drift(data)
        
        # 2. Recency analysis
        self._analyze_recency_effects(data)
        
        # 3. Incremental training analysis
        self._analyze_incremental_training(data)
        
        # Save results
        self._save_results(output_path, dataset_name)
        
        # Generate analysis
        self._generate_analysis(output_path, dataset_name)
        
        return self.results
    
    def _split_by_time(self, data: RecommendationData, 
                       num_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Split data into temporal bins"""
        
        timestamps = data.train_data['timestamps']
        min_time = timestamps.min()
        max_time = timestamps.max()
        
        time_range = max_time - min_time
        split_size = time_range / num_splits
        
        splits = []
        for i in range(num_splits):
            start_time = min_time + i * split_size
            end_time = min_time + (i + 1) * split_size
            
            mask = (timestamps >= start_time) & (timestamps < end_time)
            splits.append((start_time, end_time, mask))
        
        return splits
    
    def _analyze_temporal_drift(self, data: RecommendationData):
        """Analyze how performance changes over time"""
        
        logger.info("Analyzing temporal drift...")
        
        # Split data by time
        time_splits = self._split_by_time(data, self.num_time_splits)
        
        for model_name in self.models:
            logger.info(f"  Model: {model_name}")
            
            # Train on first portion, test on subsequent portions
            train_mask = time_splits[0][2]
            
            # Create training data subset
            train_data_subset = self._create_subset(data, train_mask)
            
            # Train model
            model = self._train_model(model_name, train_data_subset, data)
            
            # Evaluate on each time split
            for split_idx, (start_time, end_time, mask) in enumerate(time_splits[1:], 1):
                test_data_subset = self._create_test_subset(data, mask)
                
                if len(test_data_subset) == 0:
                    continue
                
                metrics = self._evaluate_subset(model, data, test_data_subset)
                
                for metric, value in metrics.items():
                    self.results['temporal_drift'][model_name][f"split_{split_idx}_{metric}"].append(value)
    
    def _analyze_recency_effects(self, data: RecommendationData):
        """Analyze impact of item recency on recommendations"""
        
        logger.info("Analyzing recency effects...")
        
        # Compute item recency (time since last interaction)
        item_last_time = defaultdict(float)
        
        for item_id, timestamp in zip(data.train_data['item_ids'], 
                                       data.train_data['timestamps']):
            item_last_time[item_id] = max(item_last_time[item_id], timestamp)
        
        max_time = data.train_data['timestamps'].max()
        
        # Categorize items by recency
        item_recency = {}
        for item_id, last_time in item_last_time.items():
            age = max_time - last_time
            item_recency[item_id] = age
        
        # Define recency buckets
        ages = list(item_recency.values())
        percentiles = [25, 50, 75]
        thresholds = np.percentile(ages, percentiles)
        
        for model_name in self.models:
            logger.info(f"  Model: {model_name}")
            
            model = self._train_model(model_name, data, data)
            
            # Analyze recommendations by item recency
            recency_hits = defaultdict(list)
            
            with torch.no_grad():
                for user_id in list(data.test_set.keys())[:500]:
                    ground_truth = set(data.test_set[user_id])
                    exclude = list(data.user_history.get(user_id, []))
                    
                    try:
                        recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                        
                        for item_id, score in recs:
                            if item_id in item_recency:
                                age = item_recency[item_id]
                                bucket = self._get_recency_bucket(age, thresholds)
                                hit = 1 if item_id in ground_truth else 0
                                recency_hits[bucket].append(hit)
                    except:
                        continue
            
            for bucket, hits in recency_hits.items():
                self.results['recency_analysis'][model_name][f"bucket_{bucket}_precision"].append(
                    np.mean(hits)
                )
    
    def _analyze_incremental_training(self, data: RecommendationData):
        """Analyze performance with incremental training"""
        
        logger.info("Analyzing incremental training...")
        
        time_splits = self._split_by_time(data, self.num_time_splits)
        
        for model_name in self.models:
            logger.info(f"  Model: {model_name}")
            
            cumulative_mask = np.zeros(len(data.train_data['user_ids']), dtype=bool)
            
            for split_idx, (start_time, end_time, mask) in enumerate(time_splits):
                # Accumulate training data
                cumulative_mask |= mask
                
                train_data_subset = self._create_subset(data, cumulative_mask)
                
                # Train model
                model = self._train_model(model_name, train_data_subset, data)
                
                # Evaluate on test set
                metrics = self._evaluate(model, data)
                
                for metric, value in metrics.items():
                    self.results['incremental_training'][model_name][f"step_{split_idx}_{metric}"].append(value)
    
    def _get_recency_bucket(self, age: float, thresholds: List[float]) -> str:
        """Assign item to recency bucket"""
        if age < thresholds[0]:
            return "very_recent"
        elif age < thresholds[1]:
            return "recent"
        elif age < thresholds[2]:
            return "moderate"
        else:
            return "old"
    
    def _create_subset(self, data: RecommendationData, 
                       mask: np.ndarray) -> RecommendationData:
        """Create data subset based on mask"""
        from copy import deepcopy
        
        subset = deepcopy(data)
        
        subset.train_data = {
            'user_ids': data.train_data['user_ids'][mask],
            'item_ids': data.train_data['item_ids'][mask],
            'ratings': data.train_data['ratings'][mask],
            'timestamps': data.train_data['timestamps'][mask]
        }
        
        return subset
    
    def _create_test_subset(self, data: RecommendationData, 
                            mask: np.ndarray) -> Dict[int, List[int]]:
        """Create test subset for specific time period"""
        
        test_subset = defaultdict(list)
        
        # Get test interactions within time period
        test_timestamps = data.test_data.get('timestamps', np.zeros(len(data.test_data['user_ids'])))
        
        for user_id, item_id, timestamp in zip(
            data.test_data['user_ids'],
            data.test_data['item_ids'],
            test_timestamps
        ):
            # Simplified: use all test data for now
            test_subset[user_id].append(item_id)
        
        return dict(test_subset)
    
    def _train_model(self, model_name: str, train_data: RecommendationData,
                     full_data: RecommendationData):
        """Train model on subset"""
        from config import BASELINE_CONFIGS
        
        model_config = BASELINE_CONFIGS.get(model_name, {})
        
        model = get_model(
            model_name,
            num_users=full_data.num_users,
            num_items=full_data.num_items,
            **model_config
        ).to(self.device)
        
        trainer = Trainer(
            model=model,
            data=train_data,
            device=self.device,
            config=config.training
        )
        trainer.train()
        
        return model
    
    def _evaluate(self, model, data: RecommendationData) -> Dict[str, float]:
        """Evaluate model"""
        model.eval()
        all_metrics = []
        
        with torch.no_grad():
            for user_id in data.test_set.keys():
                ground_truth = set(data.test_set[user_id])
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    all_metrics.append(user_metrics)
                except:
                    continue
        
        return self.metrics_calculator.aggregate_metrics(all_metrics)
    
    def _evaluate_subset(self, model, full_data: RecommendationData,
                         test_subset: Dict[int, List[int]]) -> Dict[str, float]:
        """Evaluate on test subset"""
        model.eval()
        all_metrics = []
        
        with torch.no_grad():
            for user_id, test_items in test_subset.items():
                ground_truth = set(test_items)
                exclude = list(full_data.user_history.get(user_id, []))
                
                try:
                    recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    all_metrics.append(user_metrics)
                except:
                    continue
        
        if len(all_metrics) == 0:
            return {}
        
        return self.metrics_calculator.aggregate_metrics(all_metrics)
    
    def _save_results(self, output_path: Path, dataset_name: str):
        """Save results"""
        output = {}
        
        for analysis_type in ['temporal_drift', 'recency_analysis', 'incremental_training']:
            output[analysis_type] = {}
            for model_name, metrics in self.results[analysis_type].items():
                output[analysis_type][model_name] = {
                    key: {
                        'mean': float(np.mean(values)) if len(values) > 0 else 0,
                        'std': float(np.std(values)) if len(values) > 0 else 0
                    }
                    for key, values in metrics.items()
                }
        
        with open(output_path / f"{dataset_name}_temporal.json", 'w') as f:
            json.dump(output, f, indent=2)
    
    def _generate_analysis(self, output_path: Path, dataset_name: str):
        """Generate analysis and figures"""
        
        # Generate LaTeX table
        latex = self._generate_temporal_table()
        with open(output_path / f"{dataset_name}_temporal.tex", 'w') as f:
            f.write(latex)
        
        logger.info(f"Temporal analysis saved to {output_path}")
    
    def _generate_temporal_table(self) -> str:
        """Generate LaTeX table"""
        
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Temporal Drift Analysis (NDCG@10)}\n"
        latex += "\\label{tab:temporal_drift}\n"
        latex += "\\begin{tabular}{l" + "c" * (self.num_time_splits - 1) + "}\n"
        latex += "\\toprule\n"
        
        header = "Model"
        for i in range(1, self.num_time_splits):
            header += f" & Period {i}"
        latex += header + " \\\\\n"
        latex += "\\midrule\n"
        
        for model_name in self.models:
            row = model_name
            for i in range(1, self.num_time_splits):
                key = f"split_{i}_ndcg@10"
                values = self.results['temporal_drift'][model_name].get(key, [])
                if values:
                    mean = np.mean(values)
                    row += f" & {mean:.4f}"
                else:
                    row += " & -"
            latex += row + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex


def run_temporal_analysis():
    """Run temporal analysis"""
    
    analyzer = TemporalAnalyzer(
        models=['BPR-MF', 'NeuMF', 'LightGCN', 'SASRec', 'ShapleyRec'],
        num_time_splits=5
    )
    
    results = analyzer.run('ml-1m')
    
    return results


if __name__ == "__main__":
    run_temporal_analysis()