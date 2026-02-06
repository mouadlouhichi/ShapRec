"""
Comprehensive baseline comparison experiments for Q1 paper
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

import torch

from config import config, BASELINE_CONFIGS
from data import load_dataset
from models import get_model
from training import Trainer
from evaluation import MetricsCalculator, StatisticalAnalyzer
from utils import set_seed, get_logger, Timer


logger = get_logger(__name__)


class BaselineExperiment:
    """
    Comprehensive baseline comparison experiment
    
    Runs all baselines on multiple datasets with multiple seeds
    for statistical significance testing.
    """
    
    def __init__(self, 
                 datasets: List[str],
                 models: List[str],
                 num_runs: int = 5,
                 device: str = 'cuda'):
        self.datasets = datasets
        self.models = models
        self.num_runs = num_runs
        self.device = device
        
        self.metrics_calculator = MetricsCalculator(
            metrics=['ndcg', 'recall', 'hit_rate', 'mrr', 'precision'],
            top_k_list=[5, 10, 20, 50]
        )
        self.statistical_analyzer = StatisticalAnalyzer()
        
        self.results = defaultdict(lambda: defaultdict(list))
        self.training_times = defaultdict(lambda: defaultdict(list))
        self.inference_times = defaultdict(lambda: defaultdict(list))
    
    def run(self, output_dir: str = 'results/baseline_comparison'):
        """Run full baseline comparison experiment"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for dataset_name in self.datasets:
            logger.info(f"\n{'='*60}")
            logger.info(f"Dataset: {dataset_name}")
            logger.info(f"{'='*60}")
            
            # Load dataset once
            data = load_dataset(dataset_name, str(config.DATA_DIR))
            
            for model_name in self.models:
                logger.info(f"\n--- Model: {model_name} ---")
                
                for run_id in range(self.num_runs):
                    seed = config.experiment.seed + run_id
                    set_seed(seed)
                    
                    logger.info(f"Run {run_id + 1}/{self.num_runs} (seed={seed})")
                    
                    # Train and evaluate
                    results, train_time, infer_time = self._run_single(
                        data, model_name, seed
                    )
                    
                    # Store results
                    for metric, value in results.items():
                        self.results[dataset_name][f"{model_name}_{metric}"].append(value)
                    
                    self.training_times[dataset_name][model_name].append(train_time)
                    self.inference_times[dataset_name][model_name].append(infer_time)
            
            # Save intermediate results
            self._save_results(output_path, dataset_name)
        
        # Final analysis
        self._generate_analysis(output_path)
        
        return self.results
    
    def _run_single(self, data, model_name: str, seed: int):
        """Run a single experiment"""
        
        # Get model configuration
        model_config = BASELINE_CONFIGS.get(model_name, {})
        
        # Initialize model
        model = get_model(
            model_name,
            num_users=data.num_users,
            num_items=data.num_items,
            **model_config
        ).to(self.device)
        
        # Train
        trainer = Trainer(
            model=model,
            data=data,
            device=self.device,
            config=config.training
        )
        
        with Timer() as train_timer:
            trainer.train()
        
        # Evaluate
        with Timer() as infer_timer:
            metrics = self._evaluate(model, data)
        
        return metrics, train_timer.elapsed, infer_timer.elapsed
    
    def _evaluate(self, model, data) -> Dict[str, float]:
        """Evaluate model on test set"""
        
        model.eval()
        all_metrics = []
        
        with torch.no_grad():
            for user_id in tqdm(data.test_set.keys(), desc="Evaluating"):
                ground_truth = set(data.test_set[user_id])
                exclude_items = list(data.user_history.get(user_id, []))
                
                # Get recommendations
                recommendations = model.recommend(
                    user_id, 
                    top_k=max(self.metrics_calculator.top_k_list),
                    exclude_items=exclude_items
                )
                ranked_items = [item for item, score in recommendations]
                
                # Compute metrics
                user_metrics = self.metrics_calculator.compute_metrics(
                    ranked_items, ground_truth
                )
                all_metrics.append(user_metrics)
        
        # Aggregate
        return self.metrics_calculator.aggregate_metrics(all_metrics)
    
    def _save_results(self, output_path: Path, dataset_name: str):
        """Save results for a dataset"""
        
        results_file = output_path / f"{dataset_name}_results.json"
        
        # Convert to serializable format
        dataset_results = {}
        for key, values in self.results[dataset_name].items():
            dataset_results[key] = {
                'values': values,
                'mean': float(np.mean(values)),
                'std': float(np.std(values))
            }
        
        with open(results_file, 'w') as f:
            json.dump(dataset_results, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
    
    def _generate_analysis(self, output_path: Path):
        """Generate comprehensive analysis"""
        
        analysis = {
            'datasets': self.datasets,
            'models': self.models,
            'num_runs': self.num_runs
        }
        
        # Statistical tests for each dataset and metric
        for dataset_name in self.datasets:
            analysis[dataset_name] = {}
            
            # For each metric, compare all models
            metric_keys = set()
            for key in self.results[dataset_name].keys():
                model, metric = key.rsplit('_', 1)
                metric_keys.add(metric)
            
            for metric in metric_keys:
                scores = {}
                for model_name in self.models:
                    key = f"{model_name}_{metric}"
                    if key in self.results[dataset_name]:
                        scores[model_name] = np.array(self.results[dataset_name][key])
                
                if len(scores) >= 2:
                    comparison = self.statistical_analyzer.compare_multiple_models(scores)
                    analysis[dataset_name][metric] = comparison
        
        # Save analysis
        analysis_file = output_path / "statistical_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        # Generate LaTeX tables
        self._generate_latex_tables(analysis, output_path)
        
        logger.info(f"Analysis saved to {output_path}")
    
    def _generate_latex_tables(self, analysis: Dict, output_path: Path):
        """Generate LaTeX tables for paper"""
        
        tables_dir = output_path / "tables"
        tables_dir.mkdir(exist_ok=True)
        
        for dataset_name in self.datasets:
            if dataset_name not in analysis:
                continue
            
            # Main results table
            table = self._create_main_table(dataset_name, analysis)
            
            table_file = tables_dir / f"{dataset_name}_main_results.tex"
            with open(table_file, 'w') as f:
                f.write(table)
        
        # Combined table across datasets
        combined_table = self._create_combined_table(analysis)
        with open(tables_dir / "combined_results.tex", 'w') as f:
            f.write(combined_table)
    
    def _create_main_table(self, dataset_name: str, analysis: Dict) -> str:
        """Create main results table for a dataset"""
        
        metrics = ['ndcg@10', 'recall@10', 'hit_rate@10', 'mrr']
        
        latex = "\\begin{table*}[t]\n"
        latex += "\\centering\n"
        latex += f"\\caption{{Performance comparison on {dataset_name.replace('_', ' ').title()}}}\n"
        latex += "\\label{tab:" + dataset_name + "}\n"
        latex += "\\begin{tabular}{l" + "cc" * len(metrics) + "}\n"
        latex += "\\toprule\n"
        
        # Header
        header = "Model"
        for metric in metrics:
            header += f" & {metric.upper().replace('@', '\\@')} & "
        latex += header[:-2] + "\\\\\n"
        latex += "\\midrule\n"
        
        # Get best values for each metric
        best_values = {}
        for metric in metrics:
            best_values[metric] = 0
            for model in self.models:
                key = f"{model}_{metric}"
                if key in self.results[dataset_name]:
                    mean = np.mean(self.results[dataset_name][key])
                    if mean > best_values[metric]:
                        best_values[metric] = mean
        
        # Model rows
        for model in self.models:
            row = model
            for metric in metrics:
                key = f"{model}_{metric}"
                if key in self.results[dataset_name]:
                    values = self.results[dataset_name][key]
                    mean = np.mean(values)
                    std = np.std(values)
                    
                    # Bold if best
                    if abs(mean - best_values[metric]) < 1e-6:
                        row += f" & \\textbf{{{mean:.4f}}} & $\\pm${std:.4f}"
                    else:
                        row += f" & {mean:.4f} & $\\pm${std:.4f}"
                else:
                    row += " & - & -"
            
            latex += row + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table*}\n"
        
        return latex
    
    def _create_combined_table(self, analysis: Dict) -> str:
        """Create combined table across all datasets"""
        
        latex = "\\begin{table*}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Performance comparison across all datasets (NDCG@10)}\n"
        latex += "\\label{tab:combined}\n"
        latex += "\\begin{tabular}{l" + "c" * len(self.datasets) + "c}\n"
        latex += "\\toprule\n"
        
        # Header
        header = "Model & " + " & ".join(d.replace('_', '-') for d in self.datasets) + " & Avg Rank \\\\\n"
        latex += header
        latex += "\\midrule\n"
        
        # Compute average ranks
        all_ranks = defaultdict(list)
        
        for dataset_name in self.datasets:
            scores = []
            for model in self.models:
                key = f"{model}_ndcg@10"
                if key in self.results[dataset_name]:
                    scores.append((model, np.mean(self.results[dataset_name][key])))
                else:
                    scores.append((model, 0))
            
            scores.sort(key=lambda x: -x[1])
            for rank, (model, _) in enumerate(scores):
                all_ranks[model].append(rank + 1)
        
        # Model rows
        for model in self.models:
            row = model
            for dataset_name in self.datasets:
                key = f"{model}_ndcg@10"
                if key in self.results[dataset_name]:
                    mean = np.mean(self.results[dataset_name][key])
                    row += f" & {mean:.4f}"
                else:
                    row += " & -"
            
            avg_rank = np.mean(all_ranks[model])
            row += f" & {avg_rank:.2f}"
            latex += row + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table*}\n"
        
        return latex


def run_baseline_comparison():
    """Main function to run baseline comparison"""
    
    experiment = BaselineExperiment(
        datasets=['ml-1m', 'amazon-books', 'yelp'],
        models=[
            'Pop', 'ItemKNN', 'BPR-MF', 
            'GMF', 'MLP', 'NeuMF', 'VAE-CF',
            'LightGCN', 'NGCF',
            'SASRec', 'BERT4Rec',
            'ShapleyRec'
        ],
        num_runs=5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    results = experiment.run()
    
    return results


if __name__ == "__main__":
    run_baseline_comparison()