"""
Ablation study for ShapleyRec components
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

import torch

from config import config
from data import load_dataset
from models.explainable.shapley_rec import ShapleyRec
from training import Trainer
from evaluation import MetricsCalculator
from utils import set_seed, get_logger


logger = get_logger(__name__)


class AblationStudy:
    """
    Ablation study to analyze contribution of each component:
    1. Base model (NCF without Shapley)
    2. + Feature group attention
    3. + Shapley-based training
    4. + Fairness regularization
    5. Full ShapleyRec
    """
    
    def __init__(self, dataset: str, num_runs: int = 5, device: str = 'cuda'):
        self.dataset = dataset
        self.num_runs = num_runs
        self.device = device
        
        self.variants = [
            'base',
            'base+attention',
            'base+attention+shapley',
            'base+attention+fairness',
            'full'  # all components
        ]
        
        self.metrics_calculator = MetricsCalculator()
        self.results = defaultdict(lambda: defaultdict(list))
    
    def run(self, output_dir: str = 'results/ablation'):
        """Run ablation study"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load data
        data = load_dataset(self.dataset, str(config.DATA_DIR))
        
        for variant in self.variants:
            logger.info(f"\n--- Variant: {variant} ---")
            
            for run_id in range(self.num_runs):
                seed = config.experiment.seed + run_id
                set_seed(seed)
                
                logger.info(f"Run {run_id + 1}/{self.num_runs}")
                
                # Create model variant
                model = self._create_variant(variant, data)
                
                # Train
                trainer = Trainer(
                    model=model,
                    data=data,
                    device=self.device,
                    config=config.training
                )
                trainer.train()
                
                # Evaluate
                metrics = self._evaluate(model, data)
                
                for metric, value in metrics.items():
                    self.results[variant][metric].append(value)
        
        # Save and analyze
        self._save_results(output_path)
        self._generate_analysis(output_path)
        
        return self.results
    
    def _create_variant(self, variant: str, data) -> ShapleyRec:
        """Create model variant with specific components enabled/disabled"""
        
        configs = {
            'base': {
                'num_feature_groups': 1,
                'fairness_lambda': 0.0,
                'shapley_samples': 0
            },
            'base+attention': {
                'num_feature_groups': 8,
                'fairness_lambda': 0.0,
                'shapley_samples': 0
            },
            'base+attention+shapley': {
                'num_feature_groups': 8,
                'fairness_lambda': 0.0,
                'shapley_samples': 100
            },
            'base+attention+fairness': {
                'num_feature_groups': 8,
                'fairness_lambda': 0.3,
                'shapley_samples': 0
            },
            'full': {
                'num_feature_groups': 8,
                'fairness_lambda': 0.3,
                'shapley_samples': 100
            }
        }
        
        variant_config = configs[variant]
        
        model = ShapleyRec(
            num_users=data.num_users,
            num_items=data.num_items,
            embedding_dim=config.model.embedding_dim,
            hidden_dims=config.model.hidden_dims,
            **variant_config
        )
        
        return model.to(self.device)
    
    def _evaluate(self, model, data) -> Dict[str, float]:
        """Evaluate model"""
        model.eval()
        all_metrics = []
        
        with torch.no_grad():
            for user_id in data.test_set.keys():
                ground_truth = set(data.test_set[user_id])
                exclude_items = list(data.user_history.get(user_id, []))
                
                recommendations = model.recommend(
                    user_id, top_k=50, exclude_items=exclude_items
                )
                ranked_items = [item for item, _ in recommendations]
                
                user_metrics = self.metrics_calculator.compute_metrics(
                    ranked_items, ground_truth
                )
                all_metrics.append(user_metrics)
        
        return self.metrics_calculator.aggregate_metrics(all_metrics)
    
    def _save_results(self, output_path: Path):
        """Save results"""
        results_file = output_path / f"{self.dataset}_ablation.json"
        
        output = {}
        for variant, metrics in self.results.items():
            output[variant] = {
                metric: {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                for metric, values in metrics.items()
            }
        
        with open(results_file, 'w') as f:
            json.dump(output, f, indent=2)
    
    def _generate_analysis(self, output_path: Path):
        """Generate ablation analysis"""
        
        # Calculate contribution of each component
        base_score = np.mean(self.results['base']['ndcg@10'])
        
        contributions = {}
        for variant in self.variants[1:]:
            score = np.mean(self.results[variant]['ndcg@10'])
            contributions[variant] = score - base_score
        
        # Generate LaTeX table
        latex = self._generate_latex_table()
        
        with open(output_path / f"{self.dataset}_ablation.tex", 'w') as f:
            f.write(latex)
        
        logger.info(f"Ablation analysis saved to {output_path}")
    
    def _generate_latex_table(self) -> str:
        """Generate LaTeX table for ablation study"""
        
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += "\\caption{Ablation study on " + self.dataset + "}\n"
        latex += "\\label{tab:ablation}\n"
        latex += "\\begin{tabular}{lcccc}\n"
        latex += "\\toprule\n"
        latex += "Variant & NDCG@10 & Recall@10 & HR@10 & MRR \\\\\n"
        latex += "\\midrule\n"
        
        for variant in self.variants:
            row = variant.replace('+', ' + ')
            for metric in ['ndcg@10', 'recall@10', 'hit_rate@10', 'mrr']:
                if metric in self.results[variant]:
                    mean = np.mean(self.results[variant][metric])
                    std = np.std(self.results[variant][metric])
                    row += f" & {mean:.4f}$\\pm${std:.4f}"
                else:
                    row += " & -"
            latex += row + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex


def run_ablation_study():
    """Run ablation study"""
    
    study = AblationStudy(
        dataset='ml-1m',
        num_runs=5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    results = study.run()
    return results


if __name__ == "__main__":
    run_ablation_study()