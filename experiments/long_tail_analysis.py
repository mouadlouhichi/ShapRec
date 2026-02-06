"""
Long-Tail Analysis for Q1 Paper

Evaluates model performance on:
1. Popular vs unpopular items
2. Active vs inactive users
3. Long-tail item exposure
4. Popularity bias analysis
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict, Counter
import torch
from tqdm import tqdm

from config import config
from data import load_dataset, RecommendationData
from models import get_model
from training import Trainer
from evaluation import MetricsCalculator
from utils import set_seed, get_logger


logger = get_logger(__name__)


class LongTailAnalysis:
    """
    Analyze model behavior on long-tail items and users.
    
    Key metrics:
    1. Performance by item popularity group
    2. Performance by user activity level
    3. Long-tail coverage
    4. Popularity bias (ARP, APLT)
    5. Gini coefficient of recommendations
    """
    
    def __init__(self,
                 datasets: List[str],
                 models: List[str],
                 num_groups: int = 5,
                 num_runs: int = 5,
                 device: str = 'cuda'):
        
        self.datasets = datasets
        self.models = models
        self.num_groups = num_groups  # Split into N popularity groups
        self.num_runs = num_runs
        self.device = device
        
        self.metrics_calculator = MetricsCalculator()
        self.results = defaultdict(lambda: defaultdict(dict))
    
    def compute_popularity_groups(self, data: RecommendationData) -> Dict[str, List[int]]:
        """
        Split items into popularity groups
        
        Returns:
            Dictionary mapping group name to list of item IDs
        """
        # Count item occurrences
        item_counts = Counter(data.train_data['item_ids'])
        
        # Sort items by popularity
        sorted_items = sorted(item_counts.keys(), key=lambda x: item_counts[x])
        
        # Split into groups
        items_per_group = len(sorted_items) // self.num_groups
        
        groups = {}
        group_names = ['very_unpopular', 'unpopular', 'medium', 'popular', 'very_popular']
        
        for i in range(self.num_groups):
            start_idx = i * items_per_group
            if i == self.num_groups - 1:
                end_idx = len(sorted_items)
            else:
                end_idx = (i + 1) * items_per_group
            
            group_name = group_names[i] if i < len(group_names) else f'group_{i}'
            groups[group_name] = sorted_items[start_idx:end_idx]
        
        return groups
    
    def compute_user_activity_groups(self, data: RecommendationData) -> Dict[str, List[int]]:
        """
        Split users into activity groups
        """
        # Count user interactions
        user_counts = Counter(data.train_data['user_ids'])
        
        # Sort users by activity
        sorted_users = sorted(user_counts.keys(), key=lambda x: user_counts[x])
        
        # Split into groups
        users_per_group = len(sorted_users) // self.num_groups
        
        groups = {}
        group_names = ['very_inactive', 'inactive', 'medium', 'active', 'very_active']
        
        for i in range(self.num_groups):
            start_idx = i * users_per_group
            if i == self.num_groups - 1:
                end_idx = len(sorted_users)
            else:
                end_idx = (i + 1) * users_per_group
            
            group_name = group_names[i] if i < len(group_names) else f'group_{i}'
            groups[group_name] = sorted_users[start_idx:end_idx]
        
        return groups
    
    def compute_popularity_metrics(self, recommendations: List[List[int]],
                                   item_popularity: Dict[int, int],
                                   num_items: int) -> Dict[str, float]:
        """
        Compute popularity-related metrics
        
        Metrics:
        - ARP: Average Recommendation Popularity
        - APLT: Average Percentage of Long Tail Items
        - Coverage: Catalog coverage
        - Gini: Gini coefficient of recommendations
        """
        all_recommended = []
        long_tail_counts = []
        
        # Define long-tail threshold (bottom 80% of items by popularity)
        sorted_items = sorted(item_popularity.keys(), key=lambda x: item_popularity[x])
        long_tail_items = set(sorted_items[:int(len(sorted_items) * 0.8)])
        
        total_pop = sum(item_popularity.values())
        
        for recs in recommendations:
            # ARP contribution
            rec_popularity = [item_popularity.get(item, 0) for item in recs]
            all_recommended.extend(recs)
            
            # APLT contribution
            long_tail_count = sum(1 for item in recs if item in long_tail_items)
            long_tail_counts.append(long_tail_count / len(recs) if recs else 0)
        
        # Compute metrics
        unique_recommended = set(all_recommended)
        coverage = len(unique_recommended) / num_items
        
        # ARP
        arp = np.mean([item_popularity.get(item, 0) for item in all_recommended]) / (total_pop / num_items)
        
        # APLT
        aplt = np.mean(long_tail_counts)
        
        # Gini coefficient
        rec_counts = Counter(all_recommended)
        counts = np.array([rec_counts.get(i, 0) for i in range(num_items)])
        gini = self._compute_gini(counts)
        
        return {
            'coverage': coverage,
            'arp': arp,
            'aplt': aplt,
            'gini': gini,
            'unique_items': len(unique_recommended)
        }
    
    def _compute_gini(self, values: np.ndarray) -> float:
        """Compute Gini coefficient"""
        sorted_values = np.sort(values)
        n = len(sorted_values)
        cumsum = np.cumsum(sorted_values)
        
        if cumsum[-1] == 0:
            return 0.0
        
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
    
    def run_long_tail_experiment(self, output_dir: str = 'results/long_tail'):
        """Run long-tail analysis experiment"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for dataset_name in self.datasets:
            logger.info(f"\n{'='*60}")
            logger.info(f"Long-Tail Analysis: {dataset_name}")
            logger.info(f"{'='*60}")
            
            data = load_dataset(dataset_name, str(config.DATA_DIR))
            
            # Compute groups
            item_groups = self.compute_popularity_groups(data)
            user_groups = self.compute_user_activity_groups(data)
            
            # Item popularity
            item_popularity = Counter(data.train_data['item_ids'])
            
            logger.info(f"Item groups: {[(k, len(v)) for k, v in item_groups.items()]}")
            logger.info(f"User groups: {[(k, len(v)) for k, v in user_groups.items()]}")
            
            for model_name in self.models:
                logger.info(f"\nModel: {model_name}")
                
                all_performance_by_item_group = defaultdict(list)
                all_performance_by_user_group = defaultdict(list)
                all_popularity_metrics = defaultdict(list)
                
                for run_id in range(self.num_runs):
                    set_seed(config.experiment.seed + run_id)
                    
                    # Train model
                    model = get_model(
                        model_name,
                        num_users=data.num_users,
                        num_items=data.num_items
                    ).to(self.device)
                    
                    trainer = Trainer(model, data, self.device)
                    trainer.train()
                    
                    # Evaluate by item popularity group
                    item_group_metrics = self._evaluate_by_item_group(
                        model, data, item_groups
                    )
                    for group, metrics in item_group_metrics.items():
                        for metric, value in metrics.items():
                            all_performance_by_item_group[f"{group}_{metric}"].append(value)
                    
                    # Evaluate by user activity group
                    user_group_metrics = self._evaluate_by_user_group(
                        model, data, user_groups
                    )
                    for group, metrics in user_group_metrics.items():
                        for metric, value in metrics.items():
                            all_performance_by_user_group[f"{group}_{metric}"].append(value)
                    
                    # Compute popularity metrics
                    all_recs = self._get_all_recommendations(model, data)
                    pop_metrics = self.compute_popularity_metrics(
                        all_recs, item_popularity, data.num_items
                    )
                    for metric, value in pop_metrics.items():
                        all_popularity_metrics[metric].append(value)
                
                # Store results
                self.results[dataset_name][model_name] = {
                    'by_item_group': {
                        k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
                        for k, v in all_performance_by_item_group.items()
                    },
                    'by_user_group': {
                        k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
                        for k, v in all_performance_by_user_group.items()
                    },
                    'popularity_metrics': {
                        k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
                        for k, v in all_popularity_metrics.items()
                    }
                }
        
        # Save results
        self._save_results(output_path)
        self._generate_latex_tables(output_path)
        
        return self.results
    
    def _evaluate_by_item_group(self, model, data: RecommendationData,
                                 item_groups: Dict[str, List[int]]) -> Dict[str, Dict]:
        """Evaluate performance for each item popularity group"""
        
        model.eval()
        group_metrics = {}
        
        for group_name, group_items in item_groups.items():
            group_item_set = set(group_items)
            all_metrics = []
            
            # Filter test set to this group's items
            for user_id in list(data.test_set.keys())[:500]:
                # Ground truth items in this group
                user_test_items = set(data.test_set[user_id])
                group_test_items = user_test_items & group_item_set
                
                if len(group_test_items) == 0:
                    continue
                
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    with torch.no_grad():
                        recs = model.recommend(user_id, top_k=50, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, group_test_items
                    )
                    all_metrics.append(user_metrics)
                except:
                    continue
            
            if all_metrics:
                group_metrics[group_name] = self.metrics_calculator.aggregate_metrics(all_metrics)
            else:
                group_metrics[group_name] = {}
        
        return group_metrics
    
    def _evaluate_by_user_group(self, model, data: RecommendationData,
                                 user_groups: Dict[str, List[int]]) -> Dict[str, Dict]:
        """Evaluate performance for each user activity group"""
        
        model.eval()
        group_metrics = {}
        
        for group_name, group_users in user_groups.items():
            group_user_set = set(group_users)
            all_metrics = []
            
            for user_id in group_user_set:
                if user_id not in data.test_set:
                    continue
                
                ground_truth = set(data.test_set[user_id])
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    with torch.no_grad():
                        recs = model.recommend(user_id, top_k=50, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = self.metrics_calculator.compute_metrics(
                        ranked_items, ground_truth
                    )
                    all_metrics.append(user_metrics)
                except:
                    continue
            
            if all_metrics:
                group_metrics[group_name] = self.metrics_calculator.aggregate_metrics(all_metrics)
            else:
                group_metrics[group_name] = {}
        
        return group_metrics
    
    def _get_all_recommendations(self, model, data: RecommendationData,
                                  top_k: int = 10) -> List[List[int]]:
        """Get recommendations for all test users"""
        
        model.eval()
        all_recs = []
        
        with torch.no_grad():
            for user_id in list(data.test_set.keys())[:1000]:
                exclude = list(data.user_history.get(user_id, []))
                
                try:
                    recs = model.recommend(user_id, top_k=top_k, exclude_items=exclude)
                    all_recs.append([item for item, _ in recs])
                except:
                    continue
        
        return all_recs
    
    def _save_results(self, output_path: Path):
        """Save results to JSON"""
        with open(output_path / 'long_tail_results.json', 'w') as f:
            json.dump(dict(self.results), f, indent=2)
    
    def _generate_latex_tables(self, output_path: Path):
        """Generate LaTeX tables for paper"""
        
        # Table 1: Performance by item popularity group
        latex = """\\begin{table*}[t]
\\centering
\\caption{Performance (NDCG@10) by item popularity group. Lower group = less popular items.}
\\label{tab:long_tail_items}
\\begin{tabular}{l|ccccc}
\\toprule
Model & Very Unpopular & Unpopular & Medium & Popular & Very Popular \\\\
\\midrule
"""
        
        for model_name in self.models:
            row = model_name
            for group in ['very_unpopular', 'unpopular', 'medium', 'popular', 'very_popular']:
                key = f"{group}_ndcg@10"
                values = []
                for dataset in self.datasets:
                    if dataset in self.results and model_name in self.results[dataset]:
                        if key in self.results[dataset][model_name].get('by_item_group', {}):
                            values.append(self.results[dataset][model_name]['by_item_group'][key]['mean'])
                
                if values:
                    row += f" & {np.mean(values):.4f}"
                else:
                    row += " & -"
            
            latex += row + " \\\\\n"
        
        latex += """\\bottomrule
\\end{tabular}
\\end{table*}
"""
        
        with open(output_path / 'long_tail_items_table.tex', 'w') as f:
            f.write(latex)
        
        # Table 2: Popularity bias metrics
        latex2 = """\\begin{table}[t]
\\centering
\\caption{Popularity bias metrics. Lower ARP and Gini, higher APLT and Coverage indicate less bias.}
\\label{tab:popularity_bias}
\\begin{tabular}{l|cccc}
\\toprule
Model & ARP $\\downarrow$ & APLT $\\uparrow$ & Coverage $\\uparrow$ & Gini $\\downarrow$ \\\\
\\midrule
"""
        
        for model_name in self.models:
            row = model_name
            for metric in ['arp', 'aplt', 'coverage', 'gini']:
                values = []
                for dataset in self.datasets:
                    if dataset in self.results and model_name in self.results[dataset]:
                        if metric in self.results[dataset][model_name].get('popularity_metrics', {}):
                            values.append(self.results[dataset][model_name]['popularity_metrics'][metric]['mean'])
                
                if values:
                    row += f" & {np.mean(values):.4f}"
                else:
                    row += " & -"
            
            latex2 += row + " \\\\\n"
        
        latex2 += """\\bottomrule
\\end{tabular}
\\end{table}
"""
        
        with open(output_path / 'popularity_bias_table.tex', 'w') as f:
            f.write(latex2)


def run_long_tail_analysis():
    """Main function"""
    
    analysis = LongTailAnalysis(
        datasets=['ml-1m', 'amazon-books'],
        models=['Pop', 'ItemKNN', 'BPR-MF', 'NCF', 'LightGCN', 'SASRec', 'ShapleyRec'],
        num_groups=5,
        num_runs=5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    results = analysis.run_long_tail_experiment()
    return results


if __name__ == "__main__":
    run_long_tail_analysis()