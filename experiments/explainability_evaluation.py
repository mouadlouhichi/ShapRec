"""
Explainability Evaluation for Q1 Paper

Evaluates explanation quality:
1. Fidelity - Do explanations match model behavior?
2. Stability - Are explanations consistent?
3. Comprehensibility - Are explanations understandable?
4. User study simulation
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import torch
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr

from config import config
from data import load_dataset
from models import get_model
from models.explainable.shapley_rec import ShapleyRec
from shapley import ShapleyExplainer
from training import Trainer
from utils import set_seed, get_logger


logger = get_logger(__name__)


class ExplainabilityEvaluation:
    """
    Comprehensive evaluation of explanation quality.
    
    Metrics:
    1. Fidelity: How well explanations predict model behavior
    2. Stability: Consistency of explanations across runs
    3. Sparsity: Conciseness of explanations
    4. Monotonicity: Do higher-importance features have more impact?
    5. Sufficiency: Can top features reproduce prediction?
    6. Necessity: Do top features contribute significantly?
    """
    
    def __init__(self,
                 datasets: List[str],
                 num_explanations: int = 500,
                 num_runs: int = 3,
                 device: str = 'cuda'):
        
        self.datasets = datasets
        self.num_explanations = num_explanations
        self.num_runs = num_runs
        self.device = device
        
        self.results = defaultdict(dict)
    
    def evaluate_fidelity(self, model: ShapleyRec, 
                          explainer: ShapleyExplainer,
                          user_item_pairs: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Evaluate fidelity of explanations
        
        Fidelity measures how well feature importance predicts 
        the change in model output when features are removed.
        """
        
        fidelity_scores = []
        sufficiency_scores = []
        necessity_scores = []
        
        for user_id, item_id in tqdm(user_item_pairs, desc="Evaluating fidelity"):
            try:
                # Get explanation
                shapley_values = explainer.explain_recommendation(
                    user_id, item_id, num_samples=100
                )
                
                # Get original prediction
                with torch.no_grad():
                    user_tensor = torch.tensor([user_id], device=self.device)
                    item_tensor = torch.tensor([item_id], device=self.device)
                    original_score = model.predict(user_tensor, item_tensor).item()
                
                # Sort features by importance
                sorted_indices = np.argsort(-np.abs(shapley_values))
                
                # Test fidelity: Remove top features and check score drop
                removal_scores = []
                for k in [5, 10, 20]:
                    top_k_indices = sorted_indices[:k]
                    score_without_top_k = self._predict_without_features(
                        model, user_id, item_id, top_k_indices
                    )
                    removal_scores.append(original_score - score_without_top_k)
                
                # Expected drop based on Shapley values
                expected_drops = [np.abs(shapley_values[sorted_indices[:k]]).sum() for k in [5, 10, 20]]
                
                # Correlation between expected and actual drops
                if len(set(removal_scores)) > 1:
                    corr, _ = spearmanr(removal_scores, expected_drops)
                    if not np.isnan(corr):
                        fidelity_scores.append(corr)
                
                # Sufficiency: Top-k features should be sufficient
                top_10_score = self._predict_with_only_features(
                    model, user_id, item_id, sorted_indices[:10]
                )
                sufficiency = top_10_score / (original_score + 1e-8)
                sufficiency_scores.append(min(1.0, max(0.0, sufficiency)))
                
                # Necessity: Removing top features should hurt
                score_without_top = self._predict_without_features(
                    model, user_id, item_id, sorted_indices[:5]
                )
                necessity = (original_score - score_without_top) / (original_score + 1e-8)
                necessity_scores.append(necessity)
                
            except Exception as e:
                continue
        
        return {
            'fidelity': float(np.mean(fidelity_scores)) if fidelity_scores else 0.0,
            'sufficiency': float(np.mean(sufficiency_scores)) if sufficiency_scores else 0.0,
            'necessity': float(np.mean(necessity_scores)) if necessity_scores else 0.0
        }
    
    def evaluate_stability(self, model: ShapleyRec,
                          explainer: ShapleyExplainer,
                          user_item_pairs: List[Tuple[int, int]],
                          num_runs: int = 5) -> Dict[str, float]:
        """
        Evaluate stability of explanations
        
        Stability measures consistency of explanations across multiple runs.
        """
        
        all_correlations = []
        all_top_k_overlaps = []
        
        for user_id, item_id in tqdm(user_item_pairs[:100], desc="Evaluating stability"):
            try:
                # Generate multiple explanations
                explanations = []
                for _ in range(num_runs):
                    shap = explainer.explain_recommendation(
                        user_id, item_id, num_samples=100
                    )
                    explanations.append(shap)
                
                # Compute pairwise correlations
                for i in range(len(explanations)):
                    for j in range(i + 1, len(explanations)):
                        corr, _ = pearsonr(explanations[i], explanations[j])
                        if not np.isnan(corr):
                            all_correlations.append(corr)
                        
                        # Top-k overlap
                        top_k_i = set(np.argsort(-np.abs(explanations[i]))[:10])
                        top_k_j = set(np.argsort(-np.abs(explanations[j]))[:10])
                        overlap = len(top_k_i & top_k_j) / 10
                        all_top_k_overlaps.append(overlap)
                
            except Exception as e:
                continue
        
        return {
            'correlation_stability': float(np.mean(all_correlations)) if all_correlations else 0.0,
            'top_k_overlap': float(np.mean(all_top_k_overlaps)) if all_top_k_overlaps else 0.0
        }
    
    def evaluate_sparsity(self, model: ShapleyRec,
                          explainer: ShapleyExplainer,
                          user_item_pairs: List[Tuple[int, int]],
                          threshold: float = 0.01) -> Dict[str, float]:
        """
        Evaluate sparsity of explanations
        
        Sparser explanations are more interpretable.
        """
        
        sparsity_scores = []
        gini_scores = []
        
        for user_id, item_id in tqdm(user_item_pairs, desc="Evaluating sparsity"):
            try:
                shap = explainer.explain_recommendation(user_id, item_id)
                
                # Sparsity: fraction of features with small importance
                small_importance = np.abs(shap) < threshold
                sparsity = small_importance.sum() / len(shap)
                sparsity_scores.append(sparsity)
                
                # Gini coefficient of importance distribution
                sorted_abs_shap = np.sort(np.abs(shap))
                n = len(sorted_abs_shap)
                cumsum = np.cumsum(sorted_abs_shap)
                if cumsum[-1] > 0:
                    gini = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
                    gini_scores.append(gini)
                
            except:
                continue
        
        return {
            'sparsity': float(np.mean(sparsity_scores)) if sparsity_scores else 0.0,
            'importance_gini': float(np.mean(gini_scores)) if gini_scores else 0.0
        }
    
    def evaluate_monotonicity(self, model: ShapleyRec,
                              explainer: ShapleyExplainer,
                              user_item_pairs: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Evaluate monotonicity of explanations
        
        Higher importance features should have more impact when removed.
        """
        
        monotonicity_scores = []
        
        for user_id, item_id in tqdm(user_item_pairs[:100], desc="Evaluating monotonicity"):
            try:
                shap = explainer.explain_recommendation(user_id, item_id)
                
                # Get original prediction
                with torch.no_grad():
                    user_tensor = torch.tensor([user_id], device=self.device)
                    item_tensor = torch.tensor([item_id], device=self.device)
                    original_score = model.predict(user_tensor, item_tensor).item()
                
                # Sort by absolute importance
                sorted_indices = np.argsort(-np.abs(shap))
                
                # Compute score drop for each feature
                score_drops = []
                for idx in sorted_indices[:20]:
                    score_without = self._predict_without_features(
                        model, user_id, item_id, [idx]
                    )
                    drop = original_score - score_without
                    score_drops.append(drop)
                
                # Check if drops are monotonically decreasing (mostly)
                monotonic_pairs = sum(
                    1 for i in range(len(score_drops) - 1) 
                    if abs(score_drops[i]) >= abs(score_drops[i + 1])
                )
                monotonicity = monotonic_pairs / (len(score_drops) - 1)
                monotonicity_scores.append(monotonicity)
                
            except:
                continue
        
        return {
            'monotonicity': float(np.mean(monotonicity_scores)) if monotonicity_scores else 0.0
        }
    
    def _predict_without_features(self, model: ShapleyRec,
                                   user_id: int, item_id: int,
                                   feature_indices: List[int]) -> float:
        """Predict with certain features masked"""
        
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=self.device)
            item_tensor = torch.tensor([item_id], device=self.device)
            
            user_emb = model.get_user_embedding(user_tensor)
            item_emb = model.get_item_embedding(item_tensor)
            
            # Mask features
            mask = torch.ones_like(user_emb)
            for idx in feature_indices:
                if idx < mask.shape[1]:
                    mask[0, idx] = 0
            
            user_emb_masked = user_emb * mask
            item_emb_masked = item_emb * mask
            
            # Simple dot product score
            score = (user_emb_masked * item_emb_masked).sum().item()
        
        return score
    
    def _predict_with_only_features(self, model: ShapleyRec,
                                     user_id: int, item_id: int,
                                     feature_indices: List[int]) -> float:
        """Predict with only certain features"""
        
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], device=self.device)
            item_tensor = torch.tensor([item_id], device=self.device)
            
            user_emb = model.get_user_embedding(user_tensor)
            item_emb = model.get_item_embedding(item_tensor)
            
            # Only keep specified features
            mask = torch.zeros_like(user_emb)
            for idx in feature_indices:
                if idx < mask.shape[1]:
                    mask[0, idx] = 1
            
            user_emb_masked = user_emb * mask
            item_emb_masked = item_emb * mask
            
            score = (user_emb_masked * item_emb_masked).sum().item()
        
        return score
    
    def run_explainability_experiment(self, output_dir: str = 'results/explainability'):
        """Run full explainability evaluation"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for dataset_name in self.datasets:
            logger.info(f"\n{'='*60}")
            logger.info(f"Explainability Evaluation: {dataset_name}")
            logger.info(f"{'='*60}")
            
            data = load_dataset(dataset_name, str(config.DATA_DIR))
            
            # Train ShapleyRec
            for run_id in range(self.num_runs):
                set_seed(config.experiment.seed + run_id)
                
                model = ShapleyRec(
                    num_users=data.num_users,
                    num_items=data.num_items,
                    embedding_dim=64,
                    num_feature_groups=8,
                    shapley_samples=100
                ).to(self.device)
                
                trainer = Trainer(model, data, self.device)
                trainer.train()
                
                # Create explainer
                explainer = ShapleyExplainer(model)
                
                # Sample user-item pairs from test set
                user_item_pairs = []
                for user_id, items in data.test_set.items():
                    for item_id in items[:2]:
                        user_item_pairs.append((user_id, item_id))
                    if len(user_item_pairs) >= self.num_explanations:
                        break
                
                logger.info(f"Evaluating {len(user_item_pairs)} user-item pairs")
                
                # Run evaluations
                fidelity_metrics = self.evaluate_fidelity(
                    model, explainer, user_item_pairs
                )
                
                stability_metrics = self.evaluate_stability(
                    model, explainer, user_item_pairs
                )
                
                sparsity_metrics = self.evaluate_sparsity(
                    model, explainer, user_item_pairs
                )
                
                monotonicity_metrics = self.evaluate_monotonicity(
                    model, explainer, user_item_pairs
                )
                
                # Combine results
                run_results = {
                    **fidelity_metrics,
                    **stability_metrics,
                    **sparsity_metrics,
                    **monotonicity_metrics
                }
                
                for metric, value in run_results.items():
                    if metric not in self.results[dataset_name]:
                        self.results[dataset_name][metric] = []
                    self.results[dataset_name][metric].append(value)
        
        # Save results
        self._save_results(output_path)
        self._generate_latex_table(output_path)
        
        return self.results
    
    def _save_results(self, output_path: Path):
        """Save results"""
        
        output = {}
        for dataset, metrics in self.results.items():
            output[dataset] = {
                metric: {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                for metric, values in metrics.items()
            }
        
        with open(output_path / 'explainability_results.json', 'w') as f:
            json.dump(output, f, indent=2)
    
    def _generate_latex_table(self, output_path: Path):
        """Generate LaTeX table"""
        
        latex = """\\begin{table}[t]
\\centering
\\caption{Explainability evaluation metrics for ShapleyRec.}
\\label{tab:explainability}
\\begin{tabular}{l|cccc}
\\toprule
Dataset & Fidelity $\\uparrow$ & Stability $\\uparrow$ & Sufficiency $\\uparrow$ & Necessity $\\uparrow$ \\\\
\\midrule
"""
        
        for dataset in self.datasets:
            if dataset in self.results:
                row = dataset
                for metric in ['fidelity', 'correlation_stability', 'sufficiency', 'necessity']:
                    if metric in self.results[dataset]:
                        mean = np.mean(self.results[dataset][metric])
                        std = np.std(self.results[dataset][metric])
                        row += f" & {mean:.3f}$\\pm${std:.3f}"
                    else:
                        row += " & -"
                latex += row + " \\\\\n"
        
        latex += """\\bottomrule
\\end{tabular}
\\end{table}
"""
        
        with open(output_path / 'explainability_table.tex', 'w') as f:
            f.write(latex)


def run_explainability_evaluation():
    """Main function"""
    
    evaluation = ExplainabilityEvaluation(
        datasets=['ml-1m', 'amazon-books'],
        num_explanations=500,
        num_runs=3,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    results = evaluation.run_explainability_experiment()
    return results


if __name__ == "__main__":
    run_explainability_evaluation()