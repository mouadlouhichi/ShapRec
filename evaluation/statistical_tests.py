"""
Statistical significance tests for Q1 paper evaluation
Implements paired t-test, Wilcoxon signed-rank test, and Nemenyi test
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Optional
import warnings


def paired_ttest(scores1: np.ndarray, scores2: np.ndarray, 
                 alpha: float = 0.05) -> Dict[str, float]:
    """
    Paired t-test for comparing two models
    
    Args:
        scores1: Scores from model 1 for each user
        scores2: Scores from model 2 for each user
        alpha: Significance level
        
    Returns:
        Dictionary with t-statistic, p-value, and significance
    """
    t_stat, p_value = stats.ttest_rel(scores1, scores2)
    
    return {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': p_value < alpha,
        'effect_size': cohens_d(scores1, scores2)
    }


def wilcoxon_test(scores1: np.ndarray, scores2: np.ndarray,
                  alpha: float = 0.05) -> Dict[str, float]:
    """
    Wilcoxon signed-rank test (non-parametric alternative to paired t-test)
    
    Args:
        scores1: Scores from model 1
        scores2: Scores from model 2
        alpha: Significance level
        
    Returns:
        Dictionary with test statistic, p-value, and significance
    """
    # Remove ties (equal values)
    diff = scores1 - scores2
    non_zero_mask = diff != 0
    
    if non_zero_mask.sum() < 10:
        warnings.warn("Too few non-zero differences for Wilcoxon test")
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'significant': False
        }
    
    stat, p_value = stats.wilcoxon(scores1[non_zero_mask], 
                                    scores2[non_zero_mask])
    
    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant': p_value < alpha
    }


def cohens_d(scores1: np.ndarray, scores2: np.ndarray) -> float:
    """
    Cohen's d effect size
    """
    diff = scores1 - scores2
    return float(diff.mean() / (diff.std() + 1e-8))


def friedman_test(all_scores: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    """
    Friedman test for comparing multiple models
    
    Args:
        all_scores: Array of shape [num_users, num_models]
        alpha: Significance level
        
    Returns:
        Dictionary with test statistic, p-value, and significance
    """
    stat, p_value = stats.friedmanchisquare(*all_scores.T)
    
    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant': p_value < alpha
    }


def nemenyi_test(all_scores: np.ndarray, model_names: List[str],
                 alpha: float = 0.05) -> Dict[str, any]:
    """
    Nemenyi post-hoc test after Friedman test
    
    Args:
        all_scores: Array of shape [num_users, num_models]
        model_names: Names of models
        alpha: Significance level
        
    Returns:
        Dictionary with critical difference and pairwise comparisons
    """
    num_users, num_models = all_scores.shape
    
    # Compute average ranks
    ranks = np.zeros_like(all_scores)
    for i in range(num_users):
        ranks[i] = stats.rankdata(-all_scores[i])  # Negative for descending
    
    avg_ranks = ranks.mean(axis=0)
    
    # Critical difference
    q_alpha = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164
    }
    
    q = q_alpha.get(num_models, 3.0)  # Default for larger number of models
    cd = q * np.sqrt(num_models * (num_models + 1) / (6 * num_users))
    
    # Pairwise comparisons
    pairwise = {}
    for i in range(num_models):
        for j in range(i + 1, num_models):
            rank_diff = abs(avg_ranks[i] - avg_ranks[j])
            significant = rank_diff > cd
            
            pair_name = f"{model_names[i]} vs {model_names[j]}"
            pairwise[pair_name] = {
                'rank_difference': float(rank_diff),
                'significant': significant
            }
    
    return {
        'average_ranks': {name: float(rank) for name, rank in zip(model_names, avg_ranks)},
        'critical_difference': float(cd),
        'pairwise_comparisons': pairwise
    }


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Bonferroni correction for multiple comparisons
    """
    corrected_alpha = alpha / len(p_values)
    return [p < corrected_alpha for p in p_values]


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Benjamini-Hochberg procedure for controlling FDR
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    
    # BH threshold
    thresholds = [(i + 1) / n * alpha for i in range(n)]
    
    # Find largest p-value below threshold
    below_threshold = sorted_p <= thresholds
    
    if not below_threshold.any():
        return [False] * n
    
    max_idx = np.max(np.where(below_threshold)[0])
    
    # All p-values up to max_idx are significant
    significant = np.zeros(n, dtype=bool)
    significant[sorted_indices[:max_idx + 1]] = True
    
    return significant.tolist()


def bootstrap_confidence_interval(scores: np.ndarray, 
                                   confidence: float = 0.95,
                                   n_bootstrap: int = 1000) -> Tuple[float, float]:
    """
    Bootstrap confidence interval for mean
    
    Args:
        scores: Array of scores
        confidence: Confidence level
        n_bootstrap: Number of bootstrap samples
        
    Returns:
        (lower_bound, upper_bound)
    """
    bootstrap_means = []
    n = len(scores)
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=n, replace=True)
        bootstrap_means.append(sample.mean())
    
    bootstrap_means = np.array(bootstrap_means)
    
    lower_percentile = (1 - confidence) / 2 * 100
    upper_percentile = (1 + confidence) / 2 * 100
    
    return (
        float(np.percentile(bootstrap_means, lower_percentile)),
        float(np.percentile(bootstrap_means, upper_percentile))
    )


class StatisticalAnalyzer:
    """
    Comprehensive statistical analysis for model comparison
    """
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.results = {}
    
    def compare_two_models(self, scores1: np.ndarray, scores2: np.ndarray,
                          model1_name: str, model2_name: str) -> Dict:
        """
        Comprehensive comparison of two models
        """
        comparison = {
            'models': (model1_name, model2_name),
            'mean_scores': {
                model1_name: float(scores1.mean()),
                model2_name: float(scores2.mean())
            },
            'std_scores': {
                model1_name: float(scores1.std()),
                model2_name: float(scores2.std())
            }
        }
        
        # Paired t-test
        comparison['paired_ttest'] = paired_ttest(scores1, scores2, self.alpha)
        
        # Wilcoxon test
        comparison['wilcoxon'] = wilcoxon_test(scores1, scores2, self.alpha)
        
        # Bootstrap CI
        comparison['bootstrap_ci'] = {
            model1_name: bootstrap_confidence_interval(scores1),
            model2_name: bootstrap_confidence_interval(scores2)
        }
        
        # Improvement
        improvement = (scores1.mean() - scores2.mean()) / (scores2.mean() + 1e-8)
        comparison['relative_improvement'] = float(improvement)
        
        return comparison
    
    def compare_multiple_models(self, all_scores: Dict[str, np.ndarray]) -> Dict:
        """
        Comprehensive comparison of multiple models
        
        Args:
            all_scores: Dictionary mapping model name -> scores array
        """
        model_names = list(all_scores.keys())
        scores_matrix = np.column_stack([all_scores[name] for name in model_names])
        
        results = {
            'model_names': model_names,
            'mean_scores': {name: float(all_scores[name].mean()) for name in model_names},
            'std_scores': {name: float(all_scores[name].std()) for name in model_names}
        }
        
        # Friedman test
        results['friedman'] = friedman_test(scores_matrix, self.alpha)
        
        # Post-hoc Nemenyi test
        if results['friedman']['significant']:
            results['nemenyi'] = nemenyi_test(scores_matrix, model_names, self.alpha)
        
        # Pairwise comparisons
        pairwise = {}
        p_values = []
        
        for i, name1 in enumerate(model_names):
            for j, name2 in enumerate(model_names):
                if i < j:
                    comparison = self.compare_two_models(
                        all_scores[name1], all_scores[name2],
                        name1, name2
                    )
                    pairwise[f"{name1} vs {name2}"] = comparison
                    p_values.append(comparison['paired_ttest']['p_value'])
        
        # Bonferroni correction
        bonferroni_significant = bonferroni_correction(p_values, self.alpha)
        
        # BH correction
        bh_significant = benjamini_hochberg(p_values, self.alpha)
        
        results['pairwise_comparisons'] = pairwise
        results['bonferroni_significant'] = bonferroni_significant
        results['bh_significant'] = bh_significant
        
        return results
    
    def generate_latex_table(self, results: Dict, 
                            metric_name: str = "NDCG@10") -> str:
        """
        Generate LaTeX table for paper
        """
        model_names = results['model_names']
        
        latex = "\\begin{table}[t]\n"
        latex += "\\centering\n"
        latex += f"\\caption{{Statistical comparison of models on {metric_name}}}\n"
        latex += "\\begin{tabular}{l" + "c" * len(model_names) + "}\n"
        latex += "\\toprule\n"
        
        # Header
        latex += "Model & " + " & ".join(model_names) + " \\\\\n"
        latex += "\\midrule\n"
        
        # Scores
        latex += "Mean & "
        means = [f"{results['mean_scores'][name]:.4f}" for name in model_names]
        latex += " & ".join(means) + " \\\\\n"
        
        latex += "Std & "
        stds = [f"{results['std_scores'][name]:.4f}" for name in model_names]
        latex += " & ".join(stds) + " \\\\\n"
        
        # Ranks
        if 'nemenyi' in results:
            latex += "Avg Rank & "
            ranks = [f"{results['nemenyi']['average_ranks'][name]:.2f}" 
                    for name in model_names]
            latex += " & ".join(ranks) + " \\\\\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{table}\n"
        
        return latex