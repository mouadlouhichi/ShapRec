"""
Statistical significance tests for model comparison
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
        scores1: Per-user scores from model 1
        scores2: Per-user scores from model 2
        alpha: Significance level
        
    Returns:
        Test results dictionary
    """
    t_stat, p_value = stats.ttest_rel(scores1, scores2)
    
    # Cohen's d effect size
    diff = scores1 - scores2
    effect_size = diff.mean() / (diff.std() + 1e-8)
    
    return {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant': p_value < alpha,
        'effect_size': float(effect_size),
        'mean_diff': float(diff.mean())
    }


def wilcoxon_test(scores1: np.ndarray, scores2: np.ndarray,
                  alpha: float = 0.05) -> Dict[str, float]:
    """
    Wilcoxon signed-rank test (non-parametric)
    
    Args:
        scores1: Per-user scores from model 1
        scores2: Per-user scores from model 2
        alpha: Significance level
        
    Returns:
        Test results dictionary
    """
    diff = scores1 - scores2
    non_zero = diff != 0
    
    if non_zero.sum() < 10:
        warnings.warn("Too few non-zero differences for Wilcoxon test")
        return {
            'statistic': np.nan,
            'p_value': np.nan,
            'significant': False
        }
    
    stat, p_value = stats.wilcoxon(scores1[non_zero], scores2[non_zero])
    
    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant': p_value < alpha
    }


def friedman_test(all_scores: np.ndarray, 
                  alpha: float = 0.05) -> Dict[str, float]:
    """
    Friedman test for comparing multiple models
    
    Args:
        all_scores: Array of shape [num_users, num_models]
        alpha: Significance level
        
    Returns:
        Test results dictionary
    """
    stat, p_value = stats.friedmanchisquare(*all_scores.T)
    
    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant': p_value < alpha
    }


def nemenyi_test(all_scores: np.ndarray, 
                 model_names: List[str],
                 alpha: float = 0.05) -> Dict[str, Any]:
    """
    Nemenyi post-hoc test after Friedman
    
    Args:
        all_scores: Array of shape [num_users, num_models]
        model_names: Names of models
        alpha: Significance level
        
    Returns:
        Test results including critical difference
    """
    num_users, num_models = all_scores.shape
    
    # Compute ranks (higher is better, so negate)
    ranks = np.zeros_like(all_scores)
    for i in range(num_users):
        ranks[i] = stats.rankdata(-all_scores[i])
    
    avg_ranks = ranks.mean(axis=0)
    
    # Critical values for Nemenyi test
    q_alpha = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
        10: 3.164, 11: 3.219, 12: 3.268
    }
    
    q = q_alpha.get(num_models, 3.3)  # Default for larger
    cd = q * np.sqrt(num_models * (num_models + 1) / (6 * num_users))
    
    # Pairwise comparisons
    pairwise = {}
    for i in range(num_models):
        for j in range(i + 1, num_models):
            rank_diff = abs(avg_ranks[i] - avg_ranks[j])
            pairwise[f"{model_names[i]} vs {model_names[j]}"] = {
                'rank_diff': float(rank_diff),
                'significant': rank_diff > cd
            }
    
    return {
        'average_ranks': {name: float(rank) for name, rank in zip(model_names, avg_ranks)},
        'critical_difference': float(cd),
        'pairwise': pairwise
    }


def bonferroni_correction(p_values: List[float], 
                          alpha: float = 0.05) -> List[bool]:
    """Apply Bonferroni correction for multiple comparisons"""
    corrected_alpha = alpha / len(p_values)
    return [p < corrected_alpha for p in p_values]


def holm_bonferroni(p_values: List[float], 
                    alpha: float = 0.05) -> List[bool]:
    """Apply Holm-Bonferroni step-down procedure"""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    
    significant = np.zeros(n, dtype=bool)
    
    for i, (idx, p) in enumerate(zip(sorted_indices, sorted_p)):
        threshold = alpha / (n - i)
        if p < threshold:
            significant[idx] = True
        else:
            break
    
    return significant.tolist()


def benjamini_hochberg(p_values: List[float], 
                       alpha: float = 0.05) -> List[bool]:
    """Apply Benjamini-Hochberg FDR correction"""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    
    thresholds = [(i + 1) / n * alpha for i in range(n)]
    below = sorted_p <= thresholds
    
    if not below.any():
        return [False] * n
    
    max_idx = np.max(np.where(below)[0])
    
    significant = np.zeros(n, dtype=bool)
    significant[sorted_indices[:max_idx + 1]] = True
    
    return significant.tolist()


def bootstrap_ci(scores: np.ndarray, 
                 confidence: float = 0.95,
                 n_bootstrap: int = 1000) -> Tuple[float, float]:
    """
    Bootstrap confidence interval for mean
    
    Returns:
        (lower_bound, upper_bound)
    """
    bootstrap_means = []
    n = len(scores)
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=n, replace=True)
        bootstrap_means.append(sample.mean())
    
    lower_percentile = (1 - confidence) / 2 * 100
    upper_percentile = (1 + confidence) / 2 * 100
    
    return (
        float(np.percentile(bootstrap_means, lower_percentile)),
        float(np.percentile(bootstrap_means, upper_percentile))
    )


class StatisticalAnalyzer:
    """Comprehensive statistical analysis for experiments"""
    
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.results = {}
    
    def compare_models(self, 
                       model_scores: Dict[str, np.ndarray],
                       baseline: Optional[str] = None) -> Dict[str, Any]:
        """
        Compare multiple models statistically
        
        Args:
            model_scores: Dictionary of model_name -> per-user scores
            baseline: Name of baseline model for pairwise comparison
            
        Returns:
            Comprehensive comparison results
        """
        model_names = list(model_scores.keys())
        n_models = len(model_names)
        
        if n_models < 2:
            raise ValueError("Need at least 2 models to compare")
        
        # Stack scores
        scores_matrix = np.column_stack([
            model_scores[name] for name in model_names
        ])
        
        results = {
            'models': model_names,
            'summary': {}
        }
        
        # Summary statistics
        for name in model_names:
            scores = model_scores[name]
            ci_low, ci_high = bootstrap_ci(scores)
            
            results['summary'][name] = {
                'mean': float(scores.mean()),
                'std': float(scores.std()),
                'ci_95': (ci_low, ci_high)
            }
        
        # Friedman test
        results['friedman'] = friedman_test(scores_matrix, self.alpha)
        
        # Post-hoc tests if Friedman is significant
        if results['friedman']['significant']:
            results['nemenyi'] = nemenyi_test(
                scores_matrix, model_names, self.alpha
            )
        
        # Pairwise comparisons with baseline
        if baseline and baseline in model_scores:
            baseline_scores = model_scores[baseline]
            results['pairwise_vs_baseline'] = {}
            
            for name in model_names:
                if name != baseline:
                    results['pairwise_vs_baseline'][name] = {
                        'ttest': paired_ttest(
                            model_scores[name], baseline_scores, self.alpha
                        ),
                        'wilcoxon': wilcoxon_test(
                            model_scores[name], baseline_scores, self.alpha
                        )
                    }
        
        return results
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate text report from results"""
        lines = []
        lines.append("="*60)
        lines.append("STATISTICAL ANALYSIS REPORT")
        lines.append("="*60)
        
        # Summary
        lines.append("\n## Summary Statistics")
        for model, stats in results['summary'].items():
            lines.append(f"\n{model}:")
            lines.append(f"  Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
            lines.append(f"  95% CI: [{stats['ci_95'][0]:.4f}, {stats['ci_95'][1]:.4f}]")
        
        # Friedman
        lines.append("\n## Friedman Test")
        f = results['friedman']
        lines.append(f"  χ² = {f['statistic']:.4f}, p = {f['p_value']:.4e}")
        lines.append(f"  Significant: {f['significant']}")
        
        # Nemenyi
        if 'nemenyi' in results:
            lines.append("\n## Nemenyi Post-hoc Test")
            n = results['nemenyi']
            lines.append(f"  Critical Difference: {n['critical_difference']:.4f}")
            lines.append("\n  Average Ranks:")
            for model, rank in sorted(n['average_ranks'].items(), key=lambda x: x[1]):
                lines.append(f"    {model}: {rank:.2f}")
        
        return "\n".join(lines)