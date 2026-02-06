"""
Comprehensive Visualization Module for Q1 Paper
Generates publication-quality figures
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json

# Set publication-quality defaults
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

# Color palettes for consistency
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#C73E1D',
    'neutral': '#6B717E',
    'shapleyrec': '#E94560',
    'baseline': '#0F3460',
}

MODEL_COLORS = {
    'Pop': '#808080',
    'ItemKNN': '#A9A9A9',
    'UserKNN': '#C0C0C0',
    'BPR-MF': '#4169E1',
    'SVD++': '#6495ED',
    'GMF': '#32CD32',
    'MLP': '#3CB371',
    'NeuMF': '#228B22',
    'VAE-CF': '#9370DB',
    'AutoRec': '#BA55D3',
    'NGCF': '#FF6347',
    'LightGCN': '#FF4500',
    'GCCF': '#DC143C',
    'GRU4Rec': '#FFD700',
    'Caser': '#FFA500',
    'SASRec': '#FF8C00',
    'BERT4Rec': '#FF7F50',
    'ShapleyRec': '#E94560',
}


class PaperVisualizer:
    """
    Generate publication-quality visualizations for Q1 paper
    """
    
    def __init__(self, output_dir: str = 'paper/figures'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Figure sizes (in inches) - IEEE format
        self.SINGLE_COL_WIDTH = 3.5
        self.DOUBLE_COL_WIDTH = 7.0
        self.ASPECT_RATIO = 0.75
    
    def plot_main_results(self, results: Dict[str, Dict[str, float]],
                          models: List[str],
                          metrics: List[str] = ['ndcg@10', 'recall@10', 'hit_rate@10'],
                          filename: str = 'main_results.pdf'):
        """
        Create main results comparison bar chart
        """
        fig, axes = plt.subplots(1, len(metrics), 
                                  figsize=(self.DOUBLE_COL_WIDTH, 
                                          self.DOUBLE_COL_WIDTH * 0.35))
        
        x = np.arange(len(models))
        bar_width = 0.7
        
        for ax_idx, metric in enumerate(metrics):
            ax = axes[ax_idx]
            
            values = [results[model].get(metric, 0) for model in models]
            stds = [results[model].get(f"{metric}_std", 0) for model in models]
            
            colors = [MODEL_COLORS.get(m, COLORS['neutral']) for m in models]
            
            bars = ax.bar(x, values, bar_width, yerr=stds, 
                         color=colors, edgecolor='black', linewidth=0.5,
                         capsize=2, error_kw={'linewidth': 0.5})
            
            # Highlight best
            best_idx = np.argmax(values)
            bars[best_idx].set_edgecolor(COLORS['shapleyrec'])
            bars[best_idx].set_linewidth(2)
            
            ax.set_xlabel('')
            ax.set_ylabel(metric.upper().replace('@', '@'))
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylim(0, max(values) * 1.15)
            
            # Add value labels on bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=7)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_performance_comparison(self, results: Dict[str, Dict[str, Dict[str, float]]],
                                     datasets: List[str],
                                     models: List[str],
                                     metric: str = 'ndcg@10',
                                     filename: str = 'performance_comparison.pdf'):
        """
        Create grouped bar chart comparing models across datasets
        """
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL_WIDTH, 
                                        self.DOUBLE_COL_WIDTH * 0.5))
        
        n_models = len(models)
        n_datasets = len(datasets)
        bar_width = 0.8 / n_models
        
        for i, model in enumerate(models):
            offsets = np.arange(n_datasets) + (i - n_models/2 + 0.5) * bar_width
            
            values = [results[dataset][model].get(metric, 0) for dataset in datasets]
            stds = [results[dataset][model].get(f"{metric}_std", 0) for dataset in datasets]
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            
            ax.bar(offsets, values, bar_width, label=model,
                  color=color, edgecolor='white', linewidth=0.5,
                  yerr=stds, capsize=2, error_kw={'linewidth': 0.5})
        
        ax.set_xlabel('Dataset')
        ax.set_ylabel(metric.upper().replace('@', '@'))
        ax.set_xticks(np.arange(n_datasets))
        ax.set_xticklabels([d.replace('_', '-').title() for d in datasets])
        ax.legend(loc='upper right', ncol=3, framealpha=0.9)
        ax.set_ylim(0, None)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_ablation_study(self, results: Dict[str, Dict[str, float]],
                            variants: List[str],
                            metric: str = 'ndcg@10',
                            filename: str = 'ablation_study.pdf'):
        """
        Create ablation study visualization
        """
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL_WIDTH * 1.5, 
                                        self.SINGLE_COL_WIDTH))
        
        values = [results[v].get(metric, 0) for v in variants]
        stds = [results[v].get(f"{metric}_std", 0) for v in variants]
        
        # Create gradient colors
        colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(variants)))
        colors[-1] = plt.cm.Reds(0.7)  # Highlight full model
        
        x = np.arange(len(variants))
        bars = ax.barh(x, values, xerr=stds, color=colors, 
                      edgecolor='black', linewidth=0.5, capsize=3)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', ha='left', va='center', fontsize=8)
        
        # Clean up variant names
        clean_names = []
        for v in variants:
            name = v.replace('base', 'Base').replace('+', ' + ')
            name = name.replace('attention', 'Attn').replace('shapley', 'Shap')
            name = name.replace('fairness', 'Fair').replace('full', 'Full Model')
            clean_names.append(name)
        
        ax.set_yticks(x)
        ax.set_yticklabels(clean_names)
        ax.set_xlabel(metric.upper().replace('@', '@'))
        ax.set_xlim(0, max(values) * 1.15)
        
        # Add arrows showing improvement
        for i in range(1, len(values)):
            improvement = values[i] - values[0]
            if improvement > 0:
                ax.annotate('', xy=(values[i], i), xytext=(values[0], i),
                           arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_hyperparameter_sensitivity(self, results: Dict[str, List[Tuple[float, float]]],
                                         param_name: str,
                                         param_values: List[float],
                                         filename: str = 'hyperparameter_sensitivity.pdf'):
        """
        Create hyperparameter sensitivity plot
        """
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL_WIDTH * 1.2, 
                                        self.SINGLE_COL_WIDTH))
        
        for metric, data in results.items():
            values = [d[0] for d in data]
            stds = [d[1] for d in data]
            
            ax.plot(param_values, values, marker='o', label=metric.upper(), 
                   linewidth=2, markersize=6)
            ax.fill_between(param_values, 
                           np.array(values) - np.array(stds),
                           np.array(values) + np.array(stds),
                           alpha=0.2)
        
        ax.set_xlabel(param_name)
        ax.set_ylabel('Performance')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        # Mark optimal value
        best_idx = np.argmax([d[0] for d in list(results.values())[0]])
        ax.axvline(x=param_values[best_idx], color='red', linestyle='--', 
                  alpha=0.5, label='Optimal')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_cold_start(self, results: Dict[str, Dict[str, float]],
                        models: List[str],
                        thresholds: List[int],
                        filename: str = 'cold_start.pdf'):
        """
        Create cold-start analysis visualization
        """
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL_WIDTH * 1.5, 
                                        self.SINGLE_COL_WIDTH))
        
        for model in models:
            values = []
            for t in thresholds:
                key = f"threshold_{t}_ndcg@10"
                values.append(results[model].get(key, 0))
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            linestyle = '-' if model == 'ShapleyRec' else '--'
            linewidth = 2.5 if model == 'ShapleyRec' else 1.5
            
            ax.plot(thresholds, values, marker='o', label=model,
                   color=color, linestyle=linestyle, linewidth=linewidth)
        
        ax.set_xlabel('Number of Interactions (≤)')
        ax.set_ylabel('NDCG@10')
        ax.set_xticks(thresholds)
        ax.legend(loc='lower right', ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_temporal_analysis(self, results: Dict[str, Dict[str, float]],
                               models: List[str],
                               num_periods: int = 5,
                               filename: str = 'temporal_analysis.pdf'):
        """
        Create temporal drift visualization
        """
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL_WIDTH * 1.5, 
                                        self.SINGLE_COL_WIDTH))
        
        periods = list(range(1, num_periods))
        
        for model in models:
            values = []
            for p in periods:
                key = f"split_{p}_ndcg@10"
                values.append(results[model].get(key, 0))
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            linestyle = '-' if model == 'ShapleyRec' else '--'
            linewidth = 2.5 if model == 'ShapleyRec' else 1.5
            
            ax.plot(periods, values, marker='s', label=model,
                   color=color, linestyle=linestyle, linewidth=linewidth)
        
        ax.set_xlabel('Time Period')
        ax.set_ylabel('NDCG@10')
        ax.set_xticks(periods)
        ax.set_xticklabels([f'T{p}' for p in periods])
        ax.legend(loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_efficiency_comparison(self, results: Dict[str, Dict[str, float]],
                                    models: List[str],
                                    filename: str = 'efficiency.pdf'):
        """
        Create efficiency comparison (accuracy vs time/memory)
        """
        fig, axes = plt.subplots(1, 2, figsize=(self.DOUBLE_COL_WIDTH, 
                                                self.DOUBLE_COL_WIDTH * 0.4))
        
        # Accuracy vs Training Time
        ax1 = axes[0]
        for model in models:
            accuracy = results[model].get('ndcg@10', 0)
            train_time = results[model].get('training_time', 0)
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            size = 200 if model == 'ShapleyRec' else 100
            marker = '*' if model == 'ShapleyRec' else 'o'
            
            ax1.scatter(train_time, accuracy, s=size, c=[color], 
                       marker=marker, label=model, edgecolors='black', linewidth=0.5)
        
        ax1.set_xlabel('Training Time (s)')
        ax1.set_ylabel('NDCG@10')
        ax1.legend(loc='lower right', fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.3)
        
        # Accuracy vs Model Size
        ax2 = axes[1]
        for model in models:
            accuracy = results[model].get('ndcg@10', 0)
            model_size = results[model].get('model_size', 0) / 1e6  # Convert to millions
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            size = 200 if model == 'ShapleyRec' else 100
            marker = '*' if model == 'ShapleyRec' else 'o'
            
            ax2.scatter(model_size, accuracy, s=size, c=[color],
                       marker=marker, label=model, edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel('Model Size (M parameters)')
        ax2.set_ylabel('NDCG@10')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_fairness_accuracy_tradeoff(self, results: List[Dict[str, float]],
                                         lambda_values: List[float],
                                         filename: str = 'fairness_tradeoff.pdf'):
        """
        Create fairness-accuracy tradeoff curve
        """
        fig, ax1 = plt.subplots(figsize=(self.SINGLE_COL_WIDTH * 1.2, 
                                         self.SINGLE_COL_WIDTH))
        
        accuracy = [r.get('ndcg@10', 0) for r in results]
        fairness = [1 - r.get('gini', 0) for r in results]  # Convert to fairness
        
        color1 = COLORS['primary']
        color2 = COLORS['secondary']
        
        ax1.plot(lambda_values, accuracy, 'o-', color=color1, 
                label='Accuracy (NDCG@10)', linewidth=2, markersize=8)
        ax1.set_xlabel('Fairness Weight (λ)')
        ax1.set_ylabel('Accuracy', color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)
        
        ax2 = ax1.twinx()
        ax2.plot(lambda_values, fairness, 's--', color=color2,
                label='Fairness (1 - Gini)', linewidth=2, markersize=8)
        ax2.set_ylabel('Fairness', color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        # Find Pareto optimal point
        pareto_idx = self._find_pareto_optimal(accuracy, fairness)
        ax1.axvline(x=lambda_values[pareto_idx], color='gray', 
                   linestyle=':', alpha=0.7, label='Pareto Optimal')
        
        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def _find_pareto_optimal(self, accuracy: List[float], 
                              fairness: List[float]) -> int:
        """Find index of Pareto optimal point"""
        # Normalize both metrics
        acc_norm = (np.array(accuracy) - min(accuracy)) / (max(accuracy) - min(accuracy) + 1e-8)
        fair_norm = (np.array(fairness) - min(fairness)) / (max(fairness) - min(fairness) + 1e-8)
        
        # Find point with best combined score
        combined = acc_norm + fair_norm
        return int(np.argmax(combined))
    
    def plot_scalability(self, results: Dict[str, Dict[str, List[float]]],
                         models: List[str],
                         scale_factors: List[float],
                         filename: str = 'scalability.pdf'):
        """
        Create scalability analysis plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(self.DOUBLE_COL_WIDTH, 
                                                self.DOUBLE_COL_WIDTH * 0.4))
        
        # Training time scaling
        ax1 = axes[0]
        for model in models:
            times = [np.mean(results[model].get(f'scale_{s}', [0])) 
                    for s in scale_factors]
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            linestyle = '-' if model == 'ShapleyRec' else '--'
            
            ax1.plot(scale_factors, times, marker='o', label=model,
                    color=color, linestyle=linestyle, linewidth=1.5)
        
        ax1.set_xlabel('Data Scale')
        ax1.set_ylabel('Training Time (s)')
        ax1.legend(loc='upper left', fontsize=7)
        ax1.grid(True, alpha=0.3)
        
        # Memory scaling
        ax2 = axes[1]
        for model in models:
            memory = [np.mean(results[model].get(f'memory_scale_{s}', [0])) 
                     for s in scale_factors]
            
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            linestyle = '-' if model == 'ShapleyRec' else '--'
            
            ax2.plot(scale_factors, memory, marker='s', label=model,
                    color=color, linestyle=linestyle, linewidth=1.5)
        
        ax2.set_xlabel('Data Scale')
        ax2.set_ylabel('Peak Memory (GB)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_critical_difference(self, avg_ranks: Dict[str, float],
                                  critical_difference: float,
                                  filename: str = 'critical_difference.pdf'):
        """
        Create critical difference diagram (Nemenyi test visualization)
        """
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL_WIDTH, 
                                        self.DOUBLE_COL_WIDTH * 0.3))
        
        # Sort models by rank
        sorted_models = sorted(avg_ranks.items(), key=lambda x: x[1])
        
        n_models = len(sorted_models)
        y_positions = np.linspace(0.3, 0.7, n_models)
        
        # Draw axis
        min_rank = min(avg_ranks.values())
        max_rank = max(avg_ranks.values())
        
        ax.axhline(y=0.5, color='black', linewidth=0.5)
        ax.set_xlim(min_rank - 0.5, max_rank + 0.5)
        ax.set_ylim(0, 1)
        
        # Draw ranks
        for i, (model, rank) in enumerate(sorted_models):
            color = MODEL_COLORS.get(model, COLORS['neutral'])
            
            # Draw point and label
            y = y_positions[i]
            ax.scatter(rank, 0.5, s=100, c=[color], zorder=10, 
                      edgecolors='black', linewidth=0.5)
            
            # Draw line to label
            ax.plot([rank, rank], [0.5, y], color='gray', linewidth=0.5)
            
            # Add label
            if i < n_models // 2:
                ax.text(rank, y + 0.05, model, ha='center', va='bottom', fontsize=8)
            else:
                ax.text(rank, y - 0.05, model, ha='center', va='top', fontsize=8)
        
        # Draw critical difference bar
        cd_x = min_rank + 0.2
        cd_y = 0.15
        ax.plot([cd_x, cd_x + critical_difference], [cd_y, cd_y], 
               color='red', linewidth=2)
        ax.text(cd_x + critical_difference/2, cd_y - 0.05, 
               f'CD = {critical_difference:.2f}', ha='center', fontsize=8)
        
        # Draw significant difference connections
        for i, (model1, rank1) in enumerate(sorted_models):
            for j, (model2, rank2) in enumerate(sorted_models[i+1:], i+1):
                if abs(rank1 - rank2) < critical_difference:
                    # Draw connection (not significantly different)
                    ax.plot([rank1, rank2], [0.5, 0.5], 
                           color='green', linewidth=3, alpha=0.3)
        
        ax.set_xlabel('Average Rank')
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)