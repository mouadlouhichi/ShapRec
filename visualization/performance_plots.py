"""
Performance visualization for Q1 paper figures
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json


# Set publication-quality defaults
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.figsize': (8, 6),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3
})


class PerformancePlotter:
    """
    Generate publication-quality performance plots
    """
    
    def __init__(self, results_dir: str = 'results',
                 output_dir: str = 'paper/figures'):
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Color scheme for models
        self.model_colors = {
            'Pop': '#1f77b4',
            'ItemKNN': '#ff7f0e',
            'BPR-MF': '#2ca02c',
            'NCF': '#d62728',
            'NeuMF': '#9467bd',
            'LightGCN': '#8c564b',
            'SASRec': '#e377c2',
            'BERT4Rec': '#7f7f7f',
            'ShapleyRec': '#17becf'
        }
        
        # Marker styles
        self.model_markers = {
            'Pop': 'o',
            'ItemKNN': 's',
            'BPR-MF': '^',
            'NCF': 'D',
            'NeuMF': 'v',
            'LightGCN': 'p',
            'SASRec': 'h',
            'BERT4Rec': '*',
            'ShapleyRec': 'X'
        }
    
    def plot_baseline_comparison(self, results: Dict,
                                  metrics: List[str] = ['ndcg@10', 'recall@10'],
                                  datasets: List[str] = ['ml-1m', 'amazon-books'],
                                  save_name: str = 'baseline_comparison.pdf'):
        """
        Create bar plot comparing all baselines across datasets
        """
        
        n_datasets = len(datasets)
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(n_metrics, n_datasets, 
                                  figsize=(5 * n_datasets, 4 * n_metrics))
        
        if n_metrics == 1 and n_datasets == 1:
            axes = np.array([[axes]])
        elif n_metrics == 1:
            axes = axes.reshape(1, -1)
        elif n_datasets == 1:
            axes = axes.reshape(-1, 1)
        
        for i, metric in enumerate(metrics):
            for j, dataset in enumerate(datasets):
                ax = axes[i, j]
                
                # Extract data
                models = []
                means = []
                stds = []
                
                for model_name in self.model_colors.keys():
                    key = f"{model_name}_{metric}"
                    if dataset in results and key in results[dataset]:
                        data = results[dataset][key]
                        if isinstance(data, dict):
                            models.append(model_name)
                            means.append(data.get('mean', np.mean(data.get('values', [0]))))
                            stds.append(data.get('std', np.std(data.get('values', [0]))))
                        elif isinstance(data, list):
                            models.append(model_name)
                            means.append(np.mean(data))
                            stds.append(np.std(data))
                
                if not models:
                    continue
                
                # Create bar plot
                x = np.arange(len(models))
                colors = [self.model_colors.get(m, 'gray') for m in models]
                
                bars = ax.bar(x, means, yerr=stds, capsize=3,
                             color=colors, alpha=0.8, edgecolor='black')
                
                # Highlight best
                best_idx = np.argmax(means)
                bars[best_idx].set_edgecolor('red')
                bars[best_idx].set_linewidth(2)
                
                ax.set_xticks(x)
                ax.set_xticklabels(models, rotation=45, ha='right')
                ax.set_ylabel(metric.upper())
                ax.set_title(f'{dataset}')
                
                # Add value labels
                for bar, mean in zip(bars, means):
                    height = bar.get_height()
                    ax.annotate(f'{mean:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_metrics_radar(self, results: Dict,
                           models: List[str],
                           metrics: List[str] = ['ndcg@10', 'recall@10', 'hit_rate@10', 'mrr', 'coverage'],
                           dataset: str = 'ml-1m',
                           save_name: str = 'radar_chart.pdf'):
        """
        Create radar/spider chart comparing models across metrics
        """
        
        # Number of metrics
        N = len(metrics)
        
        # Compute angles
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        for model_name in models:
            values = []
            for metric in metrics:
                key = f"{model_name}_{metric}"
                if dataset in results and key in results[dataset]:
                    data = results[dataset][key]
                    if isinstance(data, dict):
                        values.append(data.get('mean', 0))
                    else:
                        values.append(np.mean(data))
                else:
                    values.append(0)
            
            # Normalize values to [0, 1]
            max_vals = [1.0] * len(values)  # You might want actual max values
            values_norm = [v / m if m > 0 else 0 for v, m in zip(values, max_vals)]
            values_norm += values_norm[:1]  # Complete the circle
            
            color = self.model_colors.get(model_name, 'gray')
            ax.plot(angles, values_norm, 'o-', linewidth=2, 
                   label=model_name, color=color)
            ax.fill(angles, values_norm, alpha=0.1, color=color)
        
        # Set labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.upper() for m in metrics])
        ax.set_ylim(0, 1)
        
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.title(f'Model Comparison on {dataset}', y=1.08)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_performance_vs_k(self, results: Dict,
                              models: List[str],
                              metric_base: str = 'ndcg',
                              k_values: List[int] = [5, 10, 20, 50],
                              dataset: str = 'ml-1m',
                              save_name: str = 'performance_vs_k.pdf'):
        """
        Plot performance vs. k (cutoff value)
        """
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for model_name in models:
            means = []
            stds = []
            
            for k in k_values:
                key = f"{model_name}_{metric_base}@{k}"
                if dataset in results and key in results[dataset]:
                    data = results[dataset][key]
                    if isinstance(data, dict):
                        means.append(data.get('mean', 0))
                        stds.append(data.get('std', 0))
                    else:
                        means.append(np.mean(data))
                        stds.append(np.std(data))
                else:
                    means.append(0)
                    stds.append(0)
            
            color = self.model_colors.get(model_name, 'gray')
            marker = self.model_markers.get(model_name, 'o')
            
            ax.errorbar(k_values, means, yerr=stds, 
                       label=model_name, color=color, marker=marker,
                       linewidth=2, markersize=8, capsize=3)
        
        ax.set_xlabel('k')
        ax.set_ylabel(f'{metric_base.upper()}@k')
        ax.set_title(f'Performance vs. k on {dataset}')
        ax.legend(loc='best', ncol=2)
        ax.set_xticks(k_values)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_training_curves(self, training_logs: Dict[str, List[float]],
                             save_name: str = 'training_curves.pdf'):
        """
        Plot training loss/metric curves
        """
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curves
        ax1 = axes[0]
        for model_name, losses in training_logs.get('losses', {}).items():
            color = self.model_colors.get(model_name, 'gray')
            ax1.plot(losses, label=model_name, color=color, linewidth=2)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Training Loss')
        ax1.set_title('Training Loss Curves')
        ax1.legend()
        
        # Validation metric curves
        ax2 = axes[1]
        for model_name, metrics in training_logs.get('val_metrics', {}).items():
            color = self.model_colors.get(model_name, 'gray')
            ax2.plot(metrics, label=model_name, color=color, linewidth=2)
        
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Validation NDCG@10')
        ax2.set_title('Validation Performance')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_cold_start_comparison(self, cold_start_results: Dict,
                                    models: List[str],
                                    save_name: str = 'cold_start_comparison.pdf'):
        """
        Plot cold-start performance comparison
        """
        
        scenarios = ['warm', 'cold_user', 'cold_item', 'cold_both']
        scenario_labels = ['Warm', 'Cold User', 'Cold Item', 'Cold Both']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(scenarios))
        width = 0.8 / len(models)
        
        for i, model_name in enumerate(models):
            means = []
            stds = []
            
            for scenario in scenarios:
                # Try to find the key
                found = False
                for key in cold_start_results.keys():
                    if scenario in key and model_name in str(cold_start_results[key]):
                        data = cold_start_results[key].get(model_name, {}).get('ndcg@10', {})
                        if isinstance(data, dict):
                            means.append(data.get('mean', 0))
                            stds.append(data.get('std', 0))
                            found = True
                            break
                
                if not found:
                    means.append(0)
                    stds.append(0)
            
            color = self.model_colors.get(model_name, 'gray')
            offset = (i - len(models) / 2 + 0.5) * width
            
            ax.bar(x + offset, means, width, yerr=stds, 
                  label=model_name, color=color, capsize=2)
        
        ax.set_xlabel('Scenario')
        ax.set_ylabel('NDCG@10')
        ax.set_title('Cold-Start Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels)
        ax.legend(loc='upper right', ncol=3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_temporal_performance(self, temporal_results: Dict,
                                   models: List[str],
                                   save_name: str = 'temporal_performance.pdf'):
        """
        Plot performance over time
        """
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for model_name in models:
            performances = []
            
            for split_idx in range(10):
                key = f"ml-1m_{model_name}_split{split_idx}"
                if key in temporal_results:
                    data = temporal_results[key].get('ndcg@10', {})
                    if isinstance(data, dict):
                        performances.append(data.get('mean', 0))
                    elif isinstance(data, list):
                        performances.append(np.mean(data))
            
            if performances:
                color = self.model_colors.get(model_name, 'gray')
                marker = self.model_markers.get(model_name, 'o')
                
                ax.plot(range(len(performances)), performances,
                       label=model_name, color=color, marker=marker,
                       linewidth=2, markersize=8)
        
        ax.set_xlabel('Time Split')
        ax.set_ylabel('NDCG@10')
        ax.set_title('Performance Over Time')
        ax.legend(loc='best')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig
    
    def plot_hyperparameter_sensitivity(self, sensitivity_results: Dict,
                                         param_name: str,
                                         param_values: List,
                                         save_name: str = 'hyperparameter_sensitivity.pdf'):
        """
        Plot hyperparameter sensitivity analysis
        """
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        means = []
        stds = []
        
        for val in param_values:
            key = f"{param_name}_{val}"
            if key in sensitivity_results:
                data = sensitivity_results[key]
                if isinstance(data, dict):
                    means.append(data.get('mean', 0))
                    stds.append(data.get('std', 0))
                elif isinstance(data, list):
                    means.append(np.mean(data))
                    stds.append(np.std(data))
            else:
                means.append(0)
                stds.append(0)
        
        ax.errorbar(param_values, means, yerr=stds,
                   marker='o', linewidth=2, markersize=10, capsize=5,
                   color=self.model_colors['ShapleyRec'])
        
        ax.set_xlabel(param_name.replace('_', ' ').title())
        ax.set_ylabel('NDCG@10')
        ax.set_title(f'Sensitivity to {param_name.replace("_", " ").title()}')
        
        # Mark optimal
        best_idx = np.argmax(means)
        ax.axvline(x=param_values[best_idx], color='red', linestyle='--', 
                  alpha=0.5, label=f'Optimal: {param_values[best_idx]}')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name)
        plt.close()
        
        return fig


def create_all_performance_figures(results_dir: str = 'results',
                                   output_dir: str = 'paper/figures'):
    """Generate all performance figures for paper"""
    
    plotter = PerformancePlotter(results_dir, output_dir)
    
    # Load results
    baseline_results = {}
    results_file = Path(results_dir) / 'baseline_comparison' / 'ml-1m_results.json'
    if results_file.exists():
        with open(results_file) as f:
            baseline_results['ml-1m'] = json.load(f)
    
    # Generate figures
    models = ['Pop', 'ItemKNN', 'BPR-MF', 'NCF', 'LightGCN', 'SASRec', 'ShapleyRec']
    
    if baseline_results:
        plotter.plot_baseline_comparison(baseline_results)
        plotter.plot_metrics_radar(baseline_results, models)
        plotter.plot_performance_vs_k(baseline_results, models)
    
    print(f"Figures saved to {output_dir}")


if __name__ == "__main__":
    create_all_performance_figures()