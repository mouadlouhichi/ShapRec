"""
Shapley Value Visualization Module
Creates publication-quality Shapley explanation visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import networkx as nx

# Publication settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

# Custom colormaps
RED_GREEN_CMAP = LinearSegmentedColormap.from_list(
    'red_green', ['#E74C3C', '#FFFFFF', '#2ECC71']
)


class ShapleyVisualizer:
    """
    Comprehensive Shapley value visualization for paper
    """
    
    def __init__(self, output_dir: str = 'paper/figures/shapley'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.SINGLE_COL = 3.5
        self.DOUBLE_COL = 7.0
    
    def plot_feature_importance(self, shapley_values: Dict[str, float],
                                 title: str = 'Feature Contributions',
                                 top_k: int = 15,
                                 filename: str = 'feature_importance.pdf'):
        """
        Create waterfall-style feature importance plot
        """
        # Sort by absolute value
        sorted_items = sorted(shapley_values.items(), 
                             key=lambda x: abs(x[1]), reverse=True)[:top_k]
        
        # Reverse for plotting (most important at top)
        sorted_items = sorted_items[::-1]
        
        features = [item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL * 1.5, self.SINGLE_COL * 1.2))
        
        # Create horizontal bars
        colors = ['#2ECC71' if v > 0 else '#E74C3C' for v in values]
        
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, values, color=colors, edgecolor='black', 
                      linewidth=0.5, height=0.7)
        
        # Add value labels
        for bar, val in zip(bars, values):
            x_pos = bar.get_width()
            offset = 0.01 if val >= 0 else -0.01
            ha = 'left' if val >= 0 else 'right'
            ax.text(x_pos + offset, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}', ha=ha, va='center', fontsize=8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.set_xlabel('Shapley Value')
        ax.set_title(title)
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.grid(axis='x', alpha=0.3)
        
        # Add legend
        pos_patch = patches.Patch(color='#2ECC71', label='Positive')
        neg_patch = patches.Patch(color='#E74C3C', label='Negative')
        ax.legend(handles=[pos_patch, neg_patch], loc='lower right')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_force_plot(self, base_value: float,
                        shapley_values: Dict[str, float],
                        prediction: float,
                        top_k: int = 10,
                        filename: str = 'force_plot.pdf'):
        """
        Create SHAP-style force plot
        """
        # Sort and select top features
        sorted_items = sorted(shapley_values.items(), 
                             key=lambda x: abs(x[1]), reverse=True)[:top_k]
        
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL, self.SINGLE_COL * 0.6))
        
        # Calculate cumulative positions
        pos_features = [(f, v) for f, v in sorted_items if v > 0]
        neg_features = [(f, v) for f, v in sorted_items if v < 0]
        
        # Sort by value
        pos_features.sort(key=lambda x: x[1], reverse=True)
        neg_features.sort(key=lambda x: x[1])
        
        # Draw arrows
        current = base_value
        arrow_height = 0.3
        
        # Base value indicator
        ax.axvline(x=base_value, color='gray', linestyle='--', alpha=0.5)
        ax.text(base_value, 0.9, f'Base: {base_value:.3f}', 
               ha='center', va='bottom', fontsize=8)
        
        # Positive contributions (push right)
        y_start = 0.5
        for feature, value in pos_features:
            ax.arrow(current, y_start, value, 0, 
                    head_width=0.1, head_length=abs(value)*0.1,
                    fc='#2ECC71', ec='#27AE60', linewidth=1)
            
            # Label
            ax.text(current + value/2, y_start + 0.15, 
                   f'{feature}\n+{value:.3f}', ha='center', va='bottom', fontsize=7)
            current += value
        
        # Negative contributions (push left)
        for feature, value in neg_features:
            ax.arrow(current, y_start, value, 0,
                    head_width=0.1, head_length=abs(value)*0.1,
                    fc='#E74C3C', ec='#C0392B', linewidth=1)
            
            # Label
            ax.text(current + value/2, y_start - 0.15,
                   f'{feature}\n{value:.3f}', ha='center', va='top', fontsize=7)
            current += value
        
        # Final prediction indicator
        ax.axvline(x=prediction, color='blue', linewidth=2)
        ax.text(prediction, 0.9, f'Pred: {prediction:.3f}',
               ha='center', va='bottom', fontsize=8, color='blue')
        
        ax.set_xlim(min(base_value, prediction) - 0.2, 
                   max(base_value, prediction) + 0.2)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Score')
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_feature_interaction_heatmap(self, interaction_matrix: np.ndarray,
                                          feature_names: List[str],
                                          filename: str = 'feature_interactions.pdf'):
        """
        Create feature interaction heatmap
        """
        fig, ax = plt.subplots(figsize=(self.SINGLE_COL * 1.5, self.SINGLE_COL * 1.5))
        
        # Symmetric colormap
        vmax = np.abs(interaction_matrix).max()
        
        im = ax.imshow(interaction_matrix, cmap=RED_GREEN_CMAP, 
                       vmin=-vmax, vmax=vmax)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Interaction Effect')
        
        # Labels
        ax.set_xticks(np.arange(len(feature_names)))
        ax.set_yticks(np.arange(len(feature_names)))
        ax.set_xticklabels(feature_names, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(feature_names, fontsize=8)
        
        # Add values in cells
        for i in range(len(feature_names)):
            for j in range(len(feature_names)):
                val = interaction_matrix[i, j]
                color = 'white' if abs(val) > vmax * 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                       fontsize=6, color=color)
        
        ax.set_title('Feature Interactions')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_user_contribution_graph(self, user_shapley: Dict[int, float],
                                       user_names: Optional[Dict[int, str]] = None,
                                       top_k: int = 20,
                                       filename: str = 'user_contributions.pdf'):
        """
        Create graph visualization of user contributions
        """
        # Select top users
        sorted_users = sorted(user_shapley.items(), 
                             key=lambda x: abs(x[1]), reverse=True)[:top_k]
        
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL, self.DOUBLE_COL * 0.6))
        
        # Create graph
        G = nx.Graph()
        
        # Add central node (target user)
        G.add_node('Target', type='target')
        
        # Add contributing users
        for user_id, value in sorted_users:
            name = user_names.get(user_id, f'U{user_id}') if user_names else f'U{user_id}'
            G.add_node(name, type='contributor', value=value)
            G.add_edge('Target', name, weight=abs(value))
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Draw nodes
        target_node = [n for n in G.nodes() if G.nodes[n].get('type') == 'target']
        contrib_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'contributor']
        
        # Color by contribution value
        values = [G.nodes[n].get('value', 0) for n in contrib_nodes]
        vmax = max(abs(min(values)), abs(max(values)))
        
        norm = Normalize(vmin=-vmax, vmax=vmax)
        colors = [RED_GREEN_CMAP(norm(v)) for v in values]
        
        # Draw target node
        nx.draw_networkx_nodes(G, pos, nodelist=target_node, 
                               node_color='gold', node_size=500, ax=ax)
        
        # Draw contributor nodes
        nx.draw_networkx_nodes(G, pos, nodelist=contrib_nodes,
                               node_color=colors, node_size=300, ax=ax)
        
        # Draw edges with width proportional to contribution
        edge_widths = [G.edges[e]['weight'] * 10 for e in G.edges()]
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, ax=ax)
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=7, ax=ax)
        
        # Add colorbar
        sm = ScalarMappable(cmap=RED_GREEN_CMAP, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.02)
        cbar.set_label('Shapley Value')
        
        ax.set_title('User Contribution Network')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_item_decomposition(self, item_scores: Dict[int, float],
                                 item_shapley: Dict[int, Dict[str, float]],
                                 item_names: Optional[Dict[int, str]] = None,
                                 top_k: int = 5,
                                 filename: str = 'item_decomposition.pdf'):
        """
        Create stacked bar chart showing score decomposition for items
        """
        # Select top items
        sorted_items = sorted(item_scores.items(), 
                             key=lambda x: x[1], reverse=True)[:top_k]
        
        item_ids = [item[0] for item in sorted_items]
        
        # Get all feature names
        all_features = set()
        for item_id in item_ids:
            if item_id in item_shapley:
                all_features.update(item_shapley[item_id].keys())
        all_features = sorted(all_features)
        
        # Prepare data
        feature_data = {f: [] for f in all_features}
        
        for item_id in item_ids:
            shapley = item_shapley.get(item_id, {})
            for feature in all_features:
                feature_data[feature].append(shapley.get(feature, 0))
        
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL, self.SINGLE_COL))
        
        # Create stacked bar chart
        x = np.arange(len(item_ids))
        bar_width = 0.6
        
        # Separate positive and negative contributions
        bottom_pos = np.zeros(len(item_ids))
        bottom_neg = np.zeros(len(item_ids))
        
        colors = plt.cm.tab20(np.linspace(0, 1, len(all_features)))
        
        for i, feature in enumerate(all_features):
            values = np.array(feature_data[feature])
            
            pos_mask = values >= 0
            neg_mask = values < 0
            
            if pos_mask.any():
                pos_vals = np.where(pos_mask, values, 0)
                ax.bar(x, pos_vals, bar_width, bottom=bottom_pos,
                      label=feature if i < 10 else '', color=colors[i], 
                      edgecolor='white', linewidth=0.5)
                bottom_pos += pos_vals
            
            if neg_mask.any():
                neg_vals = np.where(neg_mask, values, 0)
                ax.bar(x, neg_vals, bar_width, bottom=bottom_neg,
                      color=colors[i], edgecolor='white', linewidth=0.5)
                bottom_neg += neg_vals
        
        # Item labels
        item_labels = []
        for item_id in item_ids:
            if item_names and item_id in item_names:
                label = item_names[item_id][:15]
            else:
                label = f'Item {item_id}'
            item_labels.append(label)
        
        ax.set_xticks(x)
        ax.set_xticklabels(item_labels, rotation=45, ha='right')
        ax.set_ylabel('Score Contribution')
        ax.set_title('Score Decomposition by Feature')
        ax.legend(loc='upper right', fontsize=7, ncol=2)
        ax.axhline(y=0, color='black', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_shapley_distribution(self, all_shapley_values: List[Dict[str, float]],
                                   top_features: int = 10,
                                   filename: str = 'shapley_distribution.pdf'):
        """
        Create violin plot showing distribution of Shapley values
        """
        # Aggregate values by feature
        feature_values = {}
        
        for shapley in all_shapley_values:
            for feature, value in shapley.items():
                if feature not in feature_values:
                    feature_values[feature] = []
                feature_values[feature].append(value)
        
        # Select features with highest variance
        feature_vars = {f: np.var(v) for f, v in feature_values.items()}
        top_features_list = sorted(feature_vars.items(), 
                                   key=lambda x: x[1], reverse=True)[:top_features]
        selected_features = [f[0] for f in top_features_list]
        
        # Prepare data for plotting
        plot_data = []
        for feature in selected_features:
            for value in feature_values[feature]:
                plot_data.append({'Feature': feature, 'Shapley Value': value})
        
        df = pd.DataFrame(plot_data)
        
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL, self.SINGLE_COL * 1.2))
        
        # Create violin plot
        parts = ax.violinplot([feature_values[f] for f in selected_features],
                              positions=range(len(selected_features)),
                              showmeans=True, showmedians=True)
        
        # Color violins
        for i, pc in enumerate(parts['bodies']):
            mean_val = np.mean(feature_values[selected_features[i]])
            color = '#2ECC71' if mean_val > 0 else '#E74C3C'
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        ax.set_xticks(range(len(selected_features)))
        ax.set_xticklabels(selected_features, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Shapley Value')
        ax.set_title('Shapley Value Distribution by Feature')
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_temporal_shapley(self, temporal_shapley: Dict[str, List[float]],
                               time_labels: List[str],
                               filename: str = 'temporal_shapley.pdf'):
        """
        Create temporal evolution of Shapley values
        """
        fig, ax = plt.subplots(figsize=(self.DOUBLE_COL, self.SINGLE_COL))
        
        features = list(temporal_shapley.keys())
        colors = plt.cm.tab10(np.linspace(0, 1, len(features)))
        
        x = np.arange(len(time_labels))
        
        for i, feature in enumerate(features):
            values = temporal_shapley[feature]
            ax.plot(x, values, marker='o', label=feature, 
                   color=colors[i], linewidth=2, markersize=6)
        
        ax.set_xticks(x)
        ax.set_xticklabels(time_labels)
        ax.set_xlabel('Time Period')
        ax.set_ylabel('Shapley Value')
        ax.set_title('Feature Importance Over Time')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def plot_fairness_shapley(self, provider_shapley: Dict[int, float],
                               provider_exposure: Dict[int, float],
                               provider_names: Optional[Dict[int, str]] = None,
                               filename: str = 'fairness_shapley.pdf'):
        """
        Create fairness analysis visualization
        """
        fig, axes = plt.subplots(1, 2, figsize=(self.DOUBLE_COL, self.SINGLE_COL))
        
        # Get data
        providers = list(provider_shapley.keys())
        shapley = [provider_shapley[p] for p in providers]
        exposure = [provider_exposure.get(p, 0) for p in providers]
        
        names = []
        for p in providers:
            if provider_names and p in provider_names:
                names.append(provider_names[p][:10])
            else:
                names.append(f'P{p}')
        
        # Plot 1: Shapley vs Exposure scatter
        ax1 = axes[0]
        
        # Normalize for coloring
        norm_shapley = np.array(shapley) / (max(abs(s) for s in shapley) + 1e-8)
        colors = RED_GREEN_CMAP((norm_shapley + 1) / 2)
        
        ax1.scatter(shapley, exposure, c=colors, s=100, edgecolors='black', linewidth=0.5)
        
        # Add diagonal line (fair allocation)
        min_val = min(min(shapley), min(exposure))
        max_val = max(max(shapley), max(exposure))
        ax1.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Fair Line')
        
        # Add labels
        for i, name in enumerate(names):
            ax1.annotate(name, (shapley[i], exposure[i]), fontsize=7,
                        xytext=(5, 5), textcoords='offset points')
        
        ax1.set_xlabel('Shapley Value (Contribution)')
        ax1.set_ylabel('Actual Exposure')
        ax1.set_title('Contribution vs Exposure')
        ax1.legend()
        
        # Plot 2: Gap analysis
        ax2 = axes[1]
        
        gaps = np.array(exposure) - np.array(shapley)
        sorted_idx = np.argsort(gaps)
        
        colors = ['#2ECC71' if g >= 0 else '#E74C3C' for g in gaps[sorted_idx]]
        
        y_pos = np.arange(len(providers))
        ax2.barh(y_pos, gaps[sorted_idx], color=colors, 
                edgecolor='black', linewidth=0.5)
        
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([names[i] for i in sorted_idx], fontsize=8)
        ax2.set_xlabel('Exposure - Contribution')
        ax2.set_title('Fairness Gap')
        ax2.axvline(x=0, color='black', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)
    
    def create_case_study_figure(self, user_id: int,
                                  item_id: int,
                                  item_name: str,
                                  shapley_values: Dict[str, float],
                                  score: float,
                                  user_history: List[str],
                                  filename: str = 'case_study.pdf'):
        """
        Create comprehensive case study figure
        """
        fig = plt.figure(figsize=(self.DOUBLE_COL, self.DOUBLE_COL * 0.8))
        
        # Create grid
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.5, 1],
                             hspace=0.3, wspace=0.3)
        
        # Feature importance (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        
        sorted_items = sorted(shapley_values.items(), 
                             key=lambda x: abs(x[1]), reverse=True)[:10]
        sorted_items = sorted_items[::-1]
        
        features = [item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        colors = ['#2ECC71' if v > 0 else '#E74C3C' for v in values]
        
        ax1.barh(range(len(features)), values, color=colors, 
                edgecolor='black', linewidth=0.5)
        ax1.set_yticks(range(len(features)))
        ax1.set_yticklabels(features, fontsize=8)
        ax1.set_xlabel('Shapley Value')
        ax1.set_title(f'Why "{item_name}"?', fontsize=10)
        ax1.axvline(x=0, color='black', linewidth=0.5)
        
        # User history (top right)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.text(0.5, 0.95, f'User {user_id} History', ha='center', 
                va='top', fontsize=10, fontweight='bold', transform=ax2.transAxes)
        
        history_text = '\n'.join([f'• {item}' for item in user_history[:8]])
        ax2.text(0.1, 0.8, history_text, ha='left', va='top', 
                fontsize=8, transform=ax2.transAxes)
        ax2.axis('off')
        
        # Score breakdown (bottom)
        ax3 = fig.add_subplot(gs[1, :])
        
        # Cumulative contribution chart
        base_value = 0.5  # Assume base
        
        sorted_by_value = sorted(shapley_values.items(), key=lambda x: x[1], reverse=True)
        
        cumsum = [base_value]
        labels = ['Base']
        
        for feature, value in sorted_by_value[:8]:
            cumsum.append(cumsum[-1] + value)
            labels.append(feature)
        
        cumsum.append(score)
        labels.append('Final')
        
        x = range(len(cumsum))
        colors = ['gray'] + ['#2ECC71' if cumsum[i] > cumsum[i-1] else '#E74C3C' 
                            for i in range(1, len(cumsum)-1)] + ['blue']
        
        for i in range(1, len(cumsum)):
            ax3.fill_between([i-1, i], [cumsum[i-1], cumsum[i-1]], 
                            [cumsum[i-1], cumsum[i]], 
                            color=colors[i], alpha=0.3)
            ax3.plot([i-1, i], [cumsum[i-1], cumsum[i]], 
                    color=colors[i], linewidth=2)
        
        ax3.scatter(x, cumsum, c=colors, s=80, zorder=5, edgecolors='black')
        
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax3.set_ylabel('Score')
        ax3.set_title('Score Decomposition Path')
        ax3.grid(axis='y', alpha=0.3)
        
        # Add final score annotation
        ax3.annotate(f'Score: {score:.3f}', xy=(len(cumsum)-1, score),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='blue'))
        
        plt.suptitle(f'Recommendation Explanation: Item {item_id}', 
                    fontsize=12, fontweight='bold')
        
        plt.savefig(self.output_dir / filename)
        plt.close()
        
        return str(self.output_dir / filename)


def generate_all_visualizations(results_dir: str, output_dir: str):
    """
    Generate all visualizations from experiment results
    """
    paper_viz = PaperVisualizer(output_dir=output_dir)
    shapley_viz = ShapleyVisualizer(output_dir=f"{output_dir}/shapley")
    
    results_path = Path(results_dir)
    
    # Load results
    # ... (load from JSON files)
    
    print(f"Generated all visualizations in {output_dir}")


if __name__ == "__main__":
    # Example usage
    viz = ShapleyVisualizer()
    
    # Example data
    shapley_values = {
        'User-Item Similarity': 0.15,
        'Genre Match': 0.12,
        'Popularity': -0.05,
        'Recency': 0.08,
        'Price Range': -0.03,
        'Brand Affinity': 0.10,
        'Category': 0.06,
        'Rating History': 0.09
    }
    
    viz.plot_feature_importance(shapley_values, filename='example_importance.pdf')
    print("Generated example visualization")