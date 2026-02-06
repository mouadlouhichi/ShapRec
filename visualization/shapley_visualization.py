"""
Re-export and light wrappers around the detailed ShapleyVisualizer in utils.
"""

from pathlib import Path
from typing import Dict, List

from utils.shapley_visualization import ShapleyVisualizer


def generate_shapley_panels(output_dir: str = "paper/figures/shapley"):
    viz = ShapleyVisualizer(output_dir=output_dir)

    # Small demo data
    shapley_values = {
        "User-Item Similarity": 0.12,
        "Popularity": -0.05,
        "Recency": 0.08,
        "Category Match": 0.07,
    }
    viz.plot_feature_importance(shapley_values, filename="feature_importance.pdf")
    viz.plot_force_plot(base_value=0.5, shapley_values=shapley_values,
                        prediction=0.68, filename="force_plot.pdf")
    return output_dir


__all__ = ["ShapleyVisualizer", "generate_shapley_panels"]
