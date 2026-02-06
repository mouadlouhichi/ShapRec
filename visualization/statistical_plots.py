"""
Statistical visualization helpers (box/violin plots for multiple runs).
"""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_metric_boxplots(results: Dict[str, List[float]],
                         metric: str = "ndcg@10",
                         save_path: str = "paper/figures/metric_boxplot.pdf"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    labels = list(results.keys())
    data = [results[m] for m in labels]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, labels=labels, notch=True, patch_artist=True)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} across runs")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    demo = {"ModelA": np.random.rand(5).tolist(), "ModelB": np.random.rand(5).tolist()}
    print("Saved to", plot_metric_boxplots(demo))
