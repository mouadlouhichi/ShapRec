"""
Visualization helpers for fairness results.
"""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_exposure_distribution(provider_exposures: Dict[int, float],
                               save_path: str = "paper/figures/fairness_exposure.pdf"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    providers = list(provider_exposures.keys())
    exposures = [provider_exposures[p] for p in providers]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(providers, exposures, color="#4C72B0")
    ax.set_xlabel("Provider")
    ax.set_ylabel("Exposure share")
    ax.set_title("Provider Exposure Distribution")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_fairness_vs_accuracy(points: List[Dict[str, float]],
                              save_path: str = "paper/figures/fairness_tradeoff.pdf"):
    """
    points: list of dicts with keys 'model', 'ndcg', 'gini'
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for p in points:
        ax.scatter(p["gini"], p["ndcg"], label=p.get("model", "model"))
        ax.annotate(p.get("model", ""), (p["gini"], p["ndcg"]), fontsize=8, xytext=(5, 5),
                    textcoords="offset points")
    ax.set_xlabel("Gini (lower is fairer)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Fairness–Accuracy Trade-off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    print("Saved to", plot_exposure_distribution({0: 0.3, 1: 0.2, 2: 0.5}))
