"""
Quick plotting helpers for experiment notebooks/tests.

These are intentionally lightweight; publication‑grade figures live in
``visualization/``.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_metrics_comparison(results: Dict[str, Dict[str, float]],
                            metric: str = "ndcg@10",
                            save_path: Optional[str] = None):
    """
    Bar plot comparing models on a single metric.

    Args:
        results: mapping model -> {metric_name: value, ...}
        metric: metric key to visualize
        save_path: optional file path to save the figure
    """
    models = list(results.keys())
    values = [results[m].get(metric, 0) for m in models]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(models, values, color="#4C72B0", alpha=0.85)
    ax.set_ylabel(metric.upper())
    ax.set_xlabel("Model")
    ax.set_title(f"{metric.upper()} comparison")
    ax.set_xticklabels(models, rotation=25, ha="right")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        _ensure_dir(Path(save_path))
        plt.savefig(save_path)
    return fig


def plot_learning_curves(history: Dict[str, List[float]],
                         save_path: Optional[str] = None):
    """
    Plot train/validation learning curves recorded by the Trainer.

    Expects keys like ``train_loss`` and ``val_ndcg@10``.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, series in history.items():
        ax.plot(series, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title("Learning Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _ensure_dir(Path(save_path))
        plt.savefig(save_path)
    return fig


def plot_metric_distribution(values: List[float],
                             metric: str = "ndcg@10",
                             save_path: Optional[str] = None):
    """Histogram + KDE style plot for a list of metric values."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=20, color="#55A868", alpha=0.8, edgecolor="white")
    ax.set_xlabel(metric.upper())
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of {metric.upper()}")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    if save_path:
        _ensure_dir(Path(save_path))
        plt.savefig(save_path)
    return fig


def create_results_table(results: Dict[str, Dict[str, float]],
                         metrics: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Convert a nested results dict to a tidy pandas DataFrame for LaTeX/export.

    Args:
        results: mapping model -> metric -> value
        metrics: optional ordered list of metric keys
    """
    metrics = metrics or sorted({k for v in results.values() for k in v.keys()})
    rows = []
    for model, model_results in results.items():
        row = {"model": model}
        for m in metrics:
            row[m] = model_results.get(m, np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df[["model"] + metrics]
