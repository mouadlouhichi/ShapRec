"""
Convenience entry point to regenerate all figures used in the paper.
"""

from pathlib import Path

from visualization.performance_plots import PerformancePlotter
from visualization.fairness_plots import plot_exposure_distribution, plot_fairness_vs_accuracy
from visualization.architecture_diagram import plot_architecture
from visualization.shapley_visualization import generate_shapley_panels


def generate_all(results_dir: str = "results", output_dir: str = "paper/figures"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plotter = PerformancePlotter(results_dir, output_dir)
    # Baseline plots if results are present
    plotter.create_all_performance_figures(results_dir, output_dir)

    # Architecture schematic
    plot_architecture(str(out / "architecture.pdf"))

    # Example fairness trade-off placeholder
    plot_fairness_vs_accuracy(
        [
            {"model": "LightGCN", "ndcg": 0.34, "gini": 0.28},
            {"model": "ShapleyRec", "ndcg": 0.36, "gini": 0.18},
        ],
        save_path=str(out / "fairness_tradeoff.pdf"),
    )

    # Shapley visualizations (mock data)
    generate_shapley_panels(output_dir=str(out / "shapley_demo"))

    print(f"Figures saved to {out}")


if __name__ == "__main__":
    generate_all()
