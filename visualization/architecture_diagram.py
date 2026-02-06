"""
Quick schematic of the ShapleyRec architecture for presentations.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_block(ax, xy, text):
    rect = patches.FancyBboxPatch(
        xy, 1.6, 0.6, boxstyle="round,pad=0.08", linewidth=1.2,
        edgecolor="black", facecolor="#e8eef5"
    )
    ax.add_patch(rect)
    ax.text(xy[0] + 0.8, xy[1] + 0.3, text, ha="center", va="center", fontsize=9)


def plot_architecture(save_path: str = "paper/figures/architecture.pdf"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_axis_off()

    draw_block(ax, (0.2, 0.8), "User Embedding")
    draw_block(ax, (0.2, 0.2), "Item Embedding")
    draw_block(ax, (2.2, 0.5), "Feature Groups\n(Attention)")
    draw_block(ax, (4.2, 0.5), "Shapley Module")
    draw_block(ax, (6.2, 0.5), "Fairness\nRe-ranking")

    ax.annotate("", xy=(2.2, 0.8), xytext=(0.8, 1.1),
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.annotate("", xy=(2.2, 0.2), xytext=(0.8, 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.annotate("", xy=(4.2, 0.8), xytext=(3.0, 0.8),
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.annotate("", xy=(6.2, 0.8), xytext=(5.0, 0.8),
                arrowprops=dict(arrowstyle="->", lw=1.2))

    ax.text(6.2, 0.2, "Top‑K\nRecommendations", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    print("Saved to", plot_architecture())
