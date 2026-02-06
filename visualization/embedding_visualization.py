"""
Utilities for projecting and plotting user/item embeddings.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def plot_embeddings(user_emb: np.ndarray,
                    item_emb: np.ndarray,
                    save_path: str = "paper/figures/embeddings.pdf",
                    title: Optional[str] = None):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Concatenate and project to 2D
    all_emb = np.vstack([user_emb, item_emb])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(all_emb)
    users_2d = coords[: len(user_emb)]
    items_2d = coords[len(user_emb):]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(users_2d[:, 0], users_2d[:, 1], s=12, alpha=0.6, label="Users")
    ax.scatter(items_2d[:, 0], items_2d[:, 1], s=12, alpha=0.6, label="Items", marker="x")
    ax.legend()
    ax.set_title(title or "Embedding Projection (PCA)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    # Demo with random vectors
    u = np.random.randn(100, 16)
    i = np.random.randn(200, 16)
    print("Saved to", plot_embeddings(u, i))
