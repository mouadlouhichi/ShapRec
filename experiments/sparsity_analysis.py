"""
Sparsity analysis: evaluate models when only a fraction of interactions is kept.
"""

import json
from pathlib import Path
from typing import Dict, List
from collections import defaultdict
import numpy as np
import torch

from config import config
from data import load_dataset, RecommendationData
from models import get_model
from training import Trainer
from evaluation import Evaluator
from utils import set_seed, get_logger

logger = get_logger(__name__)


class SparsityAnalyzer:
    def __init__(self,
                 models: List[str],
                 keep_ratios: List[float] = None,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.models = models
        self.keep_ratios = keep_ratios or [0.1, 0.25, 0.5, 0.75, 1.0]
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10])
        self.results = defaultdict(lambda: defaultdict(list))

    def _quick_cfg(self):
        cfg = type("QuickCfg", (), config.training.__dict__.copy())()
        cfg.epochs = min(4, config.training.epochs)
        cfg.patience = 2
        return cfg

    def _subsample(self, data: RecommendationData, keep_ratio: float) -> RecommendationData:
        """Randomly keep a fraction of training interactions."""
        if keep_ratio >= 0.999:
            return data
        rng = np.random.default_rng(seed=42)
        n = len(data.train_data["user_ids"])
        keep_n = max(1, int(n * keep_ratio))
        idx = rng.choice(n, size=keep_n, replace=False)

        train = {
            k: v[idx] for k, v in data.train_data.items()
        }
        subset = RecommendationData(
            num_users=data.num_users,
            num_items=data.num_items,
            train_data=train,
            test_data=data.test_data,
            val_data=data.val_data,
            user_mapping=data.user_mapping,
            item_mapping=data.item_mapping,
        )
        return subset

    def run(self, dataset: str = "ml-1m", output_dir: str = "results/sparsity") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        base_data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)

        for model_name in self.models:
            logger.info(f"\n=== Sparsity for {model_name} ===")
            for ratio in self.keep_ratios:
                set_seed(config.experiment.seed)
                data = self._subsample(base_data, ratio)

                model = get_model(
                    model_name,
                    num_users=data.num_users,
                    num_items=data.num_items,
                    embedding_dim=config.model.embedding_dim,
                    hidden_dims=config.model.hidden_dims,
                ).to(self.device)

                train_cfg = self._quick_cfg() if self.quick else config.training
                trainer = Trainer(model, data, device=self.device, config=train_cfg)
                trainer.train()

                metrics = self.evaluator.evaluate(
                    model, data, mode="sampled", num_users=300 if self.quick else None
                )
                key = f"keep_{ratio}"
                self.results[model_name][key].append(metrics.get("ndcg@10", 0))
                logger.info(f"Keep {ratio:.2f}: NDCG@10={metrics.get('ndcg@10', 0):.4f}")

        summary = {}
        for model, items in self.results.items():
            summary[model] = {
                level: {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
                for level, vals in items.items()
            }

        out_file = output_path / f"{dataset}_sparsity.json"
        with open(out_file, "w") as fp:
            json.dump({"raw": self.results, "summary": summary}, fp, indent=2)
        logger.info(f"Saved sparsity report to {out_file}")
        return summary


def run_sparsity_analysis():
    analyzer = SparsityAnalyzer(models=["BPR-MF", "NeuMF", "LightGCN", "ShapleyRec"])
    return analyzer.run()


if __name__ == "__main__":
    run_sparsity_analysis()
