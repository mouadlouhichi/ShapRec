"""
Robustness analysis: evaluate how models degrade under noise and sparsity.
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


class RobustnessAnalyzer:
    def __init__(self,
                 models: List[str],
                 noise_levels: List[float] = None,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.models = models
        self.noise_levels = noise_levels or [0.0, 0.05, 0.1, 0.2]
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10])
        self.results = defaultdict(lambda: defaultdict(list))

    def _quick_cfg(self):
        cfg = type("QuickCfg", (), config.training.__dict__.copy())()
        cfg.epochs = min(4, config.training.epochs)
        cfg.patience = 2
        return cfg

    def _inject_noise(self, data: RecommendationData, noise_ratio: float) -> RecommendationData:
        """
        Flip a proportion of ratings to random items to simulate label noise.
        """
        if noise_ratio <= 0:
            return data

        rng = np.random.default_rng(seed=42)
        train = data.train_data.copy()
        n = len(train["user_ids"])
        num_noisy = int(n * noise_ratio)
        idx = rng.choice(n, size=num_noisy, replace=False)

        # Reassign items randomly
        train["item_ids"] = train["item_ids"].copy()
        train["item_ids"][idx] = rng.integers(0, data.num_items, size=num_noisy)
        noisy = RecommendationData(
            num_users=data.num_users,
            num_items=data.num_items,
            train_data=train,
            test_data=data.test_data,
            val_data=data.val_data,
            user_mapping=data.user_mapping,
            item_mapping=data.item_mapping,
        )
        return noisy

    def run(self, dataset: str = "ml-1m", output_dir: str = "results/robustness") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        base_data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)

        for model_name in self.models:
            logger.info(f"\n=== Robustness for {model_name} ===")
            for noise in self.noise_levels:
                set_seed(config.experiment.seed)
                data = self._inject_noise(base_data, noise)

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
                key = f"noise_{noise}"
                self.results[model_name][key].append(metrics.get("ndcg@10", 0))
                logger.info(f"Noise {noise}: NDCG@10={metrics.get('ndcg@10', 0):.4f}")

        # Summaries
        summary = {}
        for model, items in self.results.items():
            summary[model] = {
                level: {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
                for level, vals in items.items()
            }

        out_file = output_path / f"{dataset}_robustness.json"
        with open(out_file, "w") as fp:
            json.dump({"raw": self.results, "summary": summary}, fp, indent=2)
        logger.info(f"Saved robustness report to {out_file}")
        return summary


def run_robustness_analysis():
    analyzer = RobustnessAnalyzer(models=["BPR-MF", "NeuMF", "LightGCN", "ShapleyRec"])
    return analyzer.run()


if __name__ == "__main__":
    run_robustness_analysis()
