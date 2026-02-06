"""
Fairness evaluation experiment.

Trains a handful of models and reports both accuracy metrics and provider‑level
fairness (exposure inequality) using the utilities in ``fairness.metrics``.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from evaluation import Evaluator
from fairness.metrics import provider_fairness, aggregate_fairness_metrics
from utils import set_seed, get_logger

logger = get_logger(__name__)


class FairnessEvaluator:
    def __init__(self,
                 models: List[str],
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.models = models
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10, 20])
        self.results = defaultdict(dict)

    # ------------------------------------------------------------------ #
    def _provider_mapping(self, num_items: int, num_providers: int = 20) -> Dict[int, int]:
        """
        Create a simple item->provider mapping by hashing item ids.
        In real experiments this should be replaced by actual metadata.
        """
        return {i: i % num_providers for i in range(num_items)}

    def _quick_cfg(self):
        cfg = type("QuickCfg", (), config.training.__dict__.copy())()
        cfg.epochs = min(4, config.training.epochs)
        cfg.patience = 2
        return cfg

    # ------------------------------------------------------------------ #
    def run(self, dataset: str = "ml-1m", output_dir: str = "results/fairness") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)
        provider_map = self._provider_mapping(data.num_items)

        for model_name in self.models:
            logger.info(f"\n=== Fairness eval: {model_name} on {dataset} ===")
            set_seed(config.experiment.seed)

            model = get_model(
                model_name,
                num_users=data.num_users,
                num_items=data.num_items,
                embedding_dim=config.model.embedding_dim,
                hidden_dims=config.model.hidden_dims,
                fairness_lambda=getattr(config.fairness, "lambda_fairness", 0.0),
            ).to(self.device)

            train_cfg = self._quick_cfg() if self.quick else config.training
            trainer = Trainer(model, data, device=self.device, config=train_cfg)
            trainer.train()

            metrics = self.evaluator.evaluate(
                model, data, mode="sampled", num_users=300 if self.quick else None
            )

            # Build recommendations list for fairness metrics
            recommendations = []
            with torch.no_grad():
                for user_id in list(data.test_set.keys())[:500]:
                    exclude = list(data.user_history.get(user_id, []))
                    recs = model.recommend(user_id, top_k=20, exclude_items=exclude)
                    recommendations.append([i for i, _ in recs])

            fairness_stats = provider_fairness(recommendations, provider_map)

            self.results[model_name] = {
                "accuracy": metrics,
                "fairness": fairness_stats,
            }
            logger.info(self.results[model_name])

        # Aggregate and persist
        aggregated = {
            "fairness_summary": aggregate_fairness_metrics(
                [v["fairness"] for v in self.results.values()]
            ),
            "models": self.results,
        }
        out_file = output_path / f"{dataset}_fairness.json"
        with open(out_file, "w") as fp:
            json.dump(aggregated, fp, indent=2)
        logger.info(f"Saved fairness results to {out_file}")
        return aggregated


def run_fairness_evaluation():
    evaluator = FairnessEvaluator(models=["BPR-MF", "NeuMF", "LightGCN", "ShapleyRec"])
    return evaluator.run()


if __name__ == "__main__":
    run_fairness_evaluation()
