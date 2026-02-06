"""
Efficiency analysis: track training/inference/shapley explanation time.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import time

import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from evaluation import Evaluator
from utils import set_seed, get_logger, Timer

logger = get_logger(__name__)


class EfficiencyAnalyzer:
    def __init__(self,
                 models: List[str],
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.models = models
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10], num_neg_samples=99, batch_size=256)
        self.results = defaultdict(dict)

    def _quick_cfg(self):
        cfg = type("QuickCfg", (), config.training.__dict__.copy())()
        cfg.epochs = min(3, config.training.epochs)
        cfg.patience = 1
        return cfg

    def run(self, dataset: str = "ml-1m", output_dir: str = "results/efficiency") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)

        for model_name in self.models:
            logger.info(f"\n=== {model_name} ===")
            set_seed(config.experiment.seed)

            model = get_model(
                model_name,
                num_users=data.num_users,
                num_items=data.num_items,
                embedding_dim=config.model.embedding_dim,
                hidden_dims=config.model.hidden_dims,
            ).to(self.device)

            # Training time
            timer = Timer()
            train_cfg = self._quick_cfg() if self.quick else config.training
            with timer:
                trainer = Trainer(model, data, device=self.device, config=train_cfg)
                trainer.train()
            train_time = timer.elapsed

            # Inference time (sampled ranking for 200 users)
            start = time.perf_counter()
            metrics = self.evaluator.evaluate(
                model, data, mode="sampled", num_users=200 if self.quick else None
            )
            inference_time = time.perf_counter() - start

            # Explanation speed (if supported)
            explanation_time = None
            if hasattr(model, "explain"):
                user_id = next(iter(data.test_set.keys()))
                item_id = data.test_set[user_id][0]
                start = time.perf_counter()
                model.explain(user_id, item_id, method="shapley")
                explanation_time = time.perf_counter() - start

            self.results[model_name] = {
                "train_time_sec": train_time,
                "inference_time_sec": inference_time,
                "explanation_time_sec": explanation_time,
                "metrics": metrics,
            }
            logger.info(self.results[model_name])

        out_file = output_path / f"{dataset}_efficiency.json"
        with open(out_file, "w") as fp:
            json.dump(self.results, fp, indent=2)
        logger.info(f"Saved to {out_file}")
        return self.results


def run_efficiency_analysis():
    analyzer = EfficiencyAnalyzer(models=["BPR-MF", "NeuMF", "LightGCN", "ShapleyRec"])
    return analyzer.run()


if __name__ == "__main__":
    run_efficiency_analysis()
