"""
Hyperparameter sensitivity for ShapleyRec.
"""

import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from evaluation import Evaluator
from utils import set_seed, get_logger

logger = get_logger(__name__)


class HyperparameterSensitivity:
    def __init__(self,
                 param_name: str = "embedding_dim",
                 values: List[Any] = None,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.param_name = param_name
        self.values = values or [16, 32, 64, 128]
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10])
        self.results: Dict[str, Dict[str, float]] = {}

    def _quick_cfg(self):
        cfg = type("QuickCfg", (), config.training.__dict__.copy())()
        cfg.epochs = min(4, config.training.epochs)
        cfg.patience = 2
        return cfg

    def run(self, dataset: str = "ml-1m",
            output_dir: str = "results/hyperparameter") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)

        for val in self.values:
            logger.info(f"\n=== {self.param_name}={val} ===")
            set_seed(config.experiment.seed)

            kwargs = {
                "num_users": data.num_users,
                "num_items": data.num_items,
                "embedding_dim": config.model.embedding_dim,
                "hidden_dims": config.model.hidden_dims,
                "shapley_samples": 100,
            }
            kwargs[self.param_name] = val

            model = get_model("ShapleyRec", **kwargs).to(self.device)

            train_cfg = self._quick_cfg() if self.quick else config.training
            trainer = Trainer(model, data, device=self.device, config=train_cfg)
            trainer.train()

            metrics = self.evaluator.evaluate(
                model, data, mode="sampled", num_users=300 if self.quick else None
            )

            key = f"{self.param_name}_{val}"
            self.results[key] = metrics

        out_file = output_path / f"{dataset}_{self.param_name}.json"
        with open(out_file, "w") as fp:
            json.dump(self.results, fp, indent=2)
        logger.info(f"Saved sensitivity results to {out_file}")
        return self.results


def run_hyperparameter_sensitivity():
    analyzer = HyperparameterSensitivity()
    return analyzer.run()


if __name__ == "__main__":
    run_hyperparameter_sensitivity()
