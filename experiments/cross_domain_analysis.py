"""
Cross-domain analysis: compare models on datasets from different domains
without altering their architectures.
"""

import json
from pathlib import Path
from collections import defaultdict
from typing import List, Dict

import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from evaluation import Evaluator
from utils import set_seed, get_logger

logger = get_logger(__name__)


class CrossDomainAnalyzer:
    def __init__(self,
                 models: List[str],
                 datasets: List[str] = None,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.models = models
        self.datasets = datasets or ["ml-1m", "amazon-books", "yelp"]
        self.device = device
        self.quick = quick
        self.evaluator = Evaluator(top_k_list=[10])
        self.results = defaultdict(dict)

    def run(self, output_dir: str = "results/cross_domain") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for dataset in self.datasets:
            logger.info(f"\n=== Dataset: {dataset} ===")
            data = load_dataset(dataset, str(config.DATA_DIR), test_ratio=0.1)

            for model_name in self.models:
                logger.info(f"Training {model_name} on {dataset}")
                set_seed(config.experiment.seed)

                model = get_model(
                    model_name,
                    num_users=data.num_users,
                    num_items=data.num_items,
                    embedding_dim=config.model.embedding_dim,
                    hidden_dims=config.model.hidden_dims,
                ).to(self.device)

                train_cfg = config.training
                if self.quick:
                    train_cfg = type("QuickCfg", (), train_cfg.__dict__.copy())()
                    train_cfg.epochs = min(5, config.training.epochs)
                    train_cfg.patience = 2

                trainer = Trainer(model, data, device=self.device, config=train_cfg)
                trainer.train()

                metrics = self.evaluator.evaluate(
                    model, data, mode="sampled", num_users=300 if self.quick else None
                )
                self.results[dataset][model_name] = metrics
                logger.info(f"{model_name} on {dataset}: {metrics}")

        out_file = output_path / "cross_domain_results.json"
        with open(out_file, "w") as fp:
            json.dump(self.results, fp, indent=2)
        logger.info(f"Saved results to {out_file}")
        return self.results


def run_cross_domain_analysis():
    analyzer = CrossDomainAnalyzer(
        models=["BPR-MF", "NeuMF", "LightGCN", "ShapleyRec"]
    )
    return analyzer.run()


if __name__ == "__main__":
    run_cross_domain_analysis()
