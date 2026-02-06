"""
Case study experiment: generate a single end‑to‑end explanation for a user‑item
pair using ShapleyRec.
"""

import json
from pathlib import Path
from typing import Dict, Optional

import torch

from config import config
from data import load_dataset
from models import get_model
from training import Trainer
from utils import set_seed, get_logger

logger = get_logger(__name__)


class CaseStudyExperiment:
    """
    Trains a lightweight ShapleyRec model and exports an explanation for a
    representative user–item interaction. The goal is to provide a reproducible
    artifact for the paper's qualitative section rather than competitive metrics.
    """

    def __init__(self,
                 dataset: str = "ml-1m",
                 model_name: str = "ShapleyRec",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 quick: bool = True):
        self.dataset = dataset
        self.model_name = model_name
        self.device = device
        self.quick = quick  # if True, keep epochs small for fast turnaround

    def run(self, output_dir: str = "results/case_study") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        set_seed(config.experiment.seed)
        logger.info(f"Loading dataset {self.dataset} for case study...")
        data = load_dataset(self.dataset, str(config.DATA_DIR), test_ratio=0.1)

        logger.info(f"Training {self.model_name} (quick={self.quick})")
        model = get_model(
            self.model_name,
            num_users=data.num_users,
            num_items=data.num_items,
            embedding_dim=config.model.embedding_dim,
            hidden_dims=config.model.hidden_dims,
            shapley_samples=50 if self.quick else 200,
        ).to(self.device)

        # Train briefly just to obtain meaningful embeddings
        train_cfg = config.training
        if self.quick:
            train_cfg = type("QuickCfg", (), train_cfg.__dict__.copy())()
            train_cfg.epochs = min(5, config.training.epochs)
            train_cfg.patience = 2
        trainer = Trainer(model, data, device=self.device, config=train_cfg)
        trainer.train()

        # Pick a user from the test set
        user_id = next(iter(data.test_set.keys()))
        item_id = data.test_set[user_id][0]

        explanation = model.explain(user_id, item_id, method="shapley")
        explanation_path = output_path / f"{self.dataset}_case_study.json"
        with open(explanation_path, "w") as fp:
            json.dump(explanation, fp, indent=2)

        logger.info(f"Case study saved to {explanation_path}")
        return explanation


def run_case_study():
    return CaseStudyExperiment().run()


if __name__ == "__main__":
    run_case_study()
