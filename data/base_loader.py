"""
Base classes and data containers for dataset loaders used in ShapleyRec.

The concrete loaders (MovieLens, Amazon, Yelp, etc.) all inherit from
``BaseDataLoader`` and should return a ``RecommendationData`` instance that
contains everything downstream components expect:

* numerical user/item ids
* train/test/optional validation splits
* user interaction history for evaluation
* lightweight metadata (mappings, item features, etc.)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Iterable

import numpy as np
import pandas as pd

from . import data_utils


@dataclass
class DatasetInfo:
    """Lightweight dataset metadata used in tables/figures."""
    name: str
    num_users: int
    num_items: int
    num_interactions: int
    density: float
    avg_interactions_per_user: float
    avg_interactions_per_item: float
    rating_scale: tuple = (0.0, 1.0)
    has_timestamps: bool = True
    has_context: bool = False
    has_user_features: bool = False
    has_item_features: bool = False
    domain: str = "general"


@dataclass
class RecommendationData:
    """
    Container for model-ready recommendation data.

    Attributes are intentionally plain to keep serialization simple.
    """
    num_users: int
    num_items: int
    train_data: Dict[str, np.ndarray]
    test_data: Dict[str, np.ndarray]
    val_data: Optional[Dict[str, np.ndarray]] = None
    item_features: Optional[Dict[int, Any]] = None
    user_features: Optional[Dict[int, Any]] = None
    user_mapping: Optional[Dict[Any, int]] = None
    item_mapping: Optional[Dict[Any, int]] = None

    # Derived attributes filled by ``BaseDataLoader._enrich``.
    user_history: Dict[int, List[int]] = field(default_factory=dict)
    test_set: Dict[int, List[int]] = field(default_factory=dict)
    item_popularity: Dict[int, int] = field(default_factory=dict)

    def to_user_item_matrix(self, binary: bool = True) -> np.ndarray:
        """
        Build a dense user–item matrix for classical models.
        """
        ratings = self.train_data["ratings"]
        user_ids = self.train_data["user_ids"]
        item_ids = self.train_data["item_ids"]
        mat = data_utils.build_user_item_matrix(
            user_ids, item_ids, ratings, self.num_users, self.num_items
        )
        return (mat > 0).astype(float) if binary else mat


class BaseDataLoader:
    """Shared utilities for dataset loaders."""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def preprocess_ratings(ratings: Iterable[float],
                           mode: str = "implicit") -> np.ndarray:
        """
        Convert raw ratings to the format expected by downstream models.

        Args:
            ratings: Iterable of raw rating values.
            mode: 'implicit' -> binary {0,1};
                  'normalize' -> min-max to [0,1];
                  otherwise returns float ratings unchanged.
        """
        ratings = np.array(list(ratings), dtype=float)

        if mode == "implicit":
            return (ratings > 0).astype(float)
        if mode == "normalize":
            r_min, r_max = ratings.min(), ratings.max()
            if r_max > r_min:
                return (ratings - r_min) / (r_max - r_min)
            return np.zeros_like(ratings)
        return ratings

    @staticmethod
    def _build_mappings(df: pd.DataFrame,
                        user_col: str = "user_id",
                        item_col: str = "item_id") -> pd.DataFrame:
        """Reindex user/item ids to contiguous integers."""
        user_mapping = {old: new for new, old in enumerate(df[user_col].unique())}
        item_mapping = {old: new for new, old in enumerate(df[item_col].unique())}

        df = df.copy()
        df["user_id"] = df[user_col].map(user_mapping)
        df["item_id"] = df[item_col].map(item_mapping)

        return df, user_mapping, item_mapping

    def _build_test_set(self, test_df: pd.DataFrame) -> Dict[int, List[int]]:
        """Convert a test dataframe into a mapping user -> list of items."""
        test_set: Dict[int, List[int]] = {}
        for user, group in test_df.groupby("user_id"):
            test_set[int(user)] = group["item_id"].tolist()
        return test_set

    def _enrich(self,
                data: RecommendationData,
                timestamps: Optional[np.ndarray] = None) -> RecommendationData:
        """
        Populate user_history, test_set and item_popularity for convenience.
        """
        data.user_history = data_utils.build_user_history(
            data.train_data["user_ids"],
            data.train_data["item_ids"],
            timestamps
        )
        data.test_set = self._build_test_set(
            pd.DataFrame({
                "user_id": data.test_data["user_ids"],
                "item_id": data.test_data["item_ids"]
            })
        )
        data.item_popularity = data_utils.compute_item_popularity(
            data.train_data["item_ids"]
        )
        return data

    # ------------------------------------------------------------------ #
    # Main entry point for concrete loaders
    # ------------------------------------------------------------------ #
    def load(self, *args, **kwargs) -> RecommendationData:  # pragma: no cover
        """To be implemented by subclasses."""
        raise NotImplementedError
