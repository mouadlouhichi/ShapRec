"""
Amazon Product Reviews loader.

Supports lightweight preprocessing for the 5-core category dumps from
https://nijianmo.github.io/amazon/index.html.
"""

import json
import gzip
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo
from .data_utils import filter_by_frequency, temporal_split


AMAZON_URLS = {
    # 5-core subsets
    "books": "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/Books_5.json.gz",
    "electronics": "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/Electronics_5.json.gz",
    "movies": "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/Movies_and_TV_5.json.gz",
    "music": "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/CDs_and_Vinyl_5.json.gz",
}


class AmazonLoader(BaseDataLoader):
    """Load and preprocess Amazon product review data."""

    def __init__(self, data_dir: str, category: str = "books"):
        super().__init__(data_dir)
        self.category = category.lower()
        self.data_path = Path(self.data_dir) / "amazon" / self.category
        self.data_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def download(self) -> Path:
        """
        Download the compressed JSON dump if it is not already present.
        For very large files we simply point the user to manual download.
        """
        filename = f"{self.category}_5.json.gz"
        url = AMAZON_URLS.get(self.category)
        gz_path = self.data_path / filename

        if gz_path.exists():
            return gz_path

        if url is None:
            raise FileNotFoundError(
                f"No built-in URL for category '{self.category}'. "
                f"Please place a *_5.json.gz file under {self.data_path}."
            )

        try:
            import urllib.request

            gz_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, gz_path)
        except Exception as exc:  # pragma: no cover - network issues
            raise RuntimeError(
                "Automatic download failed; please download manually from "
                f"{url} and place it at {gz_path}"
            ) from exc
        return gz_path

    # ------------------------------------------------------------------ #
    def _read_reviews(self, gz_path: Path,
                      max_interactions: Optional[int] = None) -> pd.DataFrame:
        """Stream the gzipped JSON file into a dataframe."""
        rows = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as fp:
            for idx, line in enumerate(fp):
                if max_interactions and idx >= max_interactions:
                    break
                try:
                    review = json.loads(line)
                    rows.append(
                        {
                            "user_raw": review["reviewerID"],
                            "item_raw": review["asin"],
                            "rating": float(review.get("overall", 0)),
                            "timestamp": int(review.get("unixReviewTime", 0)),
                        }
                    )
                except Exception:
                    continue
        if not rows:
            raise RuntimeError(
                f"No rows parsed from {gz_path}; check file integrity."
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    def load(self,
             test_ratio: float = 0.2,
             val_ratio: float = 0.0,
             rating_mode: str = "implicit",
             min_user_interactions: int = 5,
             min_item_interactions: int = 5,
             max_interactions: Optional[int] = None) -> RecommendationData:
        """
        Load and preprocess the Amazon dataset for a given category.
        """
        gz_path = self.download()
        df = self._read_reviews(gz_path, max_interactions=max_interactions)

        # Filter and reindex
        df = filter_by_frequency(
            df,
            user_col="user_raw",
            item_col="item_raw",
            min_user_freq=min_user_interactions,
            min_item_freq=min_item_interactions,
        )

        df, user_mapping, item_mapping = self._build_mappings(
            df, user_col="user_raw", item_col="item_raw"
        )

        num_users, num_items = len(user_mapping), len(item_mapping)

        # Process ratings
        df["processed_rating"] = self.preprocess_ratings(
            df["rating"].values, mode=rating_mode
        )

        # Temporal split preferred for reviews
        train_df, test_df, val_df = temporal_split(
            df[["user_id", "item_id", "processed_rating", "timestamp"]],
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            timestamp_col="timestamp",
        )

        train_data = {
            "user_ids": train_df["user_id"].values,
            "item_ids": train_df["item_id"].values,
            "ratings": train_df["processed_rating"].values,
            "timestamps": train_df["timestamp"].values,
        }
        test_data = {
            "user_ids": test_df["user_id"].values,
            "item_ids": test_df["item_id"].values,
            "ratings": test_df["processed_rating"].values,
            "timestamps": test_df["timestamp"].values,
        }
        val_data = None
        if val_df is not None:
            val_data = {
                "user_ids": val_df["user_id"].values,
                "item_ids": val_df["item_id"].values,
                "ratings": val_df["processed_rating"].values,
                "timestamps": val_df["timestamp"].values,
            }

        data = RecommendationData(
            num_users=num_users,
            num_items=num_items,
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            user_mapping=user_mapping,
            item_mapping=item_mapping,
        )
        return self._enrich(data, timestamps=train_df["timestamps"])

    # ------------------------------------------------------------------ #
    def get_info(self) -> DatasetInfo:
        """Basic metadata for tables/plots."""
        return DatasetInfo(
            name=f"Amazon-{self.category}",
            num_users=0,
            num_items=0,
            num_interactions=0,
            density=0,
            avg_interactions_per_user=0,
            avg_interactions_per_item=0,
            rating_scale=(1.0, 5.0),
            has_timestamps=True,
            has_context=True,
            has_user_features=False,
            has_item_features=True,
            domain="e-commerce",
        )
