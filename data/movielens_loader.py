"""
MovieLens dataset loader supporting 100K/1M/10M/25M splits.
"""

import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo
from .data_utils import filter_by_frequency, temporal_split


ML_URLS = {
    "ml-100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-10m": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
    "ml-25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}


class MovieLensLoader(BaseDataLoader):
    """Load and preprocess MovieLens ratings."""

    def __init__(self, data_dir: str, version: str = "ml-1m"):
        super().__init__(data_dir)
        self.version = version.lower()
        self.data_path = Path(self.data_dir) / "movielens" / self.version
        self.data_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def download(self) -> Path:
        """Download and extract the selected MovieLens split if missing."""
        url = ML_URLS.get(self.version)
        zip_path = self.data_path.with_suffix(".zip")

        if any(self.data_path.glob("**/ratings.*")) or (self.version == "ml-100k" and (self.data_path / "u.data").exists()):
            return self.data_path

        if url is None:
            raise FileNotFoundError(
                f"Unknown MovieLens version '{self.version}'. "
                f"Place the raw files under {self.data_path}."
            )

        try:
            import urllib.request

            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(self.data_path.parent)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Download failed for {self.version}. "
                f"Please download manually from {url}"
            ) from exc
        finally:
            if zip_path.exists():
                zip_path.unlink()

        return self.data_path

    # ------------------------------------------------------------------ #
    def _read_ratings(self, root: Path) -> pd.DataFrame:
        """Read ratings file depending on the chosen split."""
        if self.version == "ml-100k":
            file_path = root / "ml-100k" / "u.data"
            df = pd.read_csv(
                file_path, sep="\t", names=["user_raw", "item_raw", "rating", "timestamp"]
            )
        elif self.version in {"ml-1m", "ml-10m"}:
            file_path = root / self.version / "ratings.dat"
            df = pd.read_csv(
                file_path,
                sep="::",
                engine="python",
                names=["user_raw", "item_raw", "rating", "timestamp"],
            )
        else:  # ml-25m or later
            file_path = root / "ml-25m" / "ratings.csv"
            df = pd.read_csv(file_path)
            df = df.rename(columns={"userId": "user_raw", "movieId": "item_raw"})

        return df

    # ------------------------------------------------------------------ #
    def load(self,
             test_ratio: float = 0.2,
             val_ratio: float = 0.0,
             rating_mode: str = "explicit",
             min_user_interactions: int = 5,
             min_item_interactions: int = 5) -> RecommendationData:
        """
        Load and preprocess MovieLens.
        """
        root = self.download().parent  # parent contains extracted folder
        df = self._read_ratings(root)

        # Filter sparsity
        df = filter_by_frequency(
            df,
            user_col="user_raw",
            item_col="item_raw",
            min_user_freq=min_user_interactions,
            min_item_freq=min_item_interactions,
        )

        # Reindex ids
        df, user_mapping, item_mapping = self._build_mappings(
            df, user_col="user_raw", item_col="item_raw"
        )
        num_users, num_items = len(user_mapping), len(item_mapping)

        # Process ratings
        df["processed_rating"] = self.preprocess_ratings(
            df["rating"].values, mode="implicit" if rating_mode == "implicit" else "normalize"
        ) if rating_mode != "explicit" else df["rating"].values.astype(float)

        # Temporal split to mimic realistic evaluation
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
        return DatasetInfo(
            name=self.version,
            num_users=0,
            num_items=0,
            num_interactions=0,
            density=0,
            avg_interactions_per_user=0,
            avg_interactions_per_item=0,
            rating_scale=(0.5, 5.0),
            has_timestamps=True,
            has_context=False,
            has_user_features=False,
            has_item_features=False,
            domain="movies",
        )
