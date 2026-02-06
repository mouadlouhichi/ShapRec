"""
Netflix Prize Dataset Loader
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo


class NetflixLoader(BaseDataLoader):
    """
    Load Netflix Prize dataset
    
    Dataset requires manual download due to licensing
    """
    
    def __init__(self, data_dir: str):
        super().__init__(data_dir)
        self.data_path = Path(data_dir) / 'netflix'
    
    def download(self) -> str:
        """Netflix dataset requires manual download"""
        
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        training_dir = self.data_path / 'training_set'
        
        if not training_dir.exists():
            print("Netflix Prize dataset requires manual download.")
            print("1. Download from Kaggle: https://www.kaggle.com/netflix-inc/netflix-prize-data")
            print("2. Extract training_set folder to:", self.data_path)
            raise FileNotFoundError(f"Training set not found at {training_dir}")
        
        return str(training_dir)
    
    def load(self, test_ratio: float = 0.2, val_ratio: float = 0.0,
             rating_mode: str = 'explicit',
             min_user_interactions: int = 20,
             min_item_interactions: int = 20,
             sample_ratio: float = 0.1) -> RecommendationData:
        """
        Load and preprocess Netflix dataset
        
        Args:
            sample_ratio: Fraction of data to use (full dataset is very large)
        """
        training_dir = Path(self.download())
        
        print("Loading Netflix ratings...")
        
        all_ratings = []
        movie_files = list(training_dir.glob('mv_*.txt'))
        
        for movie_file in tqdm(movie_files, desc="Loading movies"):
            movie_id = int(movie_file.stem.split('_')[1])
            
            with open(movie_file, 'r') as f:
                # Skip first line (movie_id:)
                next(f)
                
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 3:
                        user_id = int(parts[0])
                        rating = float(parts[1])
                        date = parts[2]
                        
                        # Sample
                        if np.random.random() > sample_ratio:
                            continue
                        
                        all_ratings.append({
                            'user_id': user_id,
                            'item_id': movie_id,
                            'rating': rating,
                            'date': date
                        })
        
        df = pd.DataFrame(all_ratings)
        
        # Convert date to timestamp
        df['timestamp'] = pd.to_datetime(df['date']).astype(int) // 10**9
        
        print(f"Loaded {len(df)} ratings")
        
        # Filter
        from .data_utils import filter_by_frequency
        df = filter_by_frequency(df, 'user_id', 'item_id',
                                min_user_interactions, min_item_interactions)
        
        print(f"After filtering: {len(df)} ratings")
        
        # Reindex
        user_mapping = {old: new for new, old in enumerate(df['user_id'].unique())}
        item_mapping = {old: new for new, old in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_mapping)
        df['item_idx'] = df['item_id'].map(item_mapping)
        
        num_users = len(user_mapping)
        num_items = len(item_mapping)
        
        print(f"Users: {num_users}, Items: {num_items}")
        
        # Process ratings
        df['processed_rating'] = self.preprocess_ratings(
            df['rating'].values, mode=rating_mode
        )
        
        # Split
        from .data_utils import temporal_split
        train_df, test_df, val_df = temporal_split(
            df.rename(columns={'user_idx': 'user_id', 'item_idx': 'item_id'}),
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            timestamp_col='timestamp'
        )
        
        train_data = {
            'user_ids': train_df['user_id'].values,
            'item_ids': train_df['item_id'].values,
            'ratings': train_df['processed_rating'].values,
            'timestamps': train_df['timestamp'].values
        }
        
        test_data = {
            'user_ids': test_df['user_id'].values,
            'item_ids': test_df['item_id'].values,
            'ratings': test_df['processed_rating'].values,
            'timestamps': test_df['timestamp'].values
        }
        
        val_data = None
        if val_df is not None:
            val_data = {
                'user_ids': val_df['user_id'].values,
                'item_ids': val_df['item_id'].values,
                'ratings': val_df['processed_rating'].values,
                'timestamps': val_df['timestamp'].values
            }
        
        return RecommendationData(
            num_users=num_users,
            num_items=num_items,
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            user_mapping=user_mapping,
            item_mapping=item_mapping
        )
    
    def get_info(self) -> DatasetInfo:
        return DatasetInfo(
            name='Netflix',
            num_users=480189,
            num_items=17770,
            num_interactions=100480507,
            density=0.0118,
            avg_interactions_per_user=209,
            avg_interactions_per_item=5654,
            rating_scale=(1.0, 5.0),
            has_timestamps=True,
            has_context=False,
            has_user_features=False,
            has_item_features=False,
            domain='movies'
        )