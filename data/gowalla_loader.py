"""
Gowalla Location-based Social Network Dataset Loader
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict
from pathlib import Path
import urllib.request

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo


class GowallaLoader(BaseDataLoader):
    """
    Load Gowalla check-in dataset
    
    Dataset: https://snap.stanford.edu/data/loc-gowalla.html
    """
    
    URL = "https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz"
    
    def __init__(self, data_dir: str):
        super().__init__(data_dir)
        self.data_path = Path(data_dir) / 'gowalla'
    
    def download(self) -> str:
        """Download Gowalla dataset"""
        
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        file_path = self.data_path / 'loc-gowalla_totalCheckins.txt'
        gz_path = self.data_path / 'loc-gowalla_totalCheckins.txt.gz'
        
        if file_path.exists():
            return str(file_path)
        
        print("Downloading Gowalla dataset...")
        
        try:
            urllib.request.urlretrieve(self.URL, str(gz_path))
            
            import gzip
            with gzip.open(str(gz_path), 'rb') as f_in:
                with open(str(file_path), 'wb') as f_out:
                    f_out.write(f_in.read())
            
            gz_path.unlink()
            
        except Exception as e:
            print(f"Download failed: {e}")
            print(f"Please download manually from {self.URL}")
            raise
        
        return str(file_path)
    
    def load(self, test_ratio: float = 0.2, val_ratio: float = 0.0,
             rating_mode: str = 'implicit',
             min_user_interactions: int = 15,
             min_item_interactions: int = 15) -> RecommendationData:
        """
        Load and preprocess Gowalla dataset
        """
        file_path = self.download()
        
        print("Loading Gowalla check-ins...")
        
        # Load data
        df = pd.read_csv(
            file_path, 
            sep='\t', 
            names=['user_id', 'timestamp', 'latitude', 'longitude', 'item_id'],
            parse_dates=['timestamp']
        )
        
        print(f"Loaded {len(df)} check-ins")
        
        # Convert timestamp to numeric
        df['timestamp'] = df['timestamp'].astype(int) // 10**9
        
        # Create implicit rating (all check-ins are positive)
        df['rating'] = 1.0
        
        # Filter by minimum interactions
        from .data_utils import filter_by_frequency
        df = filter_by_frequency(df, 'user_id', 'item_id',
                                min_user_interactions, min_item_interactions)
        
        print(f"After filtering: {len(df)} check-ins")
        
        # Reindex
        user_mapping = {old: new for new, old in enumerate(df['user_id'].unique())}
        item_mapping = {old: new for new, old in enumerate(df['item_id'].unique())}
        
        df['user_idx'] = df['user_id'].map(user_mapping)
        df['item_idx'] = df['item_id'].map(item_mapping)
        
        num_users = len(user_mapping)
        num_items = len(item_mapping)
        
        print(f"Users: {num_users}, Items (locations): {num_items}")
        
        # Split data (temporal)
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
            'ratings': train_df['rating'].values,
            'timestamps': train_df['timestamp'].values
        }
        
        test_data = {
            'user_ids': test_df['user_id'].values,
            'item_ids': test_df['item_id'].values,
            'ratings': test_df['rating'].values,
            'timestamps': test_df['timestamp'].values
        }
        
        val_data = None
        if val_df is not None:
            val_data = {
                'user_ids': val_df['user_id'].values,
                'item_ids': val_df['item_id'].values,
                'ratings': val_df['rating'].values,
                'timestamps': val_df['timestamp'].values
            }
        
        # Extract location features
        location_features = self._extract_location_features(df, item_mapping)
        
        return RecommendationData(
            num_users=num_users,
            num_items=num_items,
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            item_features=location_features,
            user_mapping=user_mapping,
            item_mapping=item_mapping
        )
    
    def _extract_location_features(self, df: pd.DataFrame,
                                    item_mapping: Dict) -> Dict[int, np.ndarray]:
        """Extract location coordinates as features"""
        
        # Get average coordinates for each location
        location_coords = df.groupby('item_id').agg({
            'latitude': 'mean',
            'longitude': 'mean'
        }).reset_index()
        
        features = {}
        for _, row in location_coords.iterrows():
            old_id = row['item_id']
            if old_id in item_mapping:
                new_id = item_mapping[old_id]
                features[new_id] = np.array([row['latitude'], row['longitude']])
        
        return features
    
    def get_info(self) -> DatasetInfo:
        return DatasetInfo(
            name='Gowalla',
            num_users=0,
            num_items=0,
            num_interactions=0,
            density=0,
            avg_interactions_per_user=0,
            avg_interactions_per_item=0,
            rating_scale=(0.0, 1.0),
            has_timestamps=True,
            has_context=True,
            has_user_features=False,
            has_item_features=True,
            domain='location'
        )