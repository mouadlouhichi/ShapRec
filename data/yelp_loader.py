"""
Yelp Dataset Loader
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from tqdm import tqdm
from pathlib import Path

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo


class YelpLoader(BaseDataLoader):
    """
    Load Yelp business review dataset
    
    Dataset: https://www.yelp.com/dataset
    """
    
    def __init__(self, data_dir: str):
        super().__init__(data_dir)
        self.data_path = Path(data_dir) / 'yelp'
    
    def download(self) -> str:
        """
        Yelp dataset requires manual download
        """
        if not self.data_path.exists():
            self.data_path.mkdir(parents=True, exist_ok=True)
        
        required_files = [
            'yelp_academic_dataset_review.json',
            'yelp_academic_dataset_business.json',
            'yelp_academic_dataset_user.json'
        ]
        
        for file in required_files:
            if not (self.data_path / file).exists():
                print(f"Please download {file} from https://www.yelp.com/dataset")
                print(f"and place it in {self.data_path}")
        
        return str(self.data_path)
    
    def load(self, test_ratio: float = 0.2, val_ratio: float = 0.0,
             rating_mode: str = 'implicit',
             min_user_interactions: int = 10,
             min_item_interactions: int = 10,
             max_interactions: Optional[int] = None) -> RecommendationData:
        """
        Load and preprocess Yelp dataset
        """
        self.download()
        
        review_file = self.data_path / 'yelp_academic_dataset_review.json'
        business_file = self.data_path / 'yelp_academic_dataset_business.json'
        
        if not review_file.exists():
            raise FileNotFoundError(f"Review file not found: {review_file}")
        
        # Load reviews
        print("Loading Yelp reviews...")
        reviews = []
        
        with open(review_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f, desc="Reading reviews")):
                if max_interactions and i >= max_interactions:
                    break
                try:
                    review = json.loads(line)
                    reviews.append({
                        'user_id': review['user_id'],
                        'item_id': review['business_id'],
                        'rating': review['stars'],
                        'timestamp': pd.to_datetime(review['date']).timestamp()
                    })
                except:
                    continue
        
        df = pd.DataFrame(reviews)
        print(f"Loaded {len(df)} reviews")
        
        # Load business info for features
        item_features = {}
        if business_file.exists():
            print("Loading business information...")
            with open(business_file, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc="Reading businesses"):
                    try:
                        business = json.loads(line)
                        item_features[business['business_id']] = {
                            'categories': business.get('categories', ''),
                            'city': business.get('city', ''),
                            'state': business.get('state', ''),
                            'stars': business.get('stars', 0)
                        }
                    except:
                        continue
        
        # Filter by minimum interactions
        from .data_utils import filter_by_frequency
        df = filter_by_frequency(df, 'user_id', 'item_id',
                                min_user_interactions, min_item_interactions)
        
        print(f"After filtering: {len(df)} reviews")
        
        # Reindex users and items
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
        
        # Split data (temporal for Yelp)
        from .data_utils import temporal_split
        train_df, test_df, val_df = temporal_split(
            df.rename(columns={'user_idx': 'user_id', 'item_idx': 'item_id'}),
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            timestamp_col='timestamp'
        )
        
        # Create data dictionaries
        train_data = {
            'user_ids': train_df['user_id'].values,
            'item_ids': train_df['item_id'].values,
            'ratings': train_df['processed_rating'].values,
            'timestamps': train_df['timestamp'].values.astype(int)
        }
        
        test_data = {
            'user_ids': test_df['user_id'].values,
            'item_ids': test_df['item_id'].values,
            'ratings': test_df['processed_rating'].values,
            'timestamps': test_df['timestamp'].values.astype(int)
        }
        
        val_data = None
        if val_df is not None:
            val_data = {
                'user_ids': val_df['user_id'].values,
                'item_ids': val_df['item_id'].values,
                'ratings': val_df['processed_rating'].values,
                'timestamps': val_df['timestamp'].values.astype(int)
            }
        
        # Process item features
        processed_features = None
        if item_features:
            processed_features = self._process_item_features(
                item_features, item_mapping
            )
        
        return RecommendationData(
            num_users=num_users,
            num_items=num_items,
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            item_features=processed_features,
            user_mapping=user_mapping,
            item_mapping=item_mapping
        )
    
    def _process_item_features(self, item_features: Dict,
                                item_mapping: Dict) -> Dict[int, np.ndarray]:
        """Process item features into vectors"""
        
        # Collect all categories
        all_categories = set()
        for item_id, features in item_features.items():
            if features['categories']:
                cats = features['categories'].split(', ')
                all_categories.update(cats)
        
        category_list = sorted(list(all_categories))
        category_to_idx = {c: i for i, c in enumerate(category_list)}
        
        processed = {}
        for old_id, new_id in item_mapping.items():
            if old_id in item_features:
                features = item_features[old_id]
                
                # Create category vector
                cat_vector = np.zeros(len(category_list))
                if features['categories']:
                    for cat in features['categories'].split(', '):
                        if cat in category_to_idx:
                            cat_vector[category_to_idx[cat]] = 1
                
                processed[new_id] = cat_vector
        
        return processed
    
    def get_info(self) -> DatasetInfo:
        return DatasetInfo(
            name='Yelp',
            num_users=0,
            num_items=0,
            num_interactions=0,
            density=0,
            avg_interactions_per_user=0,
            avg_interactions_per_item=0,
            rating_scale=(1.0, 5.0),
            has_timestamps=True,
            has_context=True,
            has_user_features=True,
            has_item_features=True,
            domain='local_business'
        )