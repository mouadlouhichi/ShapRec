"""
Data utilities for recommendation systems
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
from sklearn.model_selection import train_test_split


class RecommendationDataset(Dataset):
    """PyTorch Dataset for recommendations"""
    
    def __init__(self, user_ids: np.ndarray, item_ids: np.ndarray,
                 ratings: np.ndarray, num_items: int,
                 num_negatives: int = 4, 
                 user_item_set: Optional[Set] = None):
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.ratings = ratings
        self.num_items = num_items
        self.num_negatives = num_negatives
        
        if user_item_set is None:
            self.user_item_set = set(zip(user_ids, item_ids))
        else:
            self.user_item_set = user_item_set
    
    def __len__(self):
        return len(self.user_ids)
    
    def __getitem__(self, idx):
        user = self.user_ids[idx]
        pos_item = self.item_ids[idx]
        rating = self.ratings[idx]
        
        # Negative sampling
        neg_items = []
        while len(neg_items) < self.num_negatives:
            neg_item = np.random.randint(0, self.num_items)
            if (user, neg_item) not in self.user_item_set:
                neg_items.append(neg_item)
        
        return {
            'user': torch.tensor(user, dtype=torch.long),
            'pos_item': torch.tensor(pos_item, dtype=torch.long),
            'neg_items': torch.tensor(neg_items, dtype=torch.long),
            'rating': torch.tensor(rating, dtype=torch.float)
        }


class SequentialDataset(Dataset):
    """Dataset for sequential recommendation models"""
    
    def __init__(self, sequences: Dict[int, List[int]], 
                 max_seq_length: int = 50,
                 num_items: int = None):
        self.sequences = sequences
        self.max_seq_length = max_seq_length
        self.num_items = num_items
        self.user_ids = list(sequences.keys())
    
    def __len__(self):
        return len(self.user_ids)
    
    def __getitem__(self, idx):
        user_id = self.user_ids[idx]
        seq = self.sequences[user_id]
        
        # Prepare sequence (pad or truncate)
        if len(seq) > self.max_seq_length:
            seq = seq[-self.max_seq_length:]
        
        # Input: all but last item, Target: last item
        input_seq = seq[:-1]
        target = seq[-1]
        
        # Pad sequence
        padding_length = self.max_seq_length - len(input_seq) - 1
        if padding_length > 0:
            input_seq = [0] * padding_length + input_seq
        
        return {
            'user': torch.tensor(user_id, dtype=torch.long),
            'input_seq': torch.tensor(input_seq, dtype=torch.long),
            'target': torch.tensor(target, dtype=torch.long)
        }


def create_data_loaders(data, batch_size: int = 256, 
                        num_negatives: int = 4,
                        num_workers: int = 0,
                        sequential: bool = False,
                        max_seq_length: int = 50) -> Tuple[TorchDataLoader, Optional[TorchDataLoader]]:
    """
    Create PyTorch data loaders
    
    Args:
        data: RecommendationData object
        batch_size: Batch size
        num_negatives: Number of negative samples per positive
        num_workers: Number of data loading workers
        sequential: Whether to create sequential dataset
        max_seq_length: Maximum sequence length for sequential models
        
    Returns:
        train_loader, val_loader (optional)
    """
    if sequential:
        # Build sequences from user history
        sequences = {}
        for user_id, items in data.user_history.items():
            if len(items) >= 3:
                sequences[user_id] = items
        
        train_dataset = SequentialDataset(
            sequences, max_seq_length, data.num_items
        )
    else:
        # Create user-item set for negative sampling
        user_item_set = set(zip(
            data.train_data['user_ids'],
            data.train_data['item_ids']
        ))
        
        train_dataset = RecommendationDataset(
            data.train_data['user_ids'],
            data.train_data['item_ids'],
            data.train_data['ratings'],
            data.num_items,
            num_negatives,
            user_item_set
        )
    
    train_loader = TorchDataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = None
    if data.val_data is not None:
        val_dataset = RecommendationDataset(
            data.val_data['user_ids'],
            data.val_data['item_ids'],
            data.val_data['ratings'],
            data.num_items,
            num_negatives=0,
            user_item_set=set()
        )
        
        val_loader = TorchDataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )
    
    return train_loader, val_loader


def negative_sampling(user_ids: np.ndarray, 
                      num_items: int,
                      user_item_set: Set[Tuple[int, int]],
                      num_negatives: int = 1) -> np.ndarray:
    """
    Sample negative items for each user
    
    Args:
        user_ids: Array of user IDs
        num_items: Total number of items
        user_item_set: Set of (user, item) positive pairs
        num_negatives: Number of negatives per user
        
    Returns:
        Array of negative item IDs
    """
    neg_items = []
    
    for user in user_ids:
        user_negs = []
        while len(user_negs) < num_negatives:
            neg = np.random.randint(0, num_items)
            if (user, neg) not in user_item_set:
                user_negs.append(neg)
        neg_items.append(user_negs)
    
    return np.array(neg_items)


def random_split(df: pd.DataFrame, 
                 test_ratio: float = 0.2,
                 val_ratio: float = 0.0,
                 seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Random split of data
    
    Args:
        df: DataFrame with interactions
        test_ratio: Proportion for test set
        val_ratio: Proportion for validation set
        seed: Random seed
        
    Returns:
        train_df, test_df, val_df (optional)
    """
    if val_ratio > 0:
        train_df, temp_df = train_test_split(
            df, test_size=test_ratio + val_ratio, random_state=seed
        )
        relative_val = val_ratio / (test_ratio + val_ratio)
        val_df, test_df = train_test_split(
            temp_df, test_size=1 - relative_val, random_state=seed
        )
    else:
        train_df, test_df = train_test_split(
            df, test_size=test_ratio, random_state=seed
        )
        val_df = None
    
    return train_df, test_df, val_df


def temporal_split(df: pd.DataFrame,
                   test_ratio: float = 0.2,
                   val_ratio: float = 0.0,
                   timestamp_col: str = 'timestamp') -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Time-based split of data
    
    Args:
        df: DataFrame with interactions
        test_ratio: Proportion for test set
        val_ratio: Proportion for validation set
        timestamp_col: Name of timestamp column
        
    Returns:
        train_df, test_df, val_df (optional)
    """
    df = df.sort_values(timestamp_col)
    n = len(df)
    
    if val_ratio > 0:
        train_end = int(n * (1 - test_ratio - val_ratio))
        val_end = int(n * (1 - test_ratio))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
    else:
        train_end = int(n * (1 - test_ratio))
        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:]
        val_df = None
    
    return train_df, test_df, val_df


def leave_one_out_split(df: pd.DataFrame,
                        user_col: str = 'user_id',
                        timestamp_col: str = 'timestamp') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leave-one-out split (last item per user for testing)
    
    Args:
        df: DataFrame with interactions
        user_col: Name of user column
        timestamp_col: Name of timestamp column
        
    Returns:
        train_df, test_df
    """
    df = df.sort_values([user_col, timestamp_col])
    
    # Get last item for each user
    test_indices = df.groupby(user_col).tail(1).index
    
    test_df = df.loc[test_indices]
    train_df = df.drop(test_indices)
    
    return train_df, test_df


def build_user_item_matrix(user_ids: np.ndarray,
                           item_ids: np.ndarray,
                           ratings: np.ndarray,
                           num_users: int,
                           num_items: int) -> np.ndarray:
    """
    Build user-item interaction matrix
    
    Args:
        user_ids: User ID array
        item_ids: Item ID array
        ratings: Rating array
        num_users: Number of users
        num_items: Number of items
        
    Returns:
        User-item matrix [num_users x num_items]
    """
    matrix = np.zeros((num_users, num_items))
    
    for user, item, rating in zip(user_ids, item_ids, ratings):
        matrix[user, item] = rating
    
    return matrix


def build_user_history(user_ids: np.ndarray,
                       item_ids: np.ndarray,
                       timestamps: Optional[np.ndarray] = None) -> Dict[int, List[int]]:
    """
    Build user interaction history
    
    Args:
        user_ids: User ID array
        item_ids: Item ID array
        timestamps: Optional timestamp array for ordering
        
    Returns:
        Dictionary mapping user_id -> list of item_ids
    """
    if timestamps is not None:
        # Sort by timestamp
        sorted_indices = np.argsort(timestamps)
        user_ids = user_ids[sorted_indices]
        item_ids = item_ids[sorted_indices]
    
    user_history = defaultdict(list)
    
    for user, item in zip(user_ids, item_ids):
        user_history[user].append(item)
    
    return dict(user_history)


def compute_item_popularity(item_ids: np.ndarray) -> Dict[int, int]:
    """
    Compute item popularity (interaction counts)
    
    Args:
        item_ids: Item ID array
        
    Returns:
        Dictionary mapping item_id -> count
    """
    unique, counts = np.unique(item_ids, return_counts=True)
    return dict(zip(unique, counts))


def filter_by_frequency(df: pd.DataFrame,
                        user_col: str = 'user_id',
                        item_col: str = 'item_id',
                        min_user_freq: int = 5,
                        min_item_freq: int = 5) -> pd.DataFrame:
    """
    Filter interactions by minimum frequency
    
    Args:
        df: DataFrame with interactions
        user_col: User column name
        item_col: Item column name
        min_user_freq: Minimum interactions per user
        min_item_freq: Minimum interactions per item
        
    Returns:
        Filtered DataFrame
    """
    while True:
        user_counts = df[user_col].value_counts()
        item_counts = df[item_col].value_counts()
        
        valid_users = user_counts[user_counts >= min_user_freq].index
        valid_items = item_counts[item_counts >= min_item_freq].index
        
        new_df = df[df[user_col].isin(valid_users) & df[item_col].isin(valid_items)]
        
        if len(new_df) == len(df):
            break
        
        df = new_df
    
    return df