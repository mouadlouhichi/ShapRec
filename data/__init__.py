"""
Data loading module for ShapleyRec
Supports multiple recommendation datasets
"""

from .base_loader import BaseDataLoader, RecommendationData, DatasetInfo
from .movielens_loader import MovieLensLoader
from .amazon_loader import AmazonLoader
from .data_utils import (
    create_data_loaders,
    negative_sampling,
    leave_one_out_split,
    temporal_split,
    random_split
)

# Optional loaders
try:
    from .yelp_loader import YelpLoader
except ImportError:
    YelpLoader = None

try:
    from .gowalla_loader import GowallaLoader
except ImportError:
    GowallaLoader = None

try:
    from .netflix_loader import NetflixLoader
except ImportError:
    NetflixLoader = None


AVAILABLE_DATASETS = {
    'ml-100k': lambda data_dir: MovieLensLoader(data_dir, 'ml-100k'),
    'ml-1m': lambda data_dir: MovieLensLoader(data_dir, 'ml-1m'),
    'ml-10m': lambda data_dir: MovieLensLoader(data_dir, 'ml-10m'),
    'ml-25m': lambda data_dir: MovieLensLoader(data_dir, 'ml-25m'),
    'amazon-books': lambda data_dir: AmazonLoader(data_dir, 'books'),
    'amazon-electronics': lambda data_dir: AmazonLoader(data_dir, 'electronics'),
    'amazon-movies': lambda data_dir: AmazonLoader(data_dir, 'movies'),
    'amazon-music': lambda data_dir: AmazonLoader(data_dir, 'music'),
}

if YelpLoader:
    AVAILABLE_DATASETS['yelp'] = lambda data_dir: YelpLoader(data_dir)

if GowallaLoader:
    AVAILABLE_DATASETS['gowalla'] = lambda data_dir: GowallaLoader(data_dir)

if NetflixLoader:
    AVAILABLE_DATASETS['netflix'] = lambda data_dir: NetflixLoader(data_dir)


def get_data_loader(dataset_name: str, data_dir: str, **kwargs):
    """
    Factory function to get appropriate data loader
    
    Args:
        dataset_name: Name of dataset
        data_dir: Directory for data storage
        **kwargs: Additional arguments for loader
        
    Returns:
        DataLoader instance
    """
    dataset_key = dataset_name.lower()
    
    if dataset_key not in AVAILABLE_DATASETS:
        available = list(AVAILABLE_DATASETS.keys())
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
    
    return AVAILABLE_DATASETS[dataset_key](data_dir)


def load_dataset(dataset_name: str, data_dir: str, **kwargs) -> RecommendationData:
    """
    Convenience function to load a dataset
    
    Args:
        dataset_name: Name of dataset
        data_dir: Directory for data storage
        **kwargs: Loading parameters
        
    Returns:
        RecommendationData object
    """
    loader = get_data_loader(dataset_name, data_dir)
    return loader.load(**kwargs)


__all__ = [
    'BaseDataLoader', 'RecommendationData', 'DatasetInfo',
    'MovieLensLoader', 'AmazonLoader', 'YelpLoader', 'GowallaLoader', 'NetflixLoader',
    'get_data_loader', 'load_dataset', 'create_data_loaders',
    'negative_sampling', 'leave_one_out_split', 'temporal_split', 'random_split',
    'AVAILABLE_DATASETS'
]