"""
Model Factory for creating recommendation models
"""

from typing import Dict, Any, Optional
import torch.nn as nn

from .traditional import PopularityRecommender, ItemKNN, UserKNN, BPRMF, SVDPlusPlus
from .neural import GMF, MLP, NeuMF, VAECF, AutoRec
from .graph import LightGCN, NGCF, GCCF
from .sequential import SASRec, BERT4Rec, GRU4Rec, Caser
from .explainable import ShapleyRec


# Model registry
MODEL_REGISTRY = {
    # Traditional
    'pop': PopularityRecommender,
    'popularity': PopularityRecommender,
    'itemknn': ItemKNN,
    'userknn': UserKNN,
    'bpr-mf': BPRMF,
    'bprmf': BPRMF,
    'svd++': SVDPlusPlus,
    'svdpp': SVDPlusPlus,
    
    # Neural
    'gmf': GMF,
    'mlp': MLP,
    'neumf': NeuMF,
    'ncf': NeuMF,
    'vae-cf': VAECF,
    'vaecf': VAECF,
    'autorec': AutoRec,
    
    # Graph
    'lightgcn': LightGCN,
    'ngcf': NGCF,
    'gccf': GCCF,
    
    # Sequential
    'sasrec': SASRec,
    'bert4rec': BERT4Rec,
    'gru4rec': GRU4Rec,
    'caser': Caser,
    
    # Explainable (ours)
    'shapleyrec': ShapleyRec,
}


def get_model(model_name: str,
              num_users: int,
              num_items: int,
              **kwargs) -> nn.Module:
    """
    Factory function to create a recommendation model
    
    Args:
        model_name: Name of the model
        num_users: Number of users
        num_items: Number of items
        **kwargs: Model-specific parameters
        
    Returns:
        Model instance
    """
    model_name_lower = model_name.lower().replace('_', '-')
    
    if model_name_lower not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {available}"
        )
    
    model_class = MODEL_REGISTRY[model_name_lower]
    
    return model_class(num_users=num_users, num_items=num_items, **kwargs)


def get_available_models() -> Dict[str, str]:
    """Get dictionary of available models with descriptions"""
    descriptions = {
        'pop': 'Popularity-based (non-personalized baseline)',
        'itemknn': 'Item-based K-Nearest Neighbors',
        'userknn': 'User-based K-Nearest Neighbors',
        'bpr-mf': 'Bayesian Personalized Ranking Matrix Factorization',
        'svd++': 'SVD++ with implicit feedback',
        'gmf': 'Generalized Matrix Factorization',
        'mlp': 'Multi-Layer Perceptron for CF',
        'neumf': 'Neural Matrix Factorization (NCF)',
        'vae-cf': 'Variational Autoencoder for CF',
        'autorec': 'Autoencoder-based CF',
        'lightgcn': 'Light Graph Convolution Network',
        'ngcf': 'Neural Graph Collaborative Filtering',
        'gccf': 'Graph Convolution CF',
        'sasrec': 'Self-Attentive Sequential Recommendation',
        'bert4rec': 'BERT for Sequential Recommendation',
        'gru4rec': 'GRU-based Sequential Recommendation',
        'caser': 'Convolutional Sequence Embedding',
        'shapleyrec': 'Shapley Value-based Explainable Recommendation (Ours)',
    }
    return descriptions


def get_model_type(model_name: str) -> str:
    """Get the type/category of a model"""
    model_name_lower = model_name.lower().replace('_', '-')
    
    traditional = ['pop', 'popularity', 'itemknn', 'userknn', 'bpr-mf', 'bprmf', 'svd++', 'svdpp']
    neural = ['gmf', 'mlp', 'neumf', 'ncf', 'vae-cf', 'vaecf', 'autorec']
    graph = ['lightgcn', 'ngcf', 'gccf']
    sequential = ['sasrec', 'bert4rec', 'gru4rec', 'caser']
    explainable = ['shapleyrec']
    
    if model_name_lower in traditional:
        return 'traditional'
    elif model_name_lower in neural:
        return 'neural'
    elif model_name_lower in graph:
        return 'graph'
    elif model_name_lower in sequential:
        return 'sequential'
    elif model_name_lower in explainable:
        return 'explainable'
    else:
        return 'unknown'