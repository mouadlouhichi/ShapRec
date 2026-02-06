"""
Fairness metrics for recommendation systems
"""

import numpy as np
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict


def gini_coefficient(values: np.ndarray) -> float:
    """
    Compute Gini coefficient for measuring inequality
    
    Args:
        values: Array of values (e.g., exposure per provider)
        
    Returns:
        Gini coefficient (0 = perfect equality, 1 = maximum inequality)
    """
    if len(values) == 0:
        return 0.0
    
    values = np.array(values, dtype=float)
    values = values[values > 0]  # Remove zeros
    
    if len(values) == 0:
        return 0.0
    
    sorted_values = np.sort(values)
    n = len(sorted_values)
    cumsum = np.cumsum(sorted_values)
    
    return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n


def exposure_disparity(actual_exposure: Dict[int, float],
                       target_exposure: Dict[int, float]) -> float:
    """
    Compute disparity between actual and target exposure distributions
    
    Args:
        actual_exposure: Dict mapping entity -> actual exposure
        target_exposure: Dict mapping entity -> target exposure
        
    Returns:
        Total variation distance (0 to 1)
    """
    all_entities = set(actual_exposure.keys()) | set(target_exposure.keys())
    
    disparity = 0.0
    for entity in all_entities:
        actual = actual_exposure.get(entity, 0.0)
        target = target_exposure.get(entity, 0.0)
        disparity += abs(actual - target)
    
    return disparity / 2  # Normalize to [0, 1]


def demographic_parity(predictions: Dict[int, float],
                       group_membership: Dict[int, int]) -> Dict[str, float]:
    """
    Compute demographic parity metrics
    
    Args:
        predictions: Dict mapping user -> prediction score
        group_membership: Dict mapping user -> group ID
        
    Returns:
        Dictionary with demographic parity metrics
    """
    group_predictions = defaultdict(list)
    
    for user, pred in predictions.items():
        group = group_membership.get(user, 0)
        group_predictions[group].append(pred)
    
    group_means = {g: np.mean(preds) for g, preds in group_predictions.items()}
    
    if len(group_means) < 2:
        return {'disparity': 0.0, 'ratio': 1.0}
    
    means = list(group_means.values())
    max_disparity = max(means) - min(means)
    ratio = min(means) / (max(means) + 1e-8)
    
    return {
        'disparity': max_disparity,
        'ratio': ratio,
        'group_means': group_means
    }


def equal_opportunity(recommendations: Dict[int, List[int]],
                      ground_truth: Dict[int, Set[int]],
                      group_membership: Dict[int, int],
                      k: int = 10) -> Dict[str, float]:
    """
    Compute equal opportunity (equal true positive rates across groups)
    
    Args:
        recommendations: Dict mapping user -> recommended items
        ground_truth: Dict mapping user -> relevant items
        group_membership: Dict mapping user -> group ID
        k: Cutoff for recommendations
        
    Returns:
        Dictionary with equal opportunity metrics
    """
    group_tpr = defaultdict(list)
    
    for user, recs in recommendations.items():
        if user not in ground_truth:
            continue
        
        relevant = ground_truth[user]
        if len(relevant) == 0:
            continue
        
        group = group_membership.get(user, 0)
        
        # True positive rate at k
        hits = len(set(recs[:k]) & relevant)
        tpr = hits / len(relevant)
        
        group_tpr[group].append(tpr)
    
    group_means = {g: np.mean(tprs) for g, tprs in group_tpr.items()}
    
    if len(group_means) < 2:
        return {'disparity': 0.0, 'ratio': 1.0}
    
    means = list(group_means.values())
    
    return {
        'disparity': max(means) - min(means),
        'ratio': min(means) / (max(means) + 1e-8),
        'group_tpr': group_means
    }


def calibration_error(recommendations: List[List[int]],
                      item_categories: Dict[int, str],
                      user_preferences: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    """
    Compute calibration error between recommendations and user preferences
    
    Args:
        recommendations: List of recommendation lists
        item_categories: Dict mapping item -> category
        user_preferences: Dict mapping user -> category preference distribution
        
    Returns:
        Dictionary with calibration metrics
    """
    miscalibrations = []
    
    for user_id, recs in enumerate(recommendations):
        if user_id not in user_preferences:
            continue
        
        target_dist = user_preferences[user_id]
        
        # Compute recommended category distribution
        rec_dist = defaultdict(float)
        for item in recs:
            if item in item_categories:
                cat = item_categories[item]
                rec_dist[cat] += 1.0 / len(recs)
        
        # KL divergence
        kl = 0.0
        for cat, target_prob in target_dist.items():
            rec_prob = rec_dist.get(cat, 1e-10)
            if target_prob > 0:
                kl += target_prob * np.log(target_prob / rec_prob)
        
        miscalibrations.append(kl)
    
    return {
        'mean_kl': np.mean(miscalibrations) if miscalibrations else 0.0,
        'max_kl': max(miscalibrations) if miscalibrations else 0.0,
        'std_kl': np.std(miscalibrations) if miscalibrations else 0.0
    }


def envy_freeness(utilities: Dict[int, Dict[int, float]],
                  allocations: Dict[int, List[int]]) -> Dict[str, float]:
    """
    Compute envy-freeness metrics
    
    An allocation is envy-free if no agent prefers another agent's allocation.
    
    Args:
        utilities: Dict mapping user -> (item -> utility)
        allocations: Dict mapping user -> allocated items
        
    Returns:
        Dictionary with envy-freeness metrics
    """
    users = list(allocations.keys())
    n_users = len(users)
    
    if n_users < 2:
        return {'envy_free': True, 'envy_count': 0, 'max_envy': 0.0}
    
    envy_count = 0
    max_envy = 0.0
    
    for user_i in users:
        user_utility = utilities.get(user_i, {})
        
        # Utility from own allocation
        own_utility = sum(user_utility.get(item, 0) for item in allocations[user_i])
        
        for user_j in users:
            if user_i == user_j:
                continue
            
            # Utility from other's allocation
            other_utility = sum(user_utility.get(item, 0) for item in allocations[user_j])
            
            envy = other_utility - own_utility
            if envy > 0:
                envy_count += 1
                max_envy = max(max_envy, envy)
    
    return {
        'envy_free': envy_count == 0,
        'envy_count': envy_count,
        'envy_ratio': envy_count / (n_users * (n_users - 1)),
        'max_envy': max_envy
    }


def proportional_fairness(exposures: Dict[int, float],
                          merits: Dict[int, float]) -> Dict[str, float]:
    """
    Compute proportional fairness metrics
    
    Exposure should be proportional to merit/quality.
    
    Args:
        exposures: Dict mapping entity -> exposure
        merits: Dict mapping entity -> merit/quality score
        
    Returns:
        Dictionary with proportional fairness metrics
    """
    entities = set(exposures.keys()) & set(merits.keys())
    
    if len(entities) == 0:
        return {'proportional': True, 'max_deviation': 0.0}
    
    # Normalize to distributions
    total_exposure = sum(exposures[e] for e in entities)
    total_merit = sum(merits[e] for e in entities)
    
    if total_exposure == 0 or total_merit == 0:
        return {'proportional': True, 'max_deviation': 0.0}
    
    deviations = []
    for entity in entities:
        exp_share = exposures[entity] / total_exposure
        merit_share = merits[entity] / total_merit
        
        deviation = abs(exp_share - merit_share)
        deviations.append(deviation)
    
    return {
        'proportional': max(deviations) < 0.1,  # Threshold
        'max_deviation': max(deviations),
        'mean_deviation': np.mean(deviations),
        'total_variation': sum(deviations) / 2
    }


def provider_fairness(recommendations: List[List[int]],
                      item_to_provider: Dict[int, int]) -> Dict[str, float]:
    """
    Compute comprehensive provider fairness metrics
    
    Args:
        recommendations: List of recommendation lists
        item_to_provider: Dict mapping item -> provider
        
    Returns:
        Dictionary with provider fairness metrics
    """
    provider_exposure = defaultdict(float)
    total_exposure = 0.0
    
    for recs in recommendations:
        for rank, item in enumerate(recs):
            # Exposure with position bias (DCG-style)
            exposure = 1.0 / np.log2(rank + 2)
            
            provider = item_to_provider.get(item, -1)
            provider_exposure[provider] += exposure
            total_exposure += exposure
    
    # Normalize
    if total_exposure > 0:
        for provider in provider_exposure:
            provider_exposure[provider] /= total_exposure
    
    exposures = np.array(list(provider_exposure.values()))
    
    return {
        'gini': gini_coefficient(exposures),
        'min_exposure': float(exposures.min()) if len(exposures) > 0 else 0.0,
        'max_exposure': float(exposures.max()) if len(exposures) > 0 else 0.0,
        'std_exposure': float(exposures.std()) if len(exposures) > 0 else 0.0,
        'num_providers': len(provider_exposure),
        'provider_exposures': dict(provider_exposure)
    }


def aggregate_fairness_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate fairness metrics across multiple evaluations"""
    if not metrics_list:
        return {}
    
    aggregated = defaultdict(list)
    
    for metrics in metrics_list:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                aggregated[key].append(value)
    
    return {
        key: {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': min(values),
            'max': max(values)
        }
        for key, values in aggregated.items()
    }