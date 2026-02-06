"""
Optimizer and scheduler utilities
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, StepLR, ExponentialLR, 
    ReduceLROnPlateau, OneCycleLR, LinearLR
)
from typing import Optional, Iterator
import math


def get_optimizer(parameters: Iterator,
                  optimizer_type: str = 'adam',
                  learning_rate: float = 0.001,
                  weight_decay: float = 1e-5,
                  momentum: float = 0.9,
                  **kwargs) -> optim.Optimizer:
    """
    Get optimizer by name
    
    Args:
        parameters: Model parameters
        optimizer_type: Type of optimizer
        learning_rate: Learning rate
        weight_decay: L2 regularization
        momentum: Momentum (for SGD)
        
    Returns:
        Optimizer instance
    """
    optimizer_type = optimizer_type.lower()
    
    if optimizer_type == 'adam':
        return optim.Adam(
            parameters, 
            lr=learning_rate, 
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999))
        )
    
    elif optimizer_type == 'adamw':
        return optim.AdamW(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999))
        )
    
    elif optimizer_type == 'sgd':
        return optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=kwargs.get('nesterov', True)
        )
    
    elif optimizer_type == 'rmsprop':
        return optim.RMSprop(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=momentum
        )
    
    elif optimizer_type == 'adagrad':
        return optim.Adagrad(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay
        )
    
    elif optimizer_type == 'sparse_adam':
        return optim.SparseAdam(
            parameters,
            lr=learning_rate,
            betas=kwargs.get('betas', (0.9, 0.999))
        )
    
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")


def get_scheduler(optimizer: optim.Optimizer,
                  scheduler_type: str = 'cosine',
                  epochs: int = 100,
                  warmup_epochs: int = 0,
                  min_lr: float = 1e-6,
                  **kwargs):
    """
    Get learning rate scheduler
    
    Args:
        optimizer: Optimizer instance
        scheduler_type: Type of scheduler
        epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate
        
    Returns:
        Scheduler instance or None
    """
    scheduler_type = scheduler_type.lower()
    
    if scheduler_type == 'none' or scheduler_type is None:
        return None
    
    elif scheduler_type == 'cosine':
        if warmup_epochs > 0:
            return WarmupCosineScheduler(
                optimizer, warmup_epochs, epochs, min_lr
            )
        return CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
    
    elif scheduler_type == 'step':
        step_size = kwargs.get('step_size', epochs // 3)
        gamma = kwargs.get('gamma', 0.1)
        return StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        return ExponentialLR(optimizer, gamma=gamma)
    
    elif scheduler_type == 'plateau':
        return ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5,
            min_lr=min_lr
        )
    
    elif scheduler_type == 'linear':
        return LinearLR(
            optimizer, 
            start_factor=1.0,
            end_factor=min_lr / optimizer.param_groups[0]['lr'],
            total_iters=epochs
        )
    
    elif scheduler_type == 'onecycle':
        steps_per_epoch = kwargs.get('steps_per_epoch', 100)
        return OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]['lr'],
            epochs=epochs,
            steps_per_epoch=steps_per_epoch
        )
    
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")


class WarmupCosineScheduler:
    """
    Learning rate scheduler with linear warmup and cosine decay
    """
    
    def __init__(self, optimizer: optim.Optimizer,
                 warmup_epochs: int,
                 total_epochs: int,
                 min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
    
    def step(self):
        """Update learning rate"""
        self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            warmup_factor = self.current_epoch / self.warmup_epochs
            lrs = [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Cosine decay
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            
            lrs = [
                self.min_lr + (base_lr - self.min_lr) * cosine_factor
                for base_lr in self.base_lrs
            ]
        
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group['lr'] = lr
    
    def state_dict(self):
        return {
            'current_epoch': self.current_epoch,
            'base_lrs': self.base_lrs
        }
    
    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict['current_epoch']
        self.base_lrs = state_dict['base_lrs']


class WarmupLinearScheduler:
    """Linear warmup followed by linear decay"""
    
    def __init__(self, optimizer: optim.Optimizer,
                 warmup_epochs: int,
                 total_epochs: int,
                 min_lr: float = 0):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            warmup_factor = self.current_epoch / self.warmup_epochs
            lrs = [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            linear_factor = 1 - progress
            
            lrs = [
                self.min_lr + (base_lr - self.min_lr) * linear_factor
                for base_lr in self.base_lrs
            ]
        
        for param_group, lr in zip(self.optimizer.param_groups, lrs):
            param_group['lr'] = lr