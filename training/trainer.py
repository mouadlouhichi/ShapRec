"""
Unified Trainer for all recommendation models
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Optional, Any, Callable
from pathlib import Path
from tqdm import tqdm
import time

from .losses import BPRLoss
from .optimizers import get_optimizer, get_scheduler
from .early_stopping import EarlyStopping
from data import create_data_loaders
from utils import get_logger, Timer


logger = get_logger(__name__)


class Trainer:
    """
    Unified trainer for recommendation models
    
    Supports:
    - Multiple loss functions
    - Learning rate scheduling
    - Early stopping
    - Gradient clipping
    - Mixed precision training
    - Logging and checkpointing
    """
    
    def __init__(self,
                 model: nn.Module,
                 data,
                 device: str = 'cuda',
                 config: Optional[Any] = None):
        """
        Args:
            model: PyTorch model
            data: RecommendationData object
            device: Device to train on
            config: Training configuration
        """
        self.model = model.to(device)
        self.data = data
        self.device = device
        self.config = config or self._default_config()
        
        # Setup data loaders
        self.train_loader, self.val_loader = create_data_loaders(
            data,
            batch_size=self.config.batch_size,
            num_negatives=getattr(self.config, 'num_negatives', 4)
        )
        
        # Setup optimizer
        self.optimizer = get_optimizer(
            self.model.parameters(),
            self.config.optimizer if hasattr(self.config, 'optimizer') else 'adam',
            self.config.learning_rate,
            weight_decay=getattr(self.config, 'weight_decay', 1e-5)
        )
        
        # Setup scheduler
        self.scheduler = get_scheduler(
            self.optimizer,
            getattr(self.config, 'scheduler', 'cosine'),
            self.config.epochs,
            warmup_epochs=getattr(self.config, 'warmup_epochs', 0)
        )
        
        # Setup loss
        self.criterion = self._get_loss_function()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=getattr(self.config, 'patience', 10),
            mode='max'
        )
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0
        self.training_history = []
    
    def _default_config(self):
        """Default training configuration"""
        class DefaultConfig:
            batch_size = 1024
            learning_rate = 0.001
            epochs = 100
            patience = 10
            optimizer = 'adam'
            scheduler = 'cosine'
            weight_decay = 1e-5
            gradient_clip = 1.0
            num_negatives = 4
        return DefaultConfig()
    
    def _get_loss_function(self):
        """Get loss function based on model type"""
        loss_type = getattr(self.config, 'loss', 'bpr')
        
        if loss_type == 'bpr':
            return BPRLoss()
        elif loss_type == 'bce':
            return nn.BCEWithLogitsLoss()
        elif loss_type == 'mse':
            return nn.MSELoss()
        else:
            return BPRLoss()
    
    def train(self, max_epochs: Optional[int] = None) -> Dict[str, float]:
        """
        Full training loop
        
        Args:
            max_epochs: Override config epochs
            
        Returns:
            Dictionary of final metrics
        """
        epochs = max_epochs or self.config.epochs
        
        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Model: {self.model.__class__.__name__}")
        logger.info(f"Device: {self.device}")
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Training
            train_loss = self._train_epoch()
            
            # Validation
            val_metrics = self._validate()
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step()
            
            # Logging
            lr = self.optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Loss: {train_loss:.4f} - "
                f"Val NDCG@10: {val_metrics.get('ndcg@10', 0):.4f} - "
                f"LR: {lr:.6f}"
            )
            
            # Save history
            self.training_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_metrics': val_metrics,
                'lr': lr
            })
            
            # Early stopping
            if self.early_stopping(val_metrics.get('ndcg@10', 0)):
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
            
            # Save best model
            if val_metrics.get('ndcg@10', 0) > self.best_metric:
                self.best_metric = val_metrics.get('ndcg@10', 0)
                self.save_checkpoint('best_model.pt')
        
        return val_metrics
    
    def _train_epoch(self) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}", leave=False):
            # Move to device
            user = batch['user'].to(self.device)
            pos_item = batch['pos_item'].to(self.device)
            neg_items = batch['neg_items'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            if hasattr(self.model, 'forward') and 'neg_item_ids' in self.model.forward.__code__.co_varnames:
                # Model expects negative items
                output = self.model(user, pos_item, neg_items[:, 0])
                loss = output.loss
            else:
                # Standard forward
                pos_scores = self.model.predict(user, pos_item)
                neg_scores = self.model.predict(
                    user.unsqueeze(1).expand(-1, neg_items.size(1)).reshape(-1),
                    neg_items.reshape(-1)
                ).reshape(-1, neg_items.size(1)).mean(dim=1)
                
                loss = self.criterion(pos_scores, neg_scores)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if hasattr(self.config, 'gradient_clip') and self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.gradient_clip
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _validate(self) -> Dict[str, float]:
        """Validate model"""
        from evaluation import MetricsCalculator
        
        self.model.eval()
        metrics_calc = MetricsCalculator(
            metrics=['ndcg', 'recall', 'hit_rate'],
            top_k_list=[10, 20]
        )
        
        all_metrics = []
        
        with torch.no_grad():
            # Sample users for validation
            test_users = list(self.data.test_set.keys())[:1000]
            
            for user_id in test_users:
                if user_id not in self.data.test_set:
                    continue
                
                ground_truth = set(self.data.test_set[user_id])
                exclude = list(self.data.user_history.get(user_id, []))
                
                try:
                    recs = self.model.recommend(user_id, top_k=20, exclude_items=exclude)
                    ranked_items = [item for item, _ in recs]
                    
                    user_metrics = metrics_calc.compute_metrics(ranked_items, ground_truth)
                    all_metrics.append(user_metrics)
                except Exception as e:
                    continue
        
        if len(all_metrics) == 0:
            return {'ndcg@10': 0, 'recall@10': 0, 'hit_rate@10': 0}
        
        return metrics_calc.aggregate_metrics(all_metrics)
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'training_history': self.training_history
        }
        
        save_path = Path('saved_models') / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        load_path = Path('saved_models') / filename
        
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {load_path}")
        
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        self.training_history = checkpoint['training_history']