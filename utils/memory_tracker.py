"""
Memory tracking utilities
"""

import gc
import sys
import tracemalloc
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from contextlib import contextmanager

import torch


@dataclass
class MemorySnapshot:
    """Snapshot of memory usage"""
    cpu_current: float  # Current CPU memory in GB
    cpu_peak: float     # Peak CPU memory in GB
    gpu_current: float  # Current GPU memory in GB
    gpu_peak: float     # Peak GPU memory in GB
    gpu_cached: float   # Cached GPU memory in GB


def get_gpu_memory_usage() -> Dict[str, float]:
    """
    Get current GPU memory usage
    
    Returns:
        Dictionary with memory statistics in GB
    """
    if not torch.cuda.is_available():
        return {'allocated': 0, 'cached': 0, 'max_allocated': 0}
    
    return {
        'allocated': torch.cuda.memory_allocated() / (1024**3),
        'cached': torch.cuda.memory_reserved() / (1024**3),
        'max_allocated': torch.cuda.max_memory_allocated() / (1024**3)
    }


def get_cpu_memory_usage() -> Dict[str, float]:
    """
    Get current CPU memory usage
    
    Returns:
        Dictionary with memory statistics in GB
    """
    import psutil
    
    process = psutil.Process()
    mem_info = process.memory_info()
    
    return {
        'rss': mem_info.rss / (1024**3),  # Resident Set Size
        'vms': mem_info.vms / (1024**3),  # Virtual Memory Size
        'percent': process.memory_percent()
    }


class MemoryTracker:
    """
    Track memory usage during execution
    
    Usage:
        tracker = MemoryTracker()
        tracker.start()
        
        # ... code ...
        
        tracker.snapshot('after_data_loading')
        
        # ... more code ...
        
        tracker.snapshot('after_training')
        tracker.stop()
        
        print(tracker.summary())
    """
    
    def __init__(self, track_gpu: bool = True, track_cpu: bool = True):
        self.track_gpu = track_gpu and torch.cuda.is_available()
        self.track_cpu = track_cpu
        
        self.snapshots: Dict[str, MemorySnapshot] = {}
        self._is_tracking = False
    
    def start(self):
        """Start memory tracking"""
        if self._is_tracking:
            return
        
        self._is_tracking = True
        
        # Start CPU tracking
        if self.track_cpu:
            tracemalloc.start()
        
        # Reset GPU stats
        if self.track_gpu:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        
        # Take initial snapshot
        self.snapshot('start')
    
    def stop(self):
        """Stop memory tracking"""
        if not self._is_tracking:
            return
        
        self.snapshot('end')
        
        if self.track_cpu:
            tracemalloc.stop()
        
        self._is_tracking = False
    
    def snapshot(self, name: str):
        """Take a memory snapshot"""
        cpu_current, cpu_peak = 0.0, 0.0
        gpu_current, gpu_peak, gpu_cached = 0.0, 0.0, 0.0
        
        if self.track_cpu and tracemalloc.is_tracing():
            current, peak = tracemalloc.get_traced_memory()
            cpu_current = current / (1024**3)
            cpu_peak = peak / (1024**3)
        
        if self.track_gpu:
            gpu_current = torch.cuda.memory_allocated() / (1024**3)
            gpu_peak = torch.cuda.max_memory_allocated() / (1024**3)
            gpu_cached = torch.cuda.memory_reserved() / (1024**3)
        
        self.snapshots[name] = MemorySnapshot(
            cpu_current=cpu_current,
            cpu_peak=cpu_peak,
            gpu_current=gpu_current,
            gpu_peak=gpu_peak,
            gpu_cached=gpu_cached
        )
    
    def get_snapshot(self, name: str) -> Optional[MemorySnapshot]:
        """Get a specific snapshot"""
        return self.snapshots.get(name)
    
    def get_diff(self, name1: str, name2: str) -> Dict[str, float]:
        """Get difference between two snapshots"""
        snap1 = self.snapshots.get(name1)
        snap2 = self.snapshots.get(name2)
        
        if snap1 is None or snap2 is None:
            return {}
        
        return {
            'cpu_diff': snap2.cpu_current - snap1.cpu_current,
            'gpu_diff': snap2.gpu_current - snap1.gpu_current
        }
    
    def summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of all snapshots"""
        return {
            name: {
                'cpu_current_gb': snap.cpu_current,
                'cpu_peak_gb': snap.cpu_peak,
                'gpu_current_gb': snap.gpu_current,
                'gpu_peak_gb': snap.gpu_peak,
                'gpu_cached_gb': snap.gpu_cached
            }
            for name, snap in self.snapshots.items()
        }
    
    def print_summary(self):
        """Print formatted summary"""
        print("\n" + "="*60)
        print("MEMORY USAGE SUMMARY")
        print("="*60)
        
        for name, snap in self.snapshots.items():
            print(f"\n{name}:")
            if self.track_cpu:
                print(f"  CPU: {snap.cpu_current:.3f} GB (peak: {snap.cpu_peak:.3f} GB)")
            if self.track_gpu:
                print(f"  GPU: {snap.gpu_current:.3f} GB (peak: {snap.gpu_peak:.3f} GB)")
                print(f"  GPU Cached: {snap.gpu_cached:.3f} GB")
    
    @contextmanager
    def track_section(self, name: str):
        """Context manager for tracking a code section"""
        start_name = f"{name}_start"
        end_name = f"{name}_end"
        
        self.snapshot(start_name)
        try:
            yield
        finally:
            self.snapshot(end_name)
    
    def reset(self):
        """Reset tracker"""
        self.snapshots.clear()
        
        if self.track_gpu:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()


def clear_memory():
    """Clear unused memory"""
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_tensor_memory(tensor: torch.Tensor) -> float:
    """Get memory usage of a tensor in MB"""
    return tensor.element_size() * tensor.nelement() / (1024**2)


def log_memory_usage(logger=None, prefix: str = ""):
    """Log current memory usage"""
    msg = prefix
    
    if torch.cuda.is_available():
        gpu_mem = get_gpu_memory_usage()
        msg += f"GPU: {gpu_mem['allocated']:.2f}GB allocated, "
        msg += f"{gpu_mem['cached']:.2f}GB cached | "
    
    try:
        cpu_mem = get_cpu_memory_usage()
        msg += f"CPU: {cpu_mem['rss']:.2f}GB RSS, {cpu_mem['percent']:.1f}%"
    except:
        pass
    
    if logger:
        logger.info(msg)
    else:
        print(msg)