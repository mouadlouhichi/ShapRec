"""
Timing utilities for performance measurement
"""

import time
from typing import Dict, List, Optional, Callable
from contextlib import contextmanager
from collections import defaultdict
import statistics


class Timer:
    """
    Context manager for timing code blocks
    
    Usage:
        with Timer() as t:
            # code to time
        print(f"Elapsed: {t.elapsed:.4f}s")
    """
    
    def __init__(self, name: Optional[str] = None, verbose: bool = False):
        self.name = name
        self.verbose = verbose
        self.start_time = None
        self.end_time = None
        self.elapsed = 0.0
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time
        
        if self.verbose:
            name = f"[{self.name}] " if self.name else ""
            print(f"{name}Elapsed time: {self.elapsed:.4f}s")
    
    def reset(self):
        """Reset timer"""
        self.start_time = None
        self.end_time = None
        self.elapsed = 0.0


class TimeTracker:
    """
    Track timing across multiple operations
    
    Usage:
        tracker = TimeTracker()
        
        with tracker.track('data_loading'):
            # load data
        
        with tracker.track('training'):
            # train model
        
        print(tracker.summary())
    """
    
    def __init__(self):
        self.timings: Dict[str, List[float]] = defaultdict(list)
        self._active_timers: Dict[str, float] = {}
    
    @contextmanager
    def track(self, name: str):
        """Track time for a named operation"""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.timings[name].append(elapsed)
    
    def start(self, name: str):
        """Start a timer"""
        self._active_timers[name] = time.perf_counter()
    
    def stop(self, name: str) -> float:
        """Stop a timer and record elapsed time"""
        if name not in self._active_timers:
            raise ValueError(f"Timer '{name}' was not started")
        
        elapsed = time.perf_counter() - self._active_timers[name]
        self.timings[name].append(elapsed)
        del self._active_timers[name]
        
        return elapsed
    
    def get_total(self, name: str) -> float:
        """Get total time for an operation"""
        return sum(self.timings.get(name, []))
    
    def get_mean(self, name: str) -> float:
        """Get mean time for an operation"""
        times = self.timings.get(name, [])
        return statistics.mean(times) if times else 0.0
    
    def get_std(self, name: str) -> float:
        """Get standard deviation of times"""
        times = self.timings.get(name, [])
        return statistics.stdev(times) if len(times) > 1 else 0.0
    
    def get_count(self, name: str) -> int:
        """Get number of times operation was tracked"""
        return len(self.timings.get(name, []))
    
    def summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of all tracked operations"""
        summary = {}
        
        for name, times in self.timings.items():
            summary[name] = {
                'total': sum(times),
                'mean': statistics.mean(times) if times else 0,
                'std': statistics.stdev(times) if len(times) > 1 else 0,
                'min': min(times) if times else 0,
                'max': max(times) if times else 0,
                'count': len(times)
            }
        
        return summary
    
    def print_summary(self):
        """Print formatted summary"""
        summary = self.summary()
        
        print("\n" + "="*60)
        print("TIMING SUMMARY")
        print("="*60)
        
        for name, stats in sorted(summary.items(), key=lambda x: -x[1]['total']):
            print(f"\n{name}:")
            print(f"  Total: {stats['total']:.4f}s")
            print(f"  Mean:  {stats['mean']:.4f}s ± {stats['std']:.4f}s")
            print(f"  Range: [{stats['min']:.4f}s, {stats['max']:.4f}s]")
            print(f"  Count: {stats['count']}")
    
    def reset(self):
        """Reset all timings"""
        self.timings.clear()
        self._active_timers.clear()


def timeit(func: Callable) -> Callable:
    """
    Decorator to time function execution
    
    Usage:
        @timeit
        def my_function():
            # code
    """
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"{func.__name__} took {elapsed:.4f}s")
        return result
    
    return wrapper


class ProgressTimer:
    """Timer with progress estimation"""
    
    def __init__(self, total_steps: int, name: str = "Progress"):
        self.total_steps = total_steps
        self.name = name
        self.current_step = 0
        self.start_time = time.perf_counter()
        self.step_times: List[float] = []
    
    def step(self):
        """Record a step"""
        current_time = time.perf_counter()
        
        if self.current_step > 0:
            step_time = current_time - self.step_times[-1] if self.step_times else 0
            self.step_times.append(step_time)
        
        self.current_step += 1
    
    def elapsed(self) -> float:
        """Get elapsed time"""
        return time.perf_counter() - self.start_time
    
    def eta(self) -> float:
        """Estimate time remaining"""
        if self.current_step == 0:
            return float('inf')
        
        elapsed = self.elapsed()
        rate = self.current_step / elapsed
        remaining = self.total_steps - self.current_step
        
        return remaining / rate if rate > 0 else float('inf')
    
    def progress_string(self) -> str:
        """Get progress string"""
        percent = 100 * self.current_step / self.total_steps
        elapsed = self.elapsed()
        eta = self.eta()
        
        return (f"{self.name}: {self.current_step}/{self.total_steps} "
                f"({percent:.1f}%) | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s")