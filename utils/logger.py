"""
Logging utilities for ShapleyRec
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json


class ColoredFormatter(logging.Formatter):
    """Colored log formatter for console output"""
    
    COLORS = {
        'DEBUG': '\033[94m',      # Blue
        'INFO': '\033[92m',       # Green
        'WARNING': '\033[93m',    # Yellow
        'ERROR': '\033[91m',      # Red
        'CRITICAL': '\033[95m',   # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Format timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        
        # Build message
        message = f"{color}[{timestamp}] [{record.levelname}]{reset} {record.getMessage()}"
        
        if record.exc_info:
            message += f"\n{self.formatException(record.exc_info)}"
        
        return message


class JSONFormatter(logging.Formatter):
    """JSON formatter for file logging"""
    
    def format(self, record):
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        if hasattr(record, 'extra_data'):
            log_entry['extra'] = record.extra_data
        
        return json.dumps(log_entry)


class LoggerManager:
    """Centralized logger management"""
    
    _loggers = {}
    _initialized = False
    _log_dir = None
    _level = logging.INFO
    
    @classmethod
    def setup(cls, log_dir: str = 'logs', 
              level: int = logging.INFO,
              console: bool = True,
              file: bool = True):
        """
        Setup logging configuration
        
        Args:
            log_dir: Directory for log files
            level: Logging level
            console: Enable console logging
            file: Enable file logging
        """
        cls._log_dir = Path(log_dir)
        cls._log_dir.mkdir(parents=True, exist_ok=True)
        cls._level = level
        cls._initialized = True
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        
        # Remove existing handlers
        root_logger.handlers = []
        
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(ColoredFormatter())
            root_logger.addHandler(console_handler)
        
        if file:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = cls._log_dir / f'shapleyrec_{timestamp}.log'
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(JSONFormatter())
            root_logger.addHandler(file_handler)
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """Get or create a logger"""
        if name not in cls._loggers:
            logger = logging.getLogger(name)
            
            if not cls._initialized:
                cls.setup()
            
            cls._loggers[name] = logger
        
        return cls._loggers[name]


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return LoggerManager.get_logger(name)


def setup_logging(log_dir: str = 'logs',
                  level: str = 'INFO',
                  console: bool = True,
                  file: bool = True):
    """
    Setup logging for the application
    
    Args:
        log_dir: Directory for log files
        level: Logging level string
        console: Enable console output
        file: Enable file output
    """
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    log_level = level_map.get(level.upper(), logging.INFO)
    LoggerManager.setup(log_dir, log_level, console, file)


class ExperimentLogger:
    """Logger for experiment tracking"""
    
    def __init__(self, experiment_name: str, log_dir: str = 'logs'):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = get_logger(experiment_name)
        self.metrics_history = []
        self.config = {}
    
    def log_config(self, config: dict):
        """Log experiment configuration"""
        self.config = config
        
        config_file = self.log_dir / 'config.json'
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        self.logger.info(f"Configuration saved to {config_file}")
    
    def log_metrics(self, epoch: int, metrics: dict):
        """Log training metrics"""
        entry = {'epoch': epoch, **metrics}
        self.metrics_history.append(entry)
        
        metrics_str = ' | '.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
        self.logger.info(f"Epoch {epoch}: {metrics_str}")
    
    def log_final_results(self, results: dict):
        """Log final experiment results"""
        results_file = self.log_dir / 'results.json'
        
        output = {
            'config': self.config,
            'history': self.metrics_history,
            'final_results': results
        }
        
        with open(results_file, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        self.logger.info(f"Results saved to {results_file}")
    
    def log_model_info(self, model):
        """Log model information"""
        if hasattr(model, 'get_model_info'):
            info = model.get_model_info()
        else:
            info = {
                'name': model.__class__.__name__,
                'num_parameters': sum(p.numel() for p in model.parameters())
            }
        
        self.logger.info(f"Model: {info}")
        
        info_file = self.log_dir / 'model_info.json'
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2, default=str)