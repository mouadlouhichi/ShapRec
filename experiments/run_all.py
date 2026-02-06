"""
Main script to run all experiments for Q1 paper
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import set_seed, get_logger
from config import config

from experiments.baseline_comparison import run_baseline_comparison
from experiments.ablation_study import run_ablation_study
from experiments.efficiency_analysis import run_efficiency_analysis
from experiments.fairness_evaluation import run_fairness_evaluation
from experiments.hyperparameter_sensitivity import run_hyperparameter_sensitivity
from experiments.case_study import run_case_study


logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run ShapleyRec experiments")
    
    parser.add_argument('--experiment', type=str, default='all',
                       choices=['all', 'baseline', 'ablation', 'efficiency',
                               'fairness', 'hyperparameter', 'case_study'],
                       help='Which experiment to run')
    parser.add_argument('--datasets', type=str, nargs='+',
                       default=['ml-1m', 'amazon-books', 'yelp'],
                       help='Datasets to use')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of runs for statistical significance')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    config.experiment.seed = args.seed
    config.experiment.num_runs = args.num_runs
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    logger.info(f"Starting experiments at {timestamp}")
    logger.info(f"Configuration: {args}")
    
    # Run experiments
    if args.experiment in ['all', 'baseline']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 1: Baseline Comparison")
        logger.info("="*60)
        run_baseline_comparison()
    
    if args.experiment in ['all', 'ablation']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 2: Ablation Study")
        logger.info("="*60)
        run_ablation_study()
    
    if args.experiment in ['all', 'efficiency']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 3: Efficiency Analysis")
        logger.info("="*60)
        run_efficiency_analysis()
    
    if args.experiment in ['all', 'fairness']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 4: Fairness Evaluation")
        logger.info("="*60)
        run_fairness_evaluation()
    
    if args.experiment in ['all', 'hyperparameter']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 5: Hyperparameter Sensitivity")
        logger.info("="*60)
        run_hyperparameter_sensitivity()
    
    if args.experiment in ['all', 'case_study']:
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT 6: Case Study")
        logger.info("="*60)
        run_case_study()
    
    logger.info("\n" + "="*60)
    logger.info("All experiments completed!")
    logger.info(f"Results saved to {output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()