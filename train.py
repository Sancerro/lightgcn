"""
LightGCN Training Script

Usage:
    python train.py --dataset_path data/interactions.csv
"""

import sys
from pathlib import Path

# Add this folder to path for imports
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import torch
import torch.optim as optim
import numpy as np
import time
from typing import Dict

from models import LightGCN
from training import BPRLoss, PairwiseSampler, train_epoch, ResultsLogger, CheckpointManager, print_training_header
from evaluation import SampledEvaluator
from data import RecommendationDataset


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_lightgcn(
    dataset: RecommendationDataset,
    config: Dict,
    device: torch.device,
    dataset_name: str = "dataset",
    dataset_path: str = "",
    checkpoint_path: str = None
) -> LightGCN:
    """Train LightGCN model."""
    print_training_header(
        model_name="LightGCN",
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        n_train=sum(len(items) for items in dataset.train_interactions.values()),
        n_test=sum(len(items) for items in dataset.test_interactions.values())
    )
    
    # Initialize logging and checkpointing
    logger = ResultsLogger()
    checkpoint_mgr = CheckpointManager(
        model_name='LightGCN',
        dataset_name=dataset_name,
        config=config
    )
    
    model = LightGCN(
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        embedding_dim=config['embedding_dim'],
        n_layers=config['n_layers'],
        dropout=config.get('dropout', 0.0),
        reg_weight=config['reg_weight']
    ).to(device)
    
    model.set_adjacency_matrix(dataset.interaction_pairs, device)
    
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    loss_fn = BPRLoss()
    
    sampler = PairwiseSampler(
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        train_interactions=dataset.train_interactions,
        batch_size=config['batch_size'],
        n_neg=config.get('n_neg', 1)
    )
    
    print("Using Sampled Evaluation (1 pos, 99 neg)...")
    evaluator = SampledEvaluator(
        test_interactions=dataset.test_interactions,
        n_items=dataset.n_items,
        n_negatives=99,
        k_values=config.get('k_values', [10, 20])
    )
    
    best_recall = 0.0
    best_epoch = 0
    best_metrics = {}
    patience_counter = 0
    start_epoch = 1
    training_start = time.time()
    total_epoch_time = 0.0
    
    # Resume from checkpoint if provided
    if checkpoint_path:
        if Path(checkpoint_path).exists():
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_recall = checkpoint['metric_value']
            best_epoch = checkpoint['epoch']
            print(f"[RESUME] Loaded checkpoint from epoch {checkpoint['epoch']} (R@20: {best_recall:.4f})")
        else:
            print(f"[WARNING] Checkpoint not found: {checkpoint_path}, starting fresh")
    
    try:
        for epoch in range(start_epoch, config['n_epochs'] + 1):
            start_time = time.time()
            train_metrics = train_epoch(model, sampler, optimizer, loss_fn, device)
            epoch_time = time.time() - start_time
            total_epoch_time += epoch_time
            avg_epoch_time = total_epoch_time / (epoch - start_epoch + 1)
            
            if epoch % config.get('eval_interval', 20) == 0:
                eval_start = time.time()
                eval_metrics = evaluator.evaluate(model, device)
                eval_time = time.time() - eval_start
                total_time = time.time() - training_start
                
                print(f"\nEpoch {epoch}/{config['n_epochs']} | Train: {epoch_time:.1f}s | Eval: {eval_time:.1f}s | Total: {total_time/60:.1f}min")
                print(f"  Loss: {train_metrics['loss']:.4f}")
                
                # SampledEvaluator returns HR@K keys
                r10 = eval_metrics.get('HR@10', 0.0)
                r20 = eval_metrics.get('HR@20', 0.0)
                n10 = eval_metrics.get('NDCG@10', 0.0)
                n20 = eval_metrics.get('NDCG@20', 0.0)
                print(f"  HR@10: {r10:.4f} | HR@20: {r20:.4f}")
                print(f"  N@10:  {n10:.4f} | N@20:  {n20:.4f}")
                metric_to_track = r20

                # Save checkpoint and optimizer if best
                if checkpoint_mgr.save_if_best(
                    model, metric_to_track, epoch, config, optimizer
                ):
                    print(f"  [SAVED] New best model!")
                
                if metric_to_track > best_recall:
                    best_recall = metric_to_track
                    best_epoch = epoch
                    best_metrics = eval_metrics.copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= config.get('patience', 10):
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
            else:
                # In-place update for non-eval epochs
                print(f"\rEpoch {epoch}/{config['n_epochs']} | {epoch_time:.1f}s | Avg: {avg_epoch_time:.1f}s", end="", flush=True)
    except KeyboardInterrupt:
        if not best_metrics:
            print("\n\nInterrupted before first evaluation. Exiting.")
            return model
        print(f"\n\nInterrupted at epoch {epoch}. Saving results...")
    
    training_time = time.time() - training_start
    
    print("\n" + "-"*40)
    print("Best Results:")
    if best_metrics:
        print(f"  HR@10: {best_metrics.get('HR@10', 0.0):.4f}")
        print(f"  HR@20: {best_metrics.get('HR@20', 0.0):.4f}")
        print(f"  NDCG@10: {best_metrics.get('NDCG@10', 0.0):.4f}")
        print(f"  NDCG@20: {best_metrics.get('NDCG@20', 0.0):.4f}")
        print(f"  MRR: {best_metrics.get('MRR', 0.0):.4f}")
        print(f"\nBest HR@20: {best_recall:.4f} at epoch {best_epoch}")
    else:
        print("  No evaluation performed during training")
    print(f"Total training time: {training_time/60:.1f} minutes")
    
    # Log results
    dataset_info = {
        'n_users': dataset.n_users,
        'n_items': dataset.n_items,
        'n_train': sum(len(items) for items in dataset.train_interactions.values()),
        'n_test': sum(len(items) for items in dataset.test_interactions.values())
    }
    logger.log_result(
        model_name='LightGCN',
        dataset_name=dataset_name,
        dataset_info=dataset_info,
        config=config,
        metrics=best_metrics,
        best_epoch=best_epoch,
        training_time=training_time,
        run_id=checkpoint_mgr.run_id,
        checkpoint_path=checkpoint_mgr.get_best_checkpoint_path() or '',
        dataset_path=dataset_path
    )
    
    print(f"[SAVED] Best checkpoint: {checkpoint_mgr.get_best_checkpoint_path()}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train LightGCN Model')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Path to interaction data file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint file to resume from')
    
    # Hyperparameters
    parser.add_argument('--embedding_dim', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--batch_size', type=lambda x: int(eval(x)) if '**' in x else int(x), default=2**21)
    parser.add_argument('--learning_rate', type=float, default=1e-1)
    parser.add_argument('--reg_weight', type=float, default=1e-4)
    parser.add_argument('--n_epochs', type=int, default=100)
    parser.add_argument('--eval_interval', type=int, default=10)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--negratio', type=int, default=1,
                       help='Number of negative samples per positive')
    parser.add_argument('--test_ratio', type=float, default=0.2)
    parser.add_argument('--split_strategy', type=str, default='leave_one_out',
                       choices=['random', 'leave_one_out', 'all_train'],
                       help='Train/test split strategy')
    parser.add_argument('--seed', type=int, default=42)
    # Sampled evaluation is always used (full ranking removed for minimal setup)
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")
    
    config = {
        'dataset_path': args.dataset_path,  # Save for checkpoint identification
        'embedding_dim': args.embedding_dim,
        'n_layers': args.n_layers,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'reg_weight': args.reg_weight,
        'n_epochs': args.n_epochs,
        'eval_interval': args.eval_interval,
        'k_values': [10, 20],
        'patience': args.patience,
        'n_neg': args.negratio,
        'use_sampled_eval': True
    }
    
    dataset = RecommendationDataset.from_file(
        args.dataset_path,
        test_ratio=args.test_ratio,
        split_strategy=args.split_strategy,
        seed=args.seed
    )
    
    # Extract dataset name from path (include k-core to avoid collisions)
    # e.g., "data/data/10-core/amazon/Books2023.csv" -> "10-core_Books2023"
    path = Path(args.dataset_path)
    parent_parts = path.parent.parts
    k_core = next((p for p in parent_parts if 'core' in p.lower()), '')
    dataset_name = f"{k_core}_{path.stem}" if k_core else path.stem
    
    train_lightgcn(
        dataset, config, device,
        dataset_name=dataset_name,
        dataset_path=args.dataset_path,
        checkpoint_path=args.checkpoint
    )
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
