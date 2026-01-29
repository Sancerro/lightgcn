# LightGCN: Simplified Graph Convolution for Recommendation

A minimal, standalone implementation of LightGCN (He et al., SIGIR 2020) for collaborative filtering.

## Installation

```bash
pip install -r requirements.txt
```

For CUDA support, install PyTorch with CUDA first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Usage

### Training

**Required data format:** CSV file with columns `user_id,item_id` (header auto-detected). Optional `timestamp` column enables time-aware leave-one-out splitting.

Example:
```bash
uv run python train.py --dataset_path data/data/5-core/amazon/Books2023.csv --n_layers 4 --learning_rate 0.066314 --reg_weight 0.000768 --batch_size 524288 --negratio 1 --n_epochs 100 --eval_interval 10 --patience 2 --split_strategy leave_one_out
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset_path` | required | Path to interaction CSV file |
| `--embedding_dim` | 64 | Embedding dimension |
| `--n_layers` | 3 | Number of GCN layers |
| `--batch_size` | 2097152 | Batch size (2^21) |
| `--learning_rate` | 0.1 | Learning rate |
| `--reg_weight` | 1e-4 | L2 regularization weight |
| `--n_epochs` | 100 | Maximum training epochs |
| `--eval_interval` | 10 | Evaluate every N epochs |
| `--patience` | 2 | Early stopping patience |
| `--test_ratio` | 0.2 | Test set ratio |
| `--split_strategy` | leave_one_out | Train/test split strategy (`random`, `leave_one_out`, `all_train`) |
| `--seed` | 42 | Random seed |
| `--checkpoint` | None | Resume from checkpoint |

### Example

```bash
python train.py --dataset_path data/Books.csv --embedding_dim 64 --n_layers 3
```


## Project Structure

```
lightgcn_standalone/
|-- train.py                        # Training script
|-- requirements.txt
|-- README.md
|-- data/
|   |-- datasets.py                 # RecommendationDataset class
|   |-- loaders.py                  # Load interactions from file
|   `-- splitters.py                # Train/test splitting
|-- models/
|   |-- lightgcn.py                 # LightGCN model
|   `-- graph_utils.py              # Adjacency matrix creation
|-- training/
|   |-- logging.py                  # Results logging & checkpointing
|   |-- samplers.py                 # Pairwise negative sampler
|   `-- losses/
|       `-- bpr_loss.py             # BPR loss function
`-- evaluation/
    `-- sampled_evaluator.py        # Sampled evaluation
```

## Outputs

- **Checkpoints**: Saved to `checkpoints/` with format `LightGCN_{dataset}_{timestamp}_{hash}.pt`
- **Results**: Logged to `results/{dataset}.csv`

## Reference

```bibtex
@inproceedings{he2020lightgcn,
  title={LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation},
  author={He, Xiangnan and Deng, Kuan and Wang, Xiang and Li, Yan and Zhang, YongDong and Wang, Meng},
  booktitle={SIGIR},
  year={2020}
}
```
