"""
Sampling Utilities for Recommendation Training

Provides efficient negative sampling and batch generation.
"""

import torch
from typing import Dict, List
import numpy as np
from dataclasses import dataclass, field


@dataclass
class PairwiseSampler:
    """
    Efficient pairwise sampler for BPR training.
    
    Pre-generates negative samples for each epoch to improve throughput.
    """
    
    n_users: int
    n_items: int
    train_interactions: Dict[int, List[int]]
    batch_size: int = 1024
    n_neg: int = 1
    shuffle: bool = True
    
    # Computed attributes (set in __post_init__)
    users: List[int] = field(init=False)
    items: List[int] = field(init=False)
    n_samples: int = field(init=False)

    def __post_init__(self):
        # Flatten interactions with pre-allocated arrays (faster than append loop)
        total = sum(len(items) for items in self.train_interactions.values())
        
        self.users = np.empty(total, dtype=np.int64)
        self.items = np.empty(total, dtype=np.int64)
        
        idx = 0
        for u, item_list in self.train_interactions.items():
            n = len(item_list)
            self.users[idx:idx+n] = u
            self.items[idx:idx+n] = item_list
            idx += n
        
        self.n_samples = total
        
    
    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        if self.shuffle:
            perm = np.random.permutation(self.n_samples)
            users = self.users[perm]
            items = self.items[perm]
        else:
            users = self.users
            items = self.items
        
        for start in range(0, self.n_samples, self.batch_size):
            end = min(start + self.batch_size, self.n_samples)
            
            batch_users = users[start:end]
            batch_pos_items = items[start:end]
            
            # Random negative sampling (no filtering)
            batch_size = end - start
            if self.n_neg == 1:
                batch_neg_items = np.random.randint(0, self.n_items, size=batch_size, dtype=np.int64)
            else:
                batch_neg_items = np.random.randint(
                    0, self.n_items, size=(batch_size, self.n_neg), dtype=np.int64
                )
            
            yield (
                torch.as_tensor(batch_users, dtype=torch.long).pin_memory(),
                torch.as_tensor(batch_pos_items, dtype=torch.long).pin_memory(),
                torch.as_tensor(batch_neg_items, dtype=torch.long).pin_memory()
            )
