from __future__ import annotation

import time
from dataclasses import dataclass

from recommender.models.matrix_factorization import MatrixFactorization
from recommender.data.dataset import RatingsDataset

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    lr: float = 1e-3 # learning rate
    reg: float = 1e-4 # regularization parameter
    epochs: int = 20
    patience: int = 2 # number of bad epochs we tolerate
    batch_size: int = 1024
    seed: int = 42

class Trainer:
    def __init__(
        self, 
        model: MatrixFactorization, 
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainConfig,
        device: torch.device,
        checkpoint_path: Path) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self. device = device
        self.checkpoint_path = checkpoint_path
        self.optimizer = torch.optim.Adam(self.model.parameters, lr=config.lr)

    def _to_device(self, batch: list[Tensor]) -> list[Tensor]:
        return [t.to(self.device, non_blocking=True) for t in batch]
        
    def train_epoch(self) -> float:

    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        sse, n = 0
        with torch.inference_mode():
            for batch in DataLoader:
                users, movies, ratings = self._to_device(batch)
                pred = self.model(users, movies)
                sse += ((ratings - pred) ** 2).sum().item()
                n += len(ratings)
        self.model.train()
        return (sse / n) ** 0.5
            
    def fit(self) -> list[dict]: