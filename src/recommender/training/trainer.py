from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from recommender.data.dataset import RatingsDataset
from recommender.models.matrix_factorization import MatrixFactorization


def compute_rmse(model: MatrixFactorization, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    sse, n = 0, 0
    with torch.inference_mode():
        for batch in loader:
            users, movies, ratings = [t.to(device, non_blocking=True) for t in batch]
            pred = model(users, movies)
            sse += ((ratings - pred) ** 2).sum().item()
            n += len(ratings)
    return (sse / n) ** 0.5


@dataclass
class TrainConfig:
    lr: float = 1e-3  # learning rate
    reg: float = 1e-4  # regularization parameter
    sparse: bool = False
    epochs: int = 20
    patience: int = 2  # number of bad epochs we tolerate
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
        checkpoint_path: Path,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.optimizer = (
            torch.optim.SparseAdam(self.model.parameters(), lr=config.lr)
            if self.config.sparse
            else torch.optim.Adam(self.model.parameters(), lr=config.lr)
        )

    def _to_device(self, batch: list[Tensor]) -> list[Tensor]:
        return [t.to(self.device, non_blocking=True) for t in batch]

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()
        total_loss, total_mse, loss, n_batches = 0.0, 0.0, 0.0, 0
        for batch in self.train_loader:
            users, movies, ratings = self._to_device(batch)

            pred = self.model(users, movies)
            mse = F.mse_loss(pred, ratings)
            loss = mse + self.config.reg * self.model.l2_penalty(users, movies)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_mse += mse.item()
            n_batches += 1
        return total_loss / n_batches, (total_mse / n_batches) ** 0.5

    def evaluate(self, loader: DataLoader) -> float:
        return compute_rmse(self.model, loader, self.device)

    def fit(self) -> list[dict]:
        best_rmse = self.evaluate(self.val_loader)
        print(f"epoch 0 baseline       val_rmse = {best_rmse:.4f}")
        torch.save(self.model.state_dict(), self.checkpoint_path)
        history = []
        bad_epochs = 0
        for epoch in range(1, self.config.epochs + 1):
            start = time.perf_counter()
            epoch_loss, train_rmse = self.train_epoch()
            elapsed_time = time.perf_counter() - start
            epoch_rmse = self.evaluate(self.val_loader)
            history.append(
                {
                    "epoch": epoch,
                    "epoch_loss": epoch_loss,
                    "epoch_rmse": epoch_rmse,
                    "train_rmse": train_rmse,
                    "elapsed_time": elapsed_time,
                }
            )

            if epoch_rmse < best_rmse:
                bad_epochs = 0
                best_rmse = epoch_rmse
                torch.save(self.model.state_dict(), self.checkpoint_path)
                mark = " * saved"
            else:
                bad_epochs += 1
                mark = ""
            print(
                f"epoch {epoch:2d} elapsed_time {elapsed_time:.1f} epoch_loss {epoch_loss:.4f} "
                f"epoch_rmse {epoch_rmse:.4f} train_rmse {train_rmse:.4f} {mark}"
            )
            if bad_epochs >= self.config.patience:
                print(f"early stopping: no improvement for {bad_epochs} epochs ")
                break

        return history


if __name__ == "__main__":
    import argparse
    import json

    import numpy as np
    from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

    from recommender.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT

    parser = argparse.ArgumentParser(description="Train matrix factorization on MovieLens.")
    parser.add_argument("dataset", nargs="?", default="ml-latest-small")
    parser.add_argument("--reg", type=float, default=TrainConfig.reg)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch_size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    args = parser.parse_args()

    dataset_name = args.dataset
    data_dir = PROCESSED_DIR / dataset_name
    config = TrainConfig(
        reg=args.reg, epochs=args.epochs, batch_size=args.batch_size, sparse=args.sparse, lr=args.lr
    )

    torch.manual_seed(config.seed)  # seeds both model init and RandomSampler's shuffle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    meta = json.loads((data_dir / "metadata.json").read_text())
    train_ratings = np.load(data_dir / "train_ratings.npy", mmap_mode="r")
    global_mean = float(train_ratings.mean(dtype=np.float64))

    train_ds = RatingsDataset(data_dir, "train")
    val_ds = RatingsDataset(data_dir, "val")
    train_loader = DataLoader(
        train_ds,
        sampler=BatchSampler(RandomSampler(train_ds), config.batch_size, drop_last=False),
        batch_size=None,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        sampler=BatchSampler(SequentialSampler(val_ds), 8192, drop_last=False),
        batch_size=None,
        pin_memory=pin,
    )

    model = MatrixFactorization(
        meta["n_users"], meta["n_movies"], global_mean, sparse=config.sparse
    )
    checkpoint_name = (
        f"mf_{dataset_name}_reg{config.reg:g}_batch_size{config.batch_size}"
        f"_sparse{config.sparse}_lr{config.lr:g}.pt"
    )
    checkpoint_path = PROJECT_ROOT / "artifacts" / checkpoint_name
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"dataset={dataset_name}  device={device}  "
        f"train={len(train_ds):,}  val={len(val_ds):,}  mu={global_mean:.3f}"
    )
    trainer = Trainer(model, train_loader, val_loader, config, device, checkpoint_path)
    history = trainer.fit()
    print(f"best checkpoint -> {checkpoint_path.relative_to(PROJECT_ROOT)}")
