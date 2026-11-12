from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

from recommender.data.dataset import RatingsDataset
from recommender.data.preprocessing import PROCESSED_DIR
from recommender.models.matrix_factorization import MatrixFactorization
from recommender.training.trainer import compute_rmse

EVAL_BATCH_SIZE = 8192


def load_model(checkpoint: Path, n_users: int, n_movies: int, device: torch.device) -> MatrixFactorization:
    # global_mean is a placeholder: the real μ is a buffer restored by load_state_dict
    model = MatrixFactorization(n_users, n_movies, global_mean=0.0)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on val and test.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", default="ml-32m")
    args = parser.parse_args()

    data_dir = PROCESSED_DIR / args.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads((data_dir / "metadata.json").read_text())
    model = load_model(args.checkpoint, meta["n_users"], meta["n_movies"], device)

    print(f"checkpoint={args.checkpoint.name}")
    print(f"dataset={args.dataset}  device={device}  mu={model.global_mean.item():.3f}")

    for split in ("val", "test"):
        ds = RatingsDataset(data_dir, split)
        loader = DataLoader(
            ds,
            sampler=BatchSampler(SequentialSampler(ds), EVAL_BATCH_SIZE, drop_last=False),
            batch_size=None,
            pin_memory=device.type == "cuda",
        )
        rmse = compute_rmse(model, loader, device)
        print(f"{split:<5} rows={len(ds):>9,}  rmse={rmse:.4f}")
