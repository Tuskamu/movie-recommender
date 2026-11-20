from __future__ import annotations

from _collections_abc import Callable

import argparse
import json
from pathlib import Path

import numpy as np

import torch
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

from recommender.data.dataset import RatingsDataset
from recommender.data.preprocessing import PROCESSED_DIR
from recommender.data.user_items import UserItems
from recommender.inference.recommend import recommend, recommend_popular
from recommender.models.matrix_factorization import MatrixFactorization
from recommender.training import metrics
from recommender.training.trainer import compute_rmse

EVAL_BATCH_SIZE = 8192

RELEVANT_THRESHOLD = 4.0


def load_model(checkpoint: Path, n_users: int, n_movies: int, device: torch.device) -> MatrixFactorization:
    # global_mean is a placeholder: the real μ is a buffer restored by load_state_dict
    model = MatrixFactorization(n_users, n_movies, global_mean=0.0)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device)

def evaluate_ranking(
    recommend_fn,              
    eval_users: np.ndarray,   
    relevant: UserItems,
    n_movies: int,
    k: int,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:   
    recommend_fn: Callable[[Tensor], Tensor]     
    totals: dict[str, float] = {}
    for start in range(0, len(eval_users), batch_size):
        batch = eval_users[start: start + batch_size]
        top = recommend_fn(torch.from_numpy(batch).to(device))
        assert(top.shape[1] == k)
        hits, n_relevant = metrics.compute_hits(top, batch, relevant, n_movies)
        m = metrics.ranking_metrics(hits, n_relevant)
        for name in m:
            totals[name] = totals.get(name, 0.0) + m[name].sum().item()
    for name in totals:
        totals[name] /= len(eval_users)
    return totals
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on val and test.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", default="ml-32m")
    parser.add_argument("--k", type=int, default=10)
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

    # --- Top-K ranking on test: MF vs. popularity baseline ---
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    train_users = np.load(data_dir / "train_users.npy")
    train_movies = np.load(data_dir / "train_movies.npy")
    test_users = np.load(data_dir / "test_users.npy")
    test_movies = np.load(data_dir / "test_movies.npy")
    test_ratings = np.load(data_dir / "test_ratings.npy")

    seen = UserItems(train_users, train_movies, n_users)
    liked = test_ratings >= RELEVANT_THRESHOLD  # same mask on both arrays keeps them aligned
    relevant = UserItems(test_users[liked], test_movies[liked], n_users)
    eval_users = np.flatnonzero(np.diff(relevant.offsets) > 0)
    popularity = torch.from_numpy(np.bincount(train_movies, minlength=n_movies)).float().to(device)

    methods = {
        "mf": lambda u: recommend(model, u, args.k, exclude=seen),
        "popularity": lambda u: recommend_popular(popularity, u, args.k, exclude=seen),
    }

    print(
        f"\nranking@{args.k} on test: {len(eval_users):,} of {len(np.unique(test_users)):,} "
        f"test users rated a movie >= {RELEVANT_THRESHOLD}"
    )
    print(f"{'method':<12}{'precision':>10}{'recall':>10}{'ndcg':>10}")
    for name, recommend_fn in methods.items():
        r = evaluate_ranking(recommend_fn, eval_users, relevant, n_movies, args.k, device)
        print(f"{name:<12}{r['precision']:>10.4f}{r['recall']:>10.4f}{r['ndcg']:>10.4f}")
