from __future__ import annotations

import argparse
import json
from collections.abc import Callable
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


def load_model(
    checkpoint: Path, n_users: int, n_movies: int, device: torch.device
) -> MatrixFactorization:
    # global_mean is a placeholder: the real μ is a buffer restored by load_state_dict
    model = MatrixFactorization(n_users, n_movies, global_mean=0.0)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device)


def build_ranking_data(
    data_dir: Path, split: str, n_users: int
) -> tuple[UserItems, UserItems, np.ndarray]:
    """Return (seen, relevant, eval_users) for ranking evaluation on `split`."""
    assert split in ("val", "test"), f"unknown split: {split!r}"

    def load(name: str, field: str) -> np.ndarray:
        return np.load(data_dir / f"{name}_{field}.npy")

    seen_splits = ["train"] if split == "val" else ["train", "val"]
    # users and movies are concatenated in the same split order, so rows stay aligned
    seen = UserItems(
        np.concatenate([load(s, "users") for s in seen_splits]),
        np.concatenate([load(s, "movies") for s in seen_splits]),
        n_users,
    )

    liked = load(split, "ratings") >= RELEVANT_THRESHOLD  # same mask on both arrays
    relevant = UserItems(load(split, "users")[liked], load(split, "movies")[liked], n_users)
    eval_users = np.flatnonzero(np.diff(relevant.offsets) > 0)
    return seen, relevant, eval_users


def evaluate_ranking(
    recommend_fn: Callable[[Tensor], Tensor],
    eval_users: np.ndarray,
    relevant: UserItems,
    n_movies: int,
    k: int,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for start in range(0, len(eval_users), batch_size):
        batch = eval_users[start : start + batch_size]
        top = recommend_fn(torch.from_numpy(batch).to(device))
        assert top.shape[1] == k, "recommend_fn returned the wrong list length"
        hits, n_relevant = metrics.compute_hits(top, batch, relevant, n_movies)
        m = metrics.ranking_metrics(hits, n_relevant)
        for name in m:
            totals[name] = totals.get(name, 0.0) + m[name].sum().item()
    for name in totals:
        totals[name] /= len(eval_users)
    return totals


def median_popularity(
    recommend_fn: Callable[[Tensor], Tensor],
    eval_users: np.ndarray,
    pop_counts: np.ndarray,
    device: torch.device,
    n_sample: int = 1024,
) -> float:
    """Diagnostic: median train ratings of the movies recommended to the first n_sample users."""
    top = recommend_fn(torch.from_numpy(eval_users[:n_sample]).to(device)).cpu().numpy()
    return float(np.median(pop_counts[top]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on val and test.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", default="ml-32m")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    )
    args = parser.parse_args()

    data_dir = PROCESSED_DIR / args.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads((data_dir / "metadata.json").read_text())
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    model = load_model(args.checkpoint, n_users, n_movies, device)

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

    # --- Top-K ranking: MF, popularity, and MF + alpha * log(1 + popularity) ---
    pop_counts = np.bincount(np.load(data_dir / "train_movies.npy"), minlength=n_movies)
    popularity = torch.from_numpy(pop_counts).float().to(device)
    log_popularity = torch.log1p(popularity)

    # A "method" takes the seen-index for a split and returns a recommend_fn for that split.
    # Factory functions (not lambdas in a loop) so each method keeps its own alpha.
    def blend(alpha: float) -> Callable[[UserItems], Callable[[Tensor], Tensor]]:
        def make(seen: UserItems) -> Callable[[Tensor], Tensor]:
            return lambda u: recommend(
                model, u, args.k, exclude=seen, log_popularity=log_popularity, alpha=alpha
            )

        return make

    def popular(seen: UserItems) -> Callable[[Tensor], Tensor]:
        return lambda u: recommend_popular(popularity, u, args.k, exclude=seen)

    def report(split: str, methods: dict) -> dict[str, dict[str, float]]:
        seen, relevant, eval_users = build_ranking_data(data_dir, split, n_users)
        print(
            f"\nranking@{args.k} on {split}: {len(eval_users):,} users "
            f"with a movie rated >= {RELEVANT_THRESHOLD}"
        )
        print(f"{'method':<18}{'precision':>10}{'recall':>10}{'ndcg':>10}{'median #ratings':>17}")
        results = {}
        for name, make_fn in methods.items():
            fn = make_fn(seen)
            r = evaluate_ranking(fn, eval_users, relevant, n_movies, args.k, device)
            med = median_popularity(fn, eval_users, pop_counts, device)
            print(
                f"{name:<18}{r['precision']:>10.4f}{r['recall']:>10.4f}"
                f"{r['ndcg']:>10.4f}{med:>17,.0f}"
            )
            results[name] = r
        return results

    # 1) Choose alpha on val; test is never used for selection
    val_methods = {f"alpha={a:g}": blend(a) for a in args.alphas}
    val_methods["popularity"] = popular
    val_results = report("val", val_methods)
    best_alpha = max(args.alphas, key=lambda a: val_results[f"alpha={a:g}"]["ndcg"])
    print(f"best alpha on val (by NDCG): {best_alpha:g}")

    # 2) Report on test once, with the alpha chosen on val
    report(
        "test",
        {
            "mf": blend(0.0),
            "popularity": popular,
            f"mf+pop alpha={best_alpha:g}": blend(best_alpha),
        },
    )
