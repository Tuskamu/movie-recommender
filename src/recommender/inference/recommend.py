from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from recommender.data.user_items import UserItems
from recommender.models.matrix_factorization import MatrixFactorization


def _mask_seen(scores: Tensor, users: np.ndarray, exclude: UserItems) -> None:
    """Set scores of already-seen movies to -inf, in place."""
    counts = [exclude.count(u) for u in users]
    # rows = position in the batch (row of scores), not the user ID
    rows = np.repeat(np.arange(len(users)), counts)
    columns = np.concatenate([exclude.items_of(u) for u in users])
    rows = torch.from_numpy(rows).to(scores.device)
    columns = torch.from_numpy(columns).to(device=scores.device, dtype=torch.int64)
    scores[rows, columns] = float("-inf")


@torch.inference_mode()
def recommend(
    model: MatrixFactorization,
    users: Tensor,
    k: int,
    exclude: UserItems | None,
    log_popularity: Tensor | None = None,
    alpha: float = 0.0,
) -> Tensor:
    """Top-k movie indices for each user, best first."""
    model.eval()
    # Ranking score: mu and b_u are the same for every movie of a user,
    # so they can't change the order
    P = model.user_factors(users)
    Q = model.movie_factors.weight
    b = model.movie_bias.weight.squeeze(-1)
    scores = P @ Q.T + b
    if log_popularity is not None:
        scores = scores + alpha * log_popularity

    if exclude is not None:
        _mask_seen(scores, users.cpu().numpy(), exclude)

    _, top_indices = torch.topk(scores, k=k, dim=1)
    return top_indices


@torch.inference_mode()
def recommend_popular(
    popularity: Tensor,  # (M,) float, on the model's device
    users: Tensor,  # (B,)
    k: int,
    exclude: UserItems | None,
) -> Tensor:
    """Most popular unseen movies for each user, best first."""
    scores = popularity.unsqueeze(0).expand(len(users), -1).clone()
    if exclude is not None:
        _mask_seen(scores, users.cpu().numpy(), exclude)
    _, top_indices = torch.topk(scores, k=k, dim=1)
    return top_indices


if __name__ == "__main__":
    import json

    from recommender.data.preprocessing import PROCESSED_DIR, PROJECT_ROOT
    from recommender.training.evaluate import load_model

    data_dir = PROCESSED_DIR / "ml-latest-small"
    checkpoint = PROJECT_ROOT / "artifacts" / "mf_ml-latest-small_reg0.1.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k = 10

    meta = json.loads((data_dir / "metadata.json").read_text())
    model = load_model(checkpoint, meta["n_users"], meta["n_movies"], device)
    seen = UserItems(
        np.load(data_dir / "train_users.npy"),
        np.load(data_dir / "train_movies.npy"),
        meta["n_users"],
    )

    users = torch.tensor([0, 1, 2, 3, 4], device=device)
    recs = recommend(model, users, k, exclude=seen).cpu().numpy()
    raw = recommend(model, users, k, exclude=None).cpu().numpy()

    assert recs.shape == (len(users), k)
    print("--- matrix factorization ---")
    for row, u in enumerate(users.tolist()):
        assert len(set(recs[row])) == k, "duplicate movies in one list"
        assert len(np.intersect1d(recs[row], seen.items_of(u))) == 0, "recommended a seen movie"
        n_seen_raw = len(np.intersect1d(raw[row], seen.items_of(u)))
        print(
            f"user {u}: seen={seen.count(u):4d}  recs={recs[row].tolist()}  "
            f"seen in top-{k} without exclusion: {n_seen_raw}"
        )

    # --- popularity: most-rated train movies, same order for everyone ---
    pop_counts = np.bincount(np.load(data_dir / "train_movies.npy"), minlength=meta["n_movies"])
    popularity = torch.from_numpy(pop_counts).float().to(device)
    pop = recommend_popular(popularity, users, k, exclude=seen).cpu().numpy()
    pop_raw = recommend_popular(popularity, users, k, exclude=None).cpu().numpy()

    assert pop.shape == (len(users), k)
    assert (pop_raw == pop_raw[0]).all(), "without exclusion everyone gets the same list"
    print(f"--- popularity (global top-{k}: {pop_raw[0].tolist()}) ---")
    for row, u in enumerate(users.tolist()):
        assert len(set(pop[row])) == k, "duplicate movies in one list"
        assert len(np.intersect1d(pop[row], seen.items_of(u))) == 0, "recommended a seen movie"
        counts = pop_counts[pop[row]]
        assert (np.diff(counts) <= 0).all(), "list not sorted by popularity"
        # no unseen movie left out of the list may be more popular than the least popular pick
        left_out = np.setdiff1d(np.arange(meta["n_movies"]), np.union1d(pop[row], seen.items_of(u)))
        assert counts.min() >= pop_counts[left_out].max(), "a more popular unseen movie was skipped"
        print(
            f"user {u}: seen={seen.count(u):4d}  recs={pop[row].tolist()}  counts={counts.tolist()}"
        )

    print("all checks passed")
