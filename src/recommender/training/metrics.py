"""Top-K ranking metrics: Precision@K, Recall@K, NDCG@K."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from recommender.data.user_items import UserItems


def compute_hits(
    top_indices: Tensor,
    users: np.ndarray,
    relevant: UserItems,
    n_movies: int,
) -> tuple[Tensor, Tensor]:
    """Mark which recommended movies are relevant.

    top_indices: (B, K) recommended movies; users: (B,) user IDs.
    Returns hits (B, K) bool and n_relevant (B,): each user's total number of relevant movies.
    """
    device = top_indices.device
    counts = [relevant.count(u) for u in users]

    # (B, M) relevance matrix; rows = position in the batch, not the user ID
    rows = np.repeat(np.arange(len(users)), counts)
    columns = np.concatenate([relevant.items_of(u) for u in users])
    relevance = torch.zeros(len(users), n_movies, dtype=torch.bool, device=device)
    relevance[
        torch.from_numpy(rows).to(device),
        torch.from_numpy(columns).to(device=device, dtype=torch.int64),
    ] = True

    hits = relevance.gather(1, top_indices)
    n_relevant = torch.tensor(counts, device=device)
    return hits, n_relevant


def ranking_metrics(hits: Tensor, n_relevant: Tensor) -> dict[str, Tensor]:
    """Per-user precision, recall and NDCG. Each value is (B,)."""
    assert (n_relevant > 0).all(), (
        "users with no relevant items must be filtered out before scoring"
    )

    k = hits.shape[1]
    n_hits = hits.sum(dim=1)

    precision = n_hits / k
    recall = n_hits / n_relevant

    # rank r is worth 1 / log2(r + 1)
    discounts = 1.0 / torch.log2(torch.arange(2, k + 2, device=hits.device).float())
    dcg = (hits.float() * discounts).sum(dim=1)
    n_ideal = torch.clamp(n_relevant, max=k)
    idcg = torch.cumsum(discounts, dim=0)[n_ideal - 1]
    ndcg = dcg / idcg

    return {"precision": precision, "recall": recall, "ndcg": ndcg}


if __name__ == "__main__":

    def close(x: Tensor, expected: float) -> bool:
        return abs(x.item() - expected) < 1e-4

    # --- ranking_metrics on hand-computed cases (K = 10) ---
    k = 10
    hits = torch.zeros(3, k, dtype=torch.bool)
    hits[0, [0, 3]] = True  # hits at ranks 1 and 4, 5 relevant in total
    hits[1, :3] = True  # perfect: top 3 are all the relevant ones
    hits[2, :] = True  # every slot a hit, 50 relevant (clamp case)
    n_relevant = torch.tensor([5, 3, 50])

    m = ranking_metrics(hits, n_relevant)
    for name, values in m.items():
        print(f"{name:<9}: {[round(v, 4) for v in values.tolist()]}")

    assert close(m["precision"][0], 0.2) and close(m["recall"][0], 0.4)
    assert close(m["ndcg"][0], 0.4852)
    assert close(m["ndcg"][1], 1.0)
    assert close(m["ndcg"][2], 1.0) and close(m["recall"][2], 0.2)

    # --- compute_hits on a toy index ---
    relevant = UserItems.from_pairs(
        users=np.array([0, 0, 0, 1]),
        items=np.array([7, 99, 300, 5]),
        n_users=2,
    )
    top_indices = torch.tensor([[42, 7, 13, 99], [5, 8, 2, 61]])
    hits, n_relevant = compute_hits(top_indices, np.array([0, 1]), relevant, n_movies=400)
    print("hits      :", hits.tolist())
    print("n_relevant:", n_relevant.tolist())

    assert hits.tolist() == [[False, True, False, True], [True, False, False, False]]
    assert n_relevant.tolist() == [3, 1]
    print("all checks passed")
