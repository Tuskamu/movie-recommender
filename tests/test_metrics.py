import numpy as np
import pytest
import torch

from recommender.data.user_items import UserItems
from recommender.training.metrics import compute_hits, ranking_metrics


def test_precision_and_recall():
    hits = torch.zeros(1, 10, dtype=torch.bool)
    hits[0, [0, 3]] = True
    m = ranking_metrics(hits, n_relevant=torch.tensor([5]))
    assert m["precision"][0].item() == pytest.approx(0.2)
    assert m["recall"][0].item() == pytest.approx(0.4)


def test_ndcg_partial():
    hits = torch.zeros(1, 10, dtype=torch.bool)
    hits[0, [0, 3]] = True
    m = ranking_metrics(hits, n_relevant=torch.tensor([5]))
    assert m["ndcg"][0].item() == pytest.approx(0.4852, abs=1e-4)


def test_ndcg_perfect_is_one():
    hits = torch.zeros(1, 10, dtype=torch.bool)
    hits[0, :3] = True
    m = ranking_metrics(hits, n_relevant=torch.tensor([3]))
    assert m["ndcg"][0].item() == pytest.approx(1.0)


def test_ndcg_clamps_ideal_to_k():
    hits = torch.zeros(1, 10, dtype=torch.bool)
    hits[0, :] = True
    m = ranking_metrics(hits, n_relevant=torch.tensor([50]))
    assert m["ndcg"][0].item() == pytest.approx(1.0)
    assert m["recall"][0].item() == pytest.approx(0.2)


def test_compute_hits():
    relevant = UserItems.from_pairs(
        users=np.array([0, 0, 0, 1]),
        items=np.array([7, 99, 300, 5]),
        n_users=2,
    )
    top_indices = torch.tensor([[42, 7, 13, 99], [5, 8, 2, 61]])
    hits, n_relevant = compute_hits(top_indices, np.array([0, 1]), relevant, n_movies=400)

    assert hits.tolist() == [[False, True, False, True], [True, False, False, False]]
    assert n_relevant.tolist() == [3, 1]
