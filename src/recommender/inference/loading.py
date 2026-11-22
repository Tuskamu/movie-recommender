from __future__ import annotations

from pathlib import Path

import torch

from recommender.models.matrix_factorization import MatrixFactorization


def load_model(
    checkpoint: Path, n_users: int, n_movies: int, device: torch.device, dim: int = 64
) -> MatrixFactorization:
    # global_mean is a placeholder: the real μ is a buffer restored by load_state_dict
    model = MatrixFactorization(n_users, n_movies, global_mean=0.0, dim=dim)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device)
