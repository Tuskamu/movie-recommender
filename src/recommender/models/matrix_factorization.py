import torch
from torch import Tensor, nn


class MatrixFactorization(nn.Module):
    def __init__(
        self, n_users: int, n_movies: int, global_mean: float, dim: int = 64, sparse: bool = False
    ) -> None:
        super().__init__()
        self.user_factors = nn.Embedding(n_users, dim, sparse=sparse)
        self.movie_factors = nn.Embedding(n_movies, dim, sparse=sparse)
        self.user_bias = nn.Embedding(n_users, 1, sparse=sparse)
        self.movie_bias = nn.Embedding(n_movies, 1, sparse=sparse)
        self.register_buffer("global_mean", torch.tensor(global_mean))

        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.movie_factors.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, users: Tensor, movies: Tensor) -> Tensor:
        b_u = self.user_bias(users).squeeze(-1)
        b_m = self.movie_bias(movies).squeeze(-1)
        u = self.user_factors(users)
        m = self.movie_factors(movies)

        dot = (u * m).sum(dim=1)
        out = self.global_mean + dot + b_u + b_m
        assert out.shape == users.shape
        return out

    def l2_penalty(self, users: Tensor, movies: Tensor) -> Tensor:
        b_u = self.user_bias(users).squeeze(-1)
        b_m = self.movie_bias(movies).squeeze(-1)
        u = self.user_factors(users)
        m = self.movie_factors(movies)
        return ((u**2).sum(dim=1) + (m**2).sum(dim=1) + (b_u**2) + (b_m**2)).mean()


if __name__ == "__main__":
    n_users, n_movies, global_mean, dim = 522, 7867, 3.50, 64

    Model = MatrixFactorization(n_users, n_movies, global_mean, dim)
    users = torch.randint(0, n_users, (64,), dtype=torch.int32)
    movies = torch.randint(0, n_movies, (64,), dtype=torch.int32)

    predictions = Model(users, movies)
    print("input shapes :", tuple(users.shape), tuple(movies.shape))
    print("output shape :", tuple(predictions.shape))
    print("predictions  :", predictions)

    n_params = sum(p.numel() for p in Model.parameters())
    expected = (n_users + n_movies) * (dim + 1)
    print(
        f"parameters   : {n_params}  (expected ({n_users} + {n_movies}) * ({dim} + 1) = {expected})"
    )
    print("state_dict   :", list(Model.state_dict()))
