from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from recommender.data.user_items import UserItems
from recommender.inference.loading import load_model
from recommender.inference.recommend import recommend, recommend_popular


@dataclass
class RecommendedMovie:
    movie_id: int  # MovieLens Id
    title: str


@dataclass
class Recommendations:
    source: str  # "mf+pop" or "popularity"
    items: list[RecommendedMovie]


class Recommender:
    def __init__(self, bundle_dir: Path, device: torch.device) -> None:
        self.device = device
        self.card = json.loads((bundle_dir / "model_card.json").read_text(encoding="utf-8"))
        self.model = load_model(
            bundle_dir / "model.pt",
            self.card["n_users"],
            self.card["n_movies"],
            device,
            dim=self.card["dim"],
        )
        self.user_ids = np.load(bundle_dir / "user_ids.npy")
        self.movie_ids = np.load(bundle_dir / "movie_ids.npy")
        self.seen = UserItems.load(bundle_dir, "seen")
        popularity = np.load(bundle_dir / "popularity.npy")
        self.popularity = torch.from_numpy(popularity).float().to(device)
        self.log_popularity = torch.log1p(self.popularity)
        self.titles = json.loads((bundle_dir / "titles.json").read_text(encoding="utf-8"))
        self.alpha = self.card["alpha"]

    def user_index(self, user_id: int) -> int | None:
        index = np.searchsorted(self.user_ids, user_id)
        if index < len(self.user_ids) and self.user_ids[index] == user_id:
            return int(index)
        return None

    def recommend(self, user_id: int, k: int) -> Recommendations:
        index = self.user_index(user_id)
        if index is None:
            top_indices = recommend_popular(
                self.popularity,
                torch.zeros(1, dtype=torch.long, device=self.device),
                k,
                exclude=None,
            )
            source = "popularity"
        else:
            top_indices = recommend(
                self.model,
                torch.tensor([index], device=self.device),
                k,
                exclude=self.seen,
                log_popularity=self.log_popularity,
                alpha=self.alpha,
            )
            source = "mf+pop"
        recommended_movies = [
            RecommendedMovie(int(self.movie_ids[i]), self.titles[i])
            for i in top_indices[0].tolist()
        ]
        return Recommendations(source, recommended_movies)


if __name__ == "__main__":
    import time

    from recommender.paths import SERVING_DIR

    device = torch.device("cpu")
    start = time.perf_counter()
    rec = Recommender(SERVING_DIR, device)
    print(f"loaded {rec.card['source_checkpoint']} in {time.perf_counter() - start:.2f}s")

    k = 10
    known = int(rec.user_ids[0])
    result = rec.recommend(known, k)
    print(f"\nuser {known} ({result.source}):")
    for movie in result.items:
        print(f"  {movie.movie_id:>7}  {movie.title}")

    assert result.source == "mf+pop" and len(result.items) == k
    assert all(type(m.movie_id) is int for m in result.items), "movie_id must be a plain int"
    seen_ids = set(rec.movie_ids[rec.seen.items_of(rec.user_index(known))].tolist())
    assert not seen_ids & {m.movie_id for m in result.items}, "recommended a seen movie"

    unknown = int(rec.user_ids[-1]) + 1
    result = rec.recommend(unknown, k)
    print(f"\nuser {unknown} ({result.source}):")
    for movie in result.items:
        print(f"  {movie.movie_id:>7}  {movie.title}")

    assert rec.user_index(unknown) is None
    assert result.source == "popularity" and len(result.items) == k

    n_calls = 100
    print()
    for name, user_id in (("known", known), ("cold", unknown)):
        start = time.perf_counter()
        for _ in range(n_calls):
            rec.recommend(user_id, k)
        ms = (time.perf_counter() - start) / n_calls * 1000
        print(f"latency ({name} user, {device}): {ms:.2f} ms/request")
    print("all checks passed")
