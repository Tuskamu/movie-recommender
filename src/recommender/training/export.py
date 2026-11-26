"""Build the self-contained serving bundle that the API loads.

Usage:
    python -m recommender.training.export artifacts/<checkpoint>.pt --dataset ml-32m --alpha 0.2

Training side only. The API reads the produced files and never touches data/.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recommender.data.user_items import UserItems
from recommender.paths import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SERVING_DIR

SPLITS = ("train", "val", "test")


def export(checkpoint: Path, dataset: str, alpha: float, out_dir: Path) -> dict:
    data_dir = PROCESSED_DIR / dataset
    meta = json.loads((data_dir / "metadata.json").read_text())
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weights + ID mappings, copied as they are
    shutil.copy2(checkpoint, out_dir / "model.pt")
    for name in ("user_ids.npy", "movie_ids.npy"):
        shutil.copy2(data_dir / name, out_dir / name)

    # 2. Popularity: #train ratings per movie (cold-start fallback and blend prior)
    train_movies = np.load(data_dir / "train_movies.npy")
    popularity = np.bincount(train_movies, minlength=n_movies).astype(np.int32)
    np.save(out_dir / "popularity.npy", popularity)

    # 3. Everything each known user has rated (all splits): never to recommend at serving time
    seen = UserItems.from_pairs(
        np.concatenate([np.load(data_dir / f"{s}_users.npy") for s in SPLITS]),
        np.concatenate([np.load(data_dir / f"{s}_movies.npy") for s in SPLITS]),
        n_users,
    )
    seen.save(out_dir, "seen")

    # 4. Titles aligned with model indices:
    movie_ids = np.load(data_dir / "movie_ids.npy")
    movies = pd.read_csv(RAW_DIR / dataset / "movies.csv", index_col="movieId")
    titles = movies.loc[movie_ids, "title"].tolist()
    with open(out_dir / "titles.json", "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)

    # 5. Model card:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    card = {
        "dataset": dataset,
        "source_checkpoint": checkpoint.name,
        "n_users": n_users,
        "n_movies": n_movies,
        "dim": int(state["user_factors.weight"].shape[1]),
        "alpha": alpha,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_dir / "model_card.json", "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)

    # Sanity checks:
    assert len(titles) == n_movies == len(popularity)
    assert len(seen.offsets) == n_users + 1
    assert state["user_factors.weight"].shape[0] == n_users
    assert state["movie_factors.weight"].shape[0] == n_movies
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the serving bundle for the API.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", default="ml-32m")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--out-dir", type=Path, default=SERVING_DIR)
    args = parser.parse_args()

    card = export(args.checkpoint, args.dataset, args.alpha, args.out_dir)
    print(json.dumps(card, indent=2))
    print(f"\nbundle -> {args.out_dir.relative_to(PROJECT_ROOT)}")
    for path in sorted(args.out_dir.iterdir()):
        print(f"  {path.name:<20} {path.stat().st_size / 1e6:8.2f} MB")
