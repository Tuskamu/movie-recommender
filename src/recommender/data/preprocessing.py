from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RATING_DTYPES = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int32"}


class Ratings(NamedTuple):
    """Parallel arrays: position i in every array describes the same rating."""

    users: np.ndarray
    movies: np.ndarray
    ratings: np.ndarray

    def __len__(self) -> int:
        return len(self.ratings)

    def select(self, mask: np.ndarray) -> Ratings:
        """Apply the same mask to all arrays."""
        return Ratings(self.users[mask], self.movies[mask], self.ratings[mask])


@dataclass
class ProcessedData:
    dataset: str
    val_frac: float
    test_frac: float
    train: Ratings
    val: Ratings
    test: Ratings
    user_ids: np.ndarray  # sorted raw userIds; position = index
    movie_ids: np.ndarray  # sorted raw movieIds; position = index
    val_limit: int
    test_limit: int
    n_cold_val: int
    n_cold_test: int


# ---------- 1. Load ----------


def load_ratings(dataset: str) -> tuple[Ratings, np.ndarray]:
    """Read ratings.csv; return rating arrays and timestamps separately."""
    df = pd.read_csv(
        RAW_DIR / dataset / "ratings.csv",
        usecols=list(RATING_DTYPES),
        dtype=RATING_DTYPES,
    )
    data = Ratings(df["userId"].to_numpy(), df["movieId"].to_numpy(), df["rating"].to_numpy())
    timestamps = df["timestamp"].to_numpy()
    return data, timestamps


# ---------- 2. Cutoffs ----------


def compute_cutoffs(timestamps: np.ndarray, val_frac: float, test_frac: float) -> tuple[int, int]:
    if not (0 < val_frac and 0 < test_frac and val_frac + test_frac < 1):
        raise ValueError(f"invalid fractions: val={val_frac}, test={test_frac}")

    val_start_frac = 1 - val_frac - test_frac
    test_start_frac = 1 - test_frac
    val_limit = np.quantile(timestamps, val_start_frac, method="lower")
    test_limit = np.quantile(timestamps, test_start_frac, method="lower")
    return int(val_limit), int(test_limit)


# ---------- 3. Split ----------


def split_by_time(
    data: Ratings, timestamps: np.ndarray, val_limit: int, test_limit: int
) -> tuple[Ratings, Ratings, Ratings]:
    train_mask = timestamps < val_limit
    val_mask = (timestamps >= val_limit) & (timestamps < test_limit)
    test_mask = timestamps >= test_limit

    train, val, test = data.select(train_mask), data.select(val_mask), data.select(test_mask)
    assert len(train) + len(val) + len(test) == len(data), "rows lost or duplicated in split"
    return train, val, test


# ---------- 4. Mapping (train only) ----------


def build_mapping(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq_ids, index = np.unique(ids, return_inverse=True)
    return uniq_ids, index.astype(np.int32)


# ---------- 5. Encode val/test ----------


def encode_warm(split: Ratings, user_ids: np.ndarray, movie_ids: np.ndarray) -> tuple[Ratings, int]:
    """Keep rows whose user and movie exist in train. Encode them. Return (warm, n_cold)."""
    warm_mask = np.isin(split.users, user_ids) & np.isin(split.movies, movie_ids)
    warm = split.select(warm_mask)

    encoded = Ratings(
        np.searchsorted(user_ids, warm.users).astype(np.int32),
        np.searchsorted(movie_ids, warm.movies).astype(np.int32),
        warm.ratings,
    )
    n_cold = len(split) - len(warm)
    return encoded, n_cold


# ---------- Pipeline ----------


def preprocess(dataset: str, val_frac: float = 0.1, test_frac: float = 0.1) -> ProcessedData:
    data, timestamps = load_ratings(dataset)
    val_limit, test_limit = compute_cutoffs(timestamps, val_frac, test_frac)
    train, val, test = split_by_time(data, timestamps, val_limit, test_limit)
    del data, timestamps  # full arrays no longer needed; free before encoding

    user_ids, train_users = build_mapping(train.users)
    movie_ids, train_movies = build_mapping(train.movies)
    train = Ratings(train_users, train_movies, train.ratings)

    val, n_cold_val = encode_warm(val, user_ids, movie_ids)
    test, n_cold_test = encode_warm(test, user_ids, movie_ids)

    return ProcessedData(
        dataset=dataset,
        val_frac=val_frac,
        test_frac=test_frac,
        train=train,
        val=val,
        test=test,
        user_ids=user_ids,
        movie_ids=movie_ids,
        val_limit=val_limit,
        test_limit=test_limit,
        n_cold_val=n_cold_val,
        n_cold_test=n_cold_test,
    )


# ---------- 6. Save ----------


def fmt_date(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def save_processed(p: ProcessedData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [("train", p.train), ("val", p.val), ("test", p.test)]
    for split_name, split in splits:
        for field, arr in split._asdict().items():
            np.save(out_dir / f"{split_name}_{field}.npy", arr)
    np.save(out_dir / "user_ids.npy", p.user_ids)
    np.save(out_dir / "movie_ids.npy", p.movie_ids)

    metadata = {
        "dataset": p.dataset,
        "n_users": len(p.user_ids),
        "n_movies": len(p.movie_ids),
        "val_frac": p.val_frac,
        "test_frac": p.test_frac,
        "val_limit": p.val_limit,
        "test_limit": p.test_limit,
        "val_start_date": fmt_date(p.val_limit),
        "test_start_date": fmt_date(p.test_limit),
        "n_train": len(p.train),
        "n_val_warm": len(p.val),
        "n_test_warm": len(p.test),
        "n_val_cold": p.n_cold_val,
        "n_test_cold": p.n_cold_test,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    import sys

    dataset = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
    p = preprocess(dataset)
    save_processed(p, PROCESSED_DIR / dataset)

    print(f"n_users={len(p.user_ids)}  n_movies={len(p.movie_ids)}")
    print(f"cutoffs: val >= {fmt_date(p.val_limit)}, test >= {fmt_date(p.test_limit)}")
    splits = [("train", p.train, 0), ("val", p.val, p.n_cold_val), ("test", p.test, p.n_cold_test)]
    for name, split, n_cold in splits:
        dtypes = f"{split.users.dtype},{split.movies.dtype},{split.ratings.dtype}"
        print(f"{name:<5} warm={len(split):>7}  cold={n_cold:>6}  dtypes={dtypes}")
    print(f"saved -> {(PROCESSED_DIR / dataset).relative_to(PROJECT_ROOT)}")
