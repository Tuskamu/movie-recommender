from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")
FIELDS = ("users", "movies", "ratings")


class RatingsDataset(Dataset):
    def __init__(self, out_dir: Path, split: str) -> None:
        if split not in SPLITS:
            raise ValueError(f"Splits must be one of {SPLITS}, but got {split!r}")
        self.paths = {f: out_dir / f"{split}_{f}.npy" for f in FIELDS}
        self.arrays: dict[str, np.ndarray] | None = None
        self.length = len(np.load(self.paths["ratings"], mmap_mode="r"))

    def __len__(self):
        return self.length

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["arrays"] = None
        return state

    def _open(self) -> dict[str, np.ndarray]:
        if self.arrays is None:
            self.arrays = {f: np.load(p, mmap_mode="r") for f, p in self.paths.items()}
        return self.arrays

    def __getitem__(self, idx) -> tuple[Tensor, Tensor, Tensor]:
        self._open()
        idx = np.sort(np.asarray(idx))
        users, movies, ratings = (torch.from_numpy(np.asarray(self.arrays[f][idx])) for f in FIELDS)
        return users, movies, ratings


if __name__ == "__main__":
    import sys
    import time

    from torch.utils.data import BatchSampler, DataLoader, RandomSampler

    from recommender.data.preprocessing import PROCESSED_DIR

    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
    ds = RatingsDataset(PROCESSED_DIR / dataset_name, "train")
    loader = DataLoader(
        ds,
        sampler=BatchSampler(RandomSampler(ds), batch_size=1024, drop_last=False),
        batch_size=None,
    )

    users, movies, ratings = next(iter(loader))
    print(f"rows={len(ds)}  batches={len(loader)}")
    for name, t in [("users", users), ("movies", movies), ("ratings", ratings)]:
        print(f"{name:<8} shape={tuple(t.shape)}  dtype={t.dtype}")

    start = time.perf_counter()
    seen = sum(len(batch[0]) for batch in loader)
    elapsed = time.perf_counter() - start
    assert seen == len(ds), f"saw {seen} rows, expected {len(ds)}"
    print(f"full epoch: {seen} rows in {elapsed:.2f}s")
