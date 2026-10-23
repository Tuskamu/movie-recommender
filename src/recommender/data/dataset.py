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
        if not split in SPLITS:
            raise ValueError(f"Splits must be one of {SPLITS}, but got {split!r}")
        self.paths = {f: out_dir / f"{split}_{f}.npy" for f in FIELDS}
        self.arrays = dict[str, np.ndarray] | None, None
        self.length = len(np.load(self.paths["ratings"], mmap_mode=True))

    def __len__(self):
        return self.length
    def __getstate__(self) -> dict:
        