from __future__ import annotations

from pathlib import Path

import numpy as np


class UserItems:
    """For each user, the items they interacted with."""

    def __init__(self, offsets: np.ndarray, items: np.ndarray) -> None:
        self.offsets = offsets
        self.items = items 

    @classmethod
    def from_pairs(cls, users: np.ndarray, items: np.ndarray, n_users: int) -> UserItems:
        order = np.argsort(users, kind="stable")
        items_sorted = items[order]

        counts = np.bincount(users, minlength=n_users)
        offsets = np.zeros(n_users + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)

        return cls(offsets, items_sorted)

    def save(self, directory: Path, prefix: str) -> None:
        np.save(directory / f"{prefix}_offsets.npy", self.offsets)
        np.save(directory / f"{prefix}_items.npy", self.items)

    @classmethod
    def load(cls, directory: Path, prefix: str) -> UserItems:
        offsets = np.load(directory / f"{prefix}_offsets.npy", mmap_mode="r")
        items = np.load(directory / f"{prefix}_items.npy", mmap_mode="r")
        return cls(offsets, items)

    def items_of(self, user: int) -> np.ndarray:
        return self.items[self.offsets[user] : self.offsets[user + 1]]

    def count(self, user: int) -> int:
        return int(self.offsets[user + 1] - self.offsets[user])


if __name__ == "__main__":
    # Toy data: 4 users (user 3 has no rows), 5 interactions
    users = np.array([2, 0, 2, 1, 0], dtype=np.int32)
    items = np.array([5, 3, 7, 1, 4], dtype=np.int32)
    n_users = 4

    ui = UserItems.from_pairs(users, items, n_users)
    print("offsets:", ui.offsets)
    print("items  :", ui.items, ui.items.dtype)
    for u in range(n_users):
        print(f"user {u}: items={ui.items_of(u)}  count={ui.count(u)}")

    assert ui.items_of(0).tolist() == [3, 4]
    assert ui.items_of(1).tolist() == [1]
    assert ui.items_of(2).tolist() == [5, 7]
    assert ui.items_of(3).tolist() == []  # user with no rows -> empty, not IndexError
    assert all(ui.count(u) == len(ui.items_of(u)) for u in range(n_users))
    assert sum(ui.count(u) for u in range(n_users)) == len(items)
    assert ui.items.dtype == np.int32 and ui.offsets.dtype == np.int64
    print("all checks passed")
