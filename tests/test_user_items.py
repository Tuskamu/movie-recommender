from __future__ import annotations

import numpy as np
import pytest

from recommender.data.user_items import UserItems


@pytest.fixture
def toy() -> UserItems:
    users = np.array([2, 0, 2, 1, 0], dtype=np.int32)
    items = np.array([5, 3, 7, 1, 4], dtype=np.int32)
    n_users = 4
    return UserItems.from_pairs(users, items, n_users)


def test_items_of_returns_each_users_items(toy):
    assert toy.items_of(0).tolist() == [3, 4]
    assert toy.items_of(1).tolist() == [1]
    assert toy.items_of(2).tolist() == [5, 7]


def test_user_with_no_rows_is_empty(toy):
    assert toy.items_of(3).tolist() == []


def test_counts_sum_to_number_of_rows(toy):
    assert all(toy.count(u) == len(toy.items_of(u)) for u in range(4))
    assert sum(toy.count(u) for u in range(4)) == 5


def test_dtypes(toy):
    assert toy.items.dtype == np.int32 and toy.offsets.dtype == np.int64


def test_save_and_load_roundtrip(toy, tmp_path):
    toy.save(tmp_path, "x")
    new_toy = UserItems.load(tmp_path, "x")
    assert np.array_equal(toy.items, new_toy.items)
    assert np.array_equal(toy.offsets, new_toy.offsets)
