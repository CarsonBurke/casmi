import numpy as np
import polars as pl
import pytest

from scripts.discovery import external_prior_family as guard


def bits(rows):
    x = np.zeros((len(rows), 32), np.uint64)
    for i, ones in enumerate(rows):
        for j in ones:
            x[i, j // 64] |= np.uint64(1) << np.uint64(j % 64)
    return x


def test_alias_and_scaffold_chain():
    canonical = np.array(["A", "B", "C", "D", "E", "F", "G"], dtype="S14")
    df = pl.DataFrame(
        dict(
            mol_id=range(7),
            key=["A", "B", "C", "D", "E", "F", "Z"],
            train_ik14s=[["A"], ["A"], ["C"], ["D"], ["E"], ["F"], ["F"]],
        )
    )
    cert = np.array([10, 12, 12, 8, 13, 14, 16], np.uint64)
    initial = guard.static(df, canonical, cert, pl.Series(["", "", "ring", "ring", "", "", ""]))
    assert (initial == initial[0]).tolist() == [True, True, True, True, False, False, False]
    assert initial[5] == initial[6]
    assert initial[4] != initial[5]
    with pytest.raises(ValueError):
        guard.static(df, canonical, cert * 0, pl.Series([""] * 7))


def test_point65_inclusive_fold_and_full_word():
    a = bits([range(13), range(12), range(256, 269), range(1024, 1037)])
    b = bits([range(20), range(1024, 1044)])
    hit, _ = guard.hits(a, b)
    assert hit.tolist() == [True, False, False, True]


def test_blocked_contact_propagates_through_active_chain():
    # 0 blocked, 1 FIT. 2 has a contact with 0 at exactly .65.
    # 3 reaches 0 via 2. 4 shares a family with 1. 5 is independent.
    x = bits([range(20), range(100, 120), range(13), range(10), range(100, 115), range(200, 220)])
    state, fit, _ = guard.close(np.arange(6), np.array([True] + [False] * 5), np.arange(1, 7), x, 2)
    assert (state < 0).tolist() == [True, False, True, True, False, False]
    assert fit.tolist() == [False, True, False, False, True, False]
    assert state[1] == state[4] and state[5] != state[1]
