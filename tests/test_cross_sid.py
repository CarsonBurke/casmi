import numpy as np

from scripts.discovery import cross_sid_build as build


def test_literal_collision_and_stereo():
    a = np.frombuffer(b"C[C@@H]CC[C@H]CL", np.uint8)
    offsets = np.array([0, 8, 15, 16], np.int64)
    q = np.frombuffer(b"C[C@H]CC[C@@H]C", np.uint8)
    ptr = np.array([0, 7, 15], np.int64)
    assert build.match(a, offsets, q, ptr, build.index(q, ptr)).tolist() == [1, 0, -1]


def test_duplicate_and_masked_addresses():
    result = (np.array([0, 1, 2, 3, 0]), 4, np.array([0, 0, 1, 2]), np.array([0, 1, 2, 3], np.int32))
    args = (result, np.array([0, 2, 4]), np.array([1, 2]), np.array([2]))
    exact = build.project(*args, False)
    raw = build.project(*args, True)
    assert exact["sid"].tolist() == [-1, 2, 3, -1, -1]
    assert exact["allowed"].tolist() == [False, False, True, False, False]
    assert raw["sid"].tolist() == [0, -1, 3, -1, 0]
    assert raw["group"].tolist() == [0, -1, 1, -1, 0]


def test_guided_slot_contract():
    import polars as pl
    import pytest

    slots = pl.DataFrame(
        dict(
            qid=[1, 1, 3],
            slot=[0, 1, 0],
            score=[4, 4, 6],
            member=[True, True, False],
            written=[False] * 3,
            in_pubchem=[False] * 3,
            in_lotus=[True, False, False],
            in_coconut=[False, True, False],
        )
    )
    build.guided(slots)
    for col, values in (("slot", [0, 2, 0]), ("score", [4, 5, 6]), ("member", [False, True, False])):
        with pytest.raises(ValueError):
            build.guided(slots.with_columns(pl.Series(col, values)))


def test_exclusion_reuse_is_column_specific(monkeypatch):
    from types import SimpleNamespace

    import polars as pl

    rows = pl.DataFrame(dict(smiles=["C", "CO"], ik14=["A", "B"]))
    first = SimpleNamespace(
        sid=np.array([0, 1]),
        group=np.array([0, 0]),
        count=np.ones(2),
        representative=np.ones(2, bool),
        allowed=np.ones(2, bool),
        alias_sid=np.array([1, 0]),
        alias_group=np.zeros(2),
        alias_count=np.ones(2),
    )

    def scan(values, raw):
        assert values.to_list() == (["D"] if raw else ["O"])
        return np.array([0]), 1, np.array([0]), np.array([2], np.int32)

    monkeypatch.setattr(build, "scan", scan)
    args = (np.array([0, 2, 3]), np.array([2, 1]), np.array([], np.int64), (rows, first))
    exact, n = build.resolve(pl.Series("smiles", ["CO", "C", "O"]), False, *args)
    alt, k = build.resolve(pl.Series("ik14", ["A", "D", "B"]), True, *args)
    assert n == k == 2
    assert exact["sid"].tolist() == [1, 0, 2]
    assert alt["sid"].tolist() == [1, 2, 0]
    assert exact["group"].tolist() == [0, 0, 1]
