import numpy as np
import polars as pl

from scripts.v33.ion_pairs import components, exclusive_owners, nearest


def test_nearest_unique_measured_neighbors():
    cells = pl.DataFrame(
        dict(group=[1, 1, 1, 2, 2, 3, 3], ix=[0, 1, 2, 0, 1, 2, 3], scan_id=[5, 8, 13, 3, 10, 14, 15])
    )
    fp = np.array([[3], [7], [8], [24]], np.uint64)
    assert nearest(cells, fp) == [(0, 1, 3, 10, 2 / 3), (2, 3, 14, 15, 0.5)]
    assert nearest(cells.reverse(), fp) == nearest(cells, fp)


def test_formula_and_skeleton_connected_components():
    rows = [("A", 1, 2), ("B", 3, 4), ("C", 5, 6), ("B", 2, 7), ("D", 6, 9)]
    a, b, c, d, e = components(rows)
    assert a == b == d and c == e and a != c
    assert components(rows[::-1])[::-1] == components(rows)


def test_alias_quarantine_excludes_collisions_on_either_source():
    df = pl.DataFrame(
        dict(
            mol_id=range(6),
            key=list("ABCDEF"),
            train_ik14s=[["A"], ["Q"], ["Q"], ["R"], [], ["F"]],
            fold=[1, 1, 3, 1, 1, 0],
            sk=[1, 2, 3, 4, 0, 6],
        )
    )
    extra = pl.DataFrame(dict(key=["S"], metric_key=["R"], ik14=["W"]))
    assert exclusive_owners(df, extra)["mol_id"].to_list() == [0]
