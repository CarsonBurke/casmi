"""`casmi.omni.mine`: the mined lists a run trains on (which uniform rows go, what stays and in what order, which
rows are marked near) and the margins selection reads, on hand-built tables."""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.e2s.kgroups import NEAREST, NP_KIND, TRUTH, UNIFORM
from casmi.e2s.ktrain import Groups
from casmi.omni.data import MINED, Lists, UnitConfig, unit_epoch
from casmi.omni.mine import margins, mined_table

a = lambda *x: np.array(x, np.int64)  # noqa: E731

# Group 0: members 10, 11; truths, two NEAREST of 10, one of 11, three uniform rows, an np row. Group 1: one member.
LIST = [  # row, kind, owner, key
    (10, TRUTH, 10, "T0"), (11, TRUTH, 11, "T1"), (20, NEAREST, 10, "N0"), (21, NEAREST, 10, "N1"),
    (22, NEAREST, 11, "N2"), (30, UNIFORM, 10, "U0"), (31, UNIFORM, 11, "U1"), (32, UNIFORM, 10, "U2"),
    (40, NP_KIND, 11, "P0"), (12, TRUTH, 12, "T2"), (33, UNIFORM, 12, "U3")]


def groups(tmp_path) -> Groups:
    col = lambda i: [e[i] for e in LIST]  # noqa: E731
    grp = [0] * 9 + [1] * 2
    pl.DataFrame({"group": grp, "kind": col(1), "owner": col(2), "key": col(3), "row": col(0), "drawn": False},
                 schema_overrides={"kind": pl.UInt8}).write_parquet(tmp_path / "cands.parquet")
    return Groups(mol_id=a(10, 11, 12), row=a(0, 1, 2), list_row=a(10, 11, 12), group=a(0, 0, 1),
                  is_r=np.zeros(3, bool), held=np.zeros(3, bool), e180=np.zeros(3, bool), spec_off=a(0, 2, 4, 6),
                  spec=np.arange(6), truth_pos=a(0, 1, 0), g_off=a(0, 9, 11), l_row=np.array(col(0)),
                  l_kind=np.array(col(1)), l_owner=np.array(col(2)), l_drawn=np.zeros(11, bool))


def test_mined_table_replaces_uniform_rows_one_for_one(tmp_path):
    g = groups(tmp_path)
    picked = pl.DataFrame({"group": [0, 0], "row": [100, 101], "key": ["M0", "M1"]})
    t = mined_table(g, tmp_path, picked)
    assert t.columns == ["group", "row", "kind", "key", "near", "logw"] and (t["logw"] == 0).all()
    g0 = t.filter(pl.col("group") == 0)
    # Truths out (kgroups supplies them); the first two uniform rows replaced, the third kept; mined rows last.
    assert g0["row"].to_list() == [20, 21, 22, 32, 40, 100, 101]
    assert g0["kind"].to_list() == [NEAREST, NEAREST, NEAREST, UNIFORM, NP_KIND, MINED, MINED]
    assert g0["near"].to_list() == [10, -1, 11, -1, -1, -1, -1]  # each owner's first NEAREST row
    assert g0["key"].to_list() == ["N0", "N1", "N2", "U2", "P0", "M0", "M1"]
    assert t.filter(pl.col("group") == 1)["row"].to_list() == [33]  # a group with nothing picked keeps its list


def test_mined_lists_delete_what_kgroups_lists_delete(tmp_path):
    """With nothing picked the mined lists are kgroups' own: the same units, deleted members included."""
    g = groups(tmp_path)
    mined_table(g, tmp_path, pl.DataFrame(schema={"group": pl.Int64, "row": pl.Int64, "key": pl.String})
                ).write_parquet(tmp_path / "m.parquet")
    vocab = np.array(sorted({e[3] for e in LIST}))
    key = np.searchsorted(vocab, [e[3] for e in LIST])
    base, mined = Lists.of_groups(g, key), Lists.mined(g, key, tmp_path / "m.parquet", vocab)
    assert not mined.weighted and (mined.row == base.row).all() and (mined.kind == base.kind).all()
    ct = type("CT", (), {"frags": np.ones(128, np.int64)})()
    for share in (0.0, 1.0):
        cfg = UnitConfig(spectra_per_mol=2, delete_share=share, delete_near=1)
        assert unit_epoch(g, base, ct, cfg, 0)[0].col.tolist() == unit_epoch(g, mined, ct, cfg, 0)[0].col.tolist()


def test_margins_take_each_rows_largest_over_its_groups_queries(tmp_path):
    (tmp_path / "scores").mkdir()
    t = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1, 2, 2], "ik14": ["T", "A", "B", "T", "A", "B", "T", "A"],
                      "is_true": [True, False, False, True, False, False, True, False], "group": [5] * 6 + [6] * 2,
                      "row": [0, 1, 2, 0, 1, 2, 3, 4]}, schema_overrides={"qid": pl.UInt32})
    t.write_parquet(tmp_path / "table.parquet")
    score = [1.0, 2.0, 0.5, 3.0, 1.0, None, None, 9.0]  # query 2's truth unscored: its rows are left out
    t.select("qid", "ik14").with_columns(score=pl.Series(score)).write_parquet(tmp_path / "scores/s.parquet")
    m = margins(tmp_path, "s").sort("ik14")
    assert m["group"].to_list() == [5, 5] and m["ik14"].to_list() == ["A", "B"]
    assert m["margin"].to_list() == [1.0, -0.5] and m["beats"].to_list() == [1, 0] and m["queries"].to_list() == [2, 1]
    assert m["srow"].to_list() == [1, 2]
