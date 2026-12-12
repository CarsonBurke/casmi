import numpy as np
import polars as pl
import pytest

from scripts.discovery.v13_ko_rank_inputs import Judge, without_f5


def test_ranked_keys_pay_alias_once_and_keep_cutoff_and_miss():
    table = pl.DataFrame(
        {
            "qid": [4] * 27 + [2],
            "ik14": [str(i).zfill(3) for i in range(28)],
        }
    )
    targets = pl.DataFrame({"qid": [4, 2], "truth_key": ["T", "absent"]})
    keys = ["A", "A", *[f"r{i}" for i in range(23)], "T", "x", "B"]
    judge = Judge(table, targets, keys)
    x = np.zeros(len(keys))
    first = judge.grade(x)
    assert first.head.tolist() == ["B", "A"]
    assert first.rr.tolist() == [0.0, 1 / 25]
    x[-2] += 1
    assert judge.grade(x).rr.tolist() == [0.0, 0.0]


def test_ko_rejects_combined_family_and_drops_all_f5_aliases():
    rows = pl.DataFrame({"fwd5_eff": [1], "fwd_v5_bilat": [1], "fwd6_ll": [1]})
    assert without_f5(rows).columns == ["fwd6_ll"]
    with pytest.raises(ValueError, match="premixed"):
        without_f5(rows.with_columns(fwd_v13_family=1))
