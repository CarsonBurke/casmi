"""Training source, embargo, answer loss and empty support invariants."""

import numpy as np
import polars as pl
import pytest

from scripts.v35 import retrieved_fit as r

A, B, C, D, E, F, G = [c * 14 for c in "ABCDEFG"]


def base():
    q = pl.DataFrame(
        dict(
            query_id=["q0", "q1", "q2", "q3"],
            owner_id=[10, 11, 12, 13],
            fold_id=[1] * 4,
            regime=["C2", "C2", "C2", "C3"],
            truth_key=[A, B, C, D],
            truth_formula=["m", "n", "r", "y"],
            aliases=[[A], [B], [C], [D]],
            sample_weight=[1.0, 2.0, 3.0, 4.0],
            admitted=[True] * 4,
        )
    )
    rows = pl.DataFrame(
        dict(
            query_id=["q0", "q0", "q1", "q1", "q2", "q2", "q2"],
            owner_id=[10, 10, 11, 11, 12, 12, 12],
            ik14=[A, B, B, E, G, F, F],
            metric_key=[A, B, B, E, G, F, F],
            issued_key=[A, B, "", E, E, F, F],
            formula=["m", "n", "n", "r", "m", "y", "y"],
            s_ret=[2.0, 1.0, 3.0, 2.0, 5.0, 4.0, 4.0],
            log_p_ppm=[1.0] * 7,
            log_p_iso=[0.0] * 7,
            is_c3=[0, 1, 0, 0, 1, 1, 0],
            exact_mass=[42.0] * 7,
            shard=["f"] * 7,
            source_row=list(range(7)),
        )
    )
    return q, rows


def test_reachable_miss_ineligible_and_empty():
    q, raw = base()
    q = r.accounting(q, raw.with_columns(pl.Series("top128", r.top128(raw))))
    assert r.summarize(q)["full"] == {"present": 2, "absent": 2, "reach": 0.5, "weighted": 0.3}
    kept, stats = r.certify(raw, {G}, {"m", "n", "r", "y"})
    assert stats["no_canonical"] == 1 and stats["wrong_key"] == 1
    assert kept.equals(r.certify(raw.reverse(), {G}, {"m", "n", "r", "y"})[0])
    q = r.contacts(q, kept)
    assert q["foreign_owner_ids"].to_list() == [[11], [12], [13], []]
    rows, start, y = r.ragged(q, kept)
    assert start.tolist() == [0, 2, 3, 4, 4]
    payload = r.reader(q, rows, start, y)
    assert (payload["target"] >= 0).tolist() == [True, False, False, False]
    assert payload["x"].shape == (4, 5)
    assert payload["full_present"].tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="target"):
        r.reader(q, rows, start, np.array([1 - y[0], -1, -1, -1]))


def test_nonfit_shared_alias_veto_transitive_and_separated():
    links = pl.DataFrame({"a": [B, E, A, F], "b": [A, B, F, C]})
    assert r.expand(links, {E, D}) == {A, B, C, D, E, F}
    q, raw = base()
    # The denied row might never survive key verification. It still vetoes
    # the whole training question on which the leak occurred.
    bad = raw.with_columns(pl.when(pl.col("source_row") == 2).then(pl.lit(D)).otherwise("ik14").alias("ik14"))
    chosen, counts = r.release_questions(q, bad, {D})
    assert counts["masked_db_owner"] == 1
    assert chosen["owner_id"].to_list() == [10, 12, 13]


def test_denied_key_cannot_reenter_as_spelling_or_target():
    _, raw = base()
    kept, stats = r.certify(raw, {A, B}, {"m", "n", "y"})
    assert kept["issued_key"].to_list() == [F] and stats["forbidden"] == 3
    assert set(r.NAMES) == {"s_ret", "log_p_ppm", "log_p_iso", "is_c3", "exact_mass"}
