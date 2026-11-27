"""Focused fixtures for C3 routing budget and acquisition-binding behavior."""

import numpy as np
import polars as pl
import pytest

from casmi.isoformer.c3_router import acquisition_guard, four_reader_slate, load_queries, request_table


def test_acquisition_guard_requires_measured_ce_or_supported_domains(tmp_path):
    domains = ["orbitrap", "qtof", "timstof", "orbitrap", None]
    pl.DataFrame({"domain": domains}).write_parquet(tmp_path / "meta.parquet")
    np.save(tmp_path / "ce.npy", [[np.nan, np.nan]] * 3 + [[35., np.nan], [np.nan, np.nan]])
    q = pl.DataFrame({"qid": [5, 4, 3, 2, 1], "spectra": [[4], [3], [2, 1], [0], []]})
    assert acquisition_guard(q, tmp_path)["admit"].to_list() == [False, True, True, False, False]
    repeated = q.with_columns(spectra=pl.lit([0]))
    with pytest.raises(ValueError, match="more than one"):
        acquisition_guard(repeated, tmp_path)


def test_routing_fixes_quota_before_the_guard_and_uses_ascending_qid_ties():
    q = pl.DataFrame({"qid": list(range(10)), "spectra": [[k] for k in range(10)]})
    p = pl.DataFrame({"qid": [9, 1, 2, 3], "p_absent": [.9, .9, .9, .5]})
    guard = q.select("qid", admit=pl.col("qid") != 1)
    route = request_table(p, q, guard)
    assert route["qid"].to_list() == [2]
    assert route["p_absent"].to_list() == [.9]


def test_nomination_filters_nonfinite_kin2_written_candidates():
    raw = pl.DataFrame({
        "qid": [5, 5, 5, 5], "ik14": ["A", "B", "C", "D"],
        "mkey": ["A" * 14, "A" * 14, "C" * 14, "D" * 14],
        "omni_total": [float("nan"), 2., 1., 4.],
        "joint_mean": [999., .8, .9, 0.],
        "anb_wmean": [0., 0., .1, .2],
        "lib_sim_max": [0., .2, .3, .4],
    })
    pack = raw.select("qid", "ik14", ok=pl.col("ik14") != "D")
    assert set(four_reader_slate(raw, pack, 1)["ik14"]) == {"B", "C"}


def test_live_query_loader_applies_the_incumbent_positional_binding_only_when_needed(tmp_path):
    p = tmp_path / "queries.parquet"
    pl.DataFrame({"molecule_id": ["b", "a"], "spectra": [[2, 1], [8]]}).write_parquet(p)
    native = load_queries(p)
    assert native.schema["qid"] == pl.UInt32
    assert native.rows() == [(0, [2, 1]), (1, [8])]
    native.with_columns(qid=pl.Series([170, 50], dtype=pl.UInt32)).write_parquet(p)
    assert load_queries(p).rows() == [(170, [2, 1]), (50, [8])]
