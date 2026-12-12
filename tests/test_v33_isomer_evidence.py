"""Test the historical confusion census entirely on synthetic identities and peaks."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from scripts.v33.isomer_evidence import Acquisition, OpenPeaks, compatible, lost_to_db, measure, summarize

CASE = dict(
    uid="q",
    truth_key="A",
    key="A",
    truth_ik14="A",
    metric_key_t="A",
    ik14_t="A",
    mk="B",
    metric_key="B",
    ik14="B",
    same_formula=True,
)


def test_db_winner_does_not_imply_db_truth_or_isomer():
    rows = []
    for uid, origin, formula in [("a", 0, "C"), ("b", 1, "C"), ("c", 0, "CH")]:
        for key, c3, f, score in [("A", origin, "C", 0.0), ("B", 0, formula, 1.0)]:
            rows.append(
                dict(
                    uid=uid, mk=key, truth_key="A", score=score, formula=f, is_c3=c3, ik14=key, metric_key=key
                )
            )
    _, counts = lost_to_db(pl.DataFrame(rows))
    assert counts == dict(queries=3, reached=3, lost=3, db_top=3, db_truth=2, db_isomers=1)
    rows[0]["score"] = 1.0
    with pytest.raises(ValueError, match="ambiguous top"):
        lost_to_db(pl.DataFrame(rows))


def test_only_positive_known_compatible_energies_match():
    q = Acquisition(0, "[M+H]+", "positive", "timstof", "source", (30.0,), True)
    for other in [
        replace(q, mode="negative"),
        replace(q, adduct="[M+Na]+"),
        replace(q, ce=(30.0, 30.0)),
        replace(q, ce=()),
        replace(q, ce=(37.0,)),
        replace(q, domain="orbitrap"),
        replace(q, high_res=False),
    ]:
        assert not compatible(q, other, "strict")
    assert compatible(q, replace(q, ce=(36.0,)), "strict")
    assert not compatible(q, replace(q, ce=(36.0,)), "exact")
    assert not compatible(q, q, "cross_library")
    assert compatible(q, replace(q, lib="lab2"), "cross_library")


@pytest.fixture
def data(tmp_path):
    # 0 query, 1 truth replicate, 2/3 independent rival scans, 4 exact
    # query mirror and 5 rival mirror.
    mz = np.asarray(
        [
            [40, 50, 60, 70],
            [40, 50, 60, 80],
            [42, 52, 62, 72],
            [42, 52, 62, 82],
            [40, 50, 60, 70],
            [42, 52, 62, 72],
        ],
        dtype=np.float64,
    )
    np.save(tmp_path / "mz.npy", mz.ravel())
    np.save(tmp_path / "intensity.npy", np.ones(mz.size, dtype=np.float32))
    np.save(tmp_path / "peak_off.npy", np.arange(0, mz.size + 1, 4))
    md = pl.DataFrame(dict(row=range(6), mode=["positive"] * 6, precursor_mz=[200.0] * 6))
    lib = OpenPeaks(tmp_path, md)
    scans = {
        i: Acquisition(i, "[M+H]+", "positive", "timstof", "lab1" if i == 0 else "lab2", (20.0,), True)
        for i in range(6)
    }
    return lib, {"q": [0]}, scans


def test_copy_under_either_structure_cannot_supply_a_replicate(data):
    for refs, key in [({"A": [4], "B": [3]}, "truth_copy"), ({"A": [1], "B": [4]}, "rival_copy")]:
        result = measure(CASE, *data, refs, {})
        assert result[key] and not result["both_noncopy"]
        assert summarize([result])["strict"] == dict(n=0, abstain=1)
    one = measure(CASE, *data, {"A": [1], "B": [2, 5]}, {})
    assert one["margins"]["strict"] > 0.10
    assert "reverse" not in one


def test_reciprocal_assignment_and_alias_abstention(data):
    refs = {"A": [1], "B": [2, 3]}
    result = measure(CASE, *data, refs, {})
    assert min(result["reverse"]) > 0.10
    alias = measure(CASE, *data, refs, {"A": {"X"}, "B": {"X"}})
    assert alias == {"alias_overlap": True}
    missing = measure(CASE, *data, {"A": [1]}, {})
    summary = summarize([result, alias, missing])
    assert summary["strict"]["gt_0.10"] == 1 and summary["strict"]["abstain"] == 2
    assert summary["cross_library"]["n"] == 1 and summary["reciprocal"]["both_correct"] == 1


def test_source_balancing_and_exchange_support_without_truth_repeat(data):
    lib, own, scans = data
    adjusted = dict(scans)
    adjusted[2] = replace(scans[2], lib="lab1")
    pair = measure(CASE, lib, own, adjusted, {"A": [1], "B": [2, 3]}, {})
    assert min(pair["source_balanced"]) > 0.1
    rival_only = measure(CASE, lib, own, adjusted, {"B": [2, 3]}, {})
    assert rival_only["exact_rival"] and not rival_only["both_noncopy"]
    q = replace(scans[0], lib="enveda-180")
    mirror = replace(scans[1], lib="enveda-180_ext")
    assert compatible(q, mirror, "same_source_exact")
    assert not compatible(q, mirror, "cross_library")
