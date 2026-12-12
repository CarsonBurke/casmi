import numpy as np
import polars as pl
import pytest

from scripts.discovery import far_panel as panel
from scripts.discovery import far_panel_release as freeze
from scripts.discovery import far_panel_replay as replay


def ident(letter):
    return letter * 14


def test_alias_support_follows_mixed_transitive_links():
    def keys(*letters):
        return np.array([ident(letter) for letter in letters], dtype="S14")

    groups = [[ident("A")], [ident("D")]]
    result = panel.expand(groups, [(keys("A", "C"), keys("B", "B")), (keys("E"), keys("C"))])
    assert result == [tuple(keys("A", "B", "C", "E")), (ident("D").encode(),)]


def physical():
    return pl.DataFrame(
        {
            "spectrum_id": ["s5", "s6", "s7"],
            "molecule_id": ["x", "x", "y"],
            "precursor_mz": [204.0, 204.0, 237.0],
            "adduct": ["[M+H]+"] * 3,
            "collision_energy_ev": [[10.0], [20.0], [18.0]],
            "instrument_type": ["X"] * 3,
            "ms2_mzs": [[10.0, 20.0, 30.0]] * 3,
            "ms2_normalized_intensities": [[0.2, 0.3, 0.5]] * 3,
        }
    )


def test_arm_isolation_and_preservation():
    source = physical()
    q = pl.DataFrame({"id": ["y", "x"], "opaque": ["a", "b"], "scan_ids": [[7], [5, 6]]})
    actual = freeze.project(source, q)
    assert actual["molecule_id"].to_list() == ["a", "b", "b"]
    assert actual["spectrum_id"].to_list() == [panel.identifier("scan/s" + str(i)) for i in (7, 5, 6)]
    assert actual["precursor_mz"].to_list() == [237.0, 204.0, 204.0]
    bad = source.with_columns(truth_key=pl.lit("x"))
    with pytest.raises(ValueError, match="nonphysical"):
        freeze.project(bad, q)
    control = freeze.negative(actual)
    intensities = "ms2_normalized_intensities"
    assert actual.drop(intensities).equals(control.drop(intensities))
    assert control[intensities].list.sort().equals(actual[intensities])
    assert freeze.negative(actual).equals(control)


def test_eligibility_uses_no_model_outcome():
    n = 4
    values = {
        "approved": [True, True, True, False],
        "is_np_like_owner": [True] * n,
        "is_e180_owner": [False] * n,
        "complete": [True] * n,
        "id": ["z", "x", "w", "v"],
        "regime": ["C3", "C2", "C3", "C3"],
        "searchable": [False, True, False, False],
        "curated": [False] * n,
        "isomer": [False, True, False, False],
        "old_skeleton": [False, False, True, False],
    }
    q = pl.DataFrame(values | {name: [False] * n for name in ("old_near", "old_scaffold", "old_alias")})
    assert panel.qualify(q)["selected"].to_list() == [True, True, False, False]
    assert panel.qualify(q.with_columns(rr=pl.lit(1.0)))["selected"].equals(panel.qualify(q)["selected"])


def test_connected_family_does_not_combine_acyclic_owners(monkeypatch):
    q = pl.DataFrame(
        {
            "skeleton": [1, 1, 3, 4, 5],
            "scaffold": ["", "A", "A", "", ""],
            "family_id": ["p", "q", "r", "s", "t"],
        }
    )
    scores = np.eye(5)
    scores[2, 3] = 0.65
    monkeypatch.setattr(freeze, "tanimoto", lambda left, right: scores)
    assert freeze.components(q, None).tolist() == [0, 0, 0, 0, 4]


def judge():
    return pl.DataFrame(
        {
            "opaque": ["q1", "q2", "q3", "q4"],
            "smiles": ["s1", "s2", "s3", "s4"],
            "truth_key": [ident(letter) for letter in "ABCD"],
            "regime": ["C3", "C3", "C3", "C2"],
            "naturally_absent": [True, True, False, False],
        }
    )


def test_first_rank_and_family_accounting(monkeypatch):
    q = judge()

    def lookup(candidates, *args, **kwargs):
        assert candidates == ["s1", "s1", "s4", "s3"]
        return np.asarray([ident(x) for x in "AADC"], dtype="S14")

    monkeypatch.setattr(replay, "keys_sharing", lookup)
    issued = pl.DataFrame(
        {"molecule_id": q["opaque"], "smiles": [["s1", "s1"], [], ["s4", "s3"], []]}, schema=replay.SCHEMA
    )
    rr = replay.grade_rows(issued, q)
    assert rr.tolist() == [1.0, 0.0, 0.5, 0.0]
    scores = replay.aggregates(q, np.array([1, 1, 2, 3]), rr)
    assert scores["natural"]["n"] == 2 and scores["natural"]["families"] == 1
    assert scores["natural"]["mrr_ci95"] == [0.5, 0.5]
    assert scores["all"]["mrr25"] == 0.375


@pytest.mark.parametrize("mode", ["dropped", "duplicated", "extra", "oversized", "out_of_order"])
def test_reject_foreign_or_partial_predictions(mode):
    q = judge()
    rows = pl.DataFrame({"molecule_id": q["opaque"], "smiles": [[]] * 4}, schema=replay.SCHEMA)
    invalid = {
        "dropped": rows.head(3),
        "duplicated": rows[[0, 0, 2, 3]],
        "extra": rows.with_columns(score=pl.lit(0.0)),
        "oversized": rows.with_columns(smiles=pl.lit(["s"] * 26)),
        "out_of_order": rows.reverse(),
    }
    with pytest.raises(ValueError):
        replay.grade_rows(invalid[mode], q)


def test_metadata_ties_response_to_input(tmp_path):
    path = tmp_path / "offers.parquet"
    frame = pl.DataFrame({"value": [0]})
    info = {"casmi.raw": "q", "casmi.fit_scans": "s", "casmi.fit_owners": "o"}
    frame.write_parquet(path, metadata=info)
    marks = {
        key: {"sha256": name}
        for key, name in zip(
            ("query/test.parquet", "placebo/test.parquet", "fit/scans.parquet", "fit/owners.parquet"),
            "qpso",
            strict=True,
        )
    }
    replay.check_binding(path, "query", marks)
    with pytest.raises(ValueError, match="wrong proposal input"):
        replay.check_binding(path, "placebo", marks)
    frame.write_parquet(path, metadata=info | {"casmi.fit_owners": "unknown"})
    with pytest.raises(ValueError, match="fit/owners"):
        replay.check_binding(path, "query", marks)
