from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import casmi.bench as bench
from casmi import receipt
from casmi.bench import Bench, build
from casmi.bench.__main__ import paired_intervals, query_rr, summarize
from casmi.bench.build import take_rows
from casmi.bench.membership import classify


def test_project_raw_rows_in_source_order(tmp_path: Path):
    path = tmp_path / "raw.parquet"
    frame = pl.DataFrame({"mz": [[float(i)] * i for i in range(9)], "id": range(9)})
    frame.write_parquet(path, row_group_size=3)
    ids = np.array([0, 2, 4, 8])
    assert pl.from_arrow(take_rows(path, ["id", "mz"], ids, batch_size=2)).equals(frame[ids].select("id", "mz"))


def test_replacing_the_archived_issue_order_rejects_the_pack_build(tmp_path, monkeypatch):
    path = tmp_path / build.RELEASE
    path.parent.mkdir(parents=True)
    archived = pl.DataFrame({"metric_key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], "old_rank": [1, 2]})
    archived.write_parquet(path)
    digest = receipt.file_digest(path)
    monkeypatch.setattr(bench, "RELEASE_SHA256", digest["sha256"])
    assert build.release_binding(tmp_path) == digest

    archived.with_columns(old_rank=3 - pl.col("old_rank")).write_parquet(path)
    with pytest.raises(ValueError, match="differs from the frozen benchmark reference"):
        build.build(tmp_path, tmp_path / "pack", None, [], 96)

    pack = tmp_path / "pack"
    pack.mkdir()
    receipt.write(pack / "binding.json", {"inputs": {str(build.RELEASE): receipt.file_digest(path)}})
    with pytest.raises(ValueError, match="differs from the frozen benchmark reference"):
        Bench(pack / "dev", tmp_path)


def test_rr_preserves_empty_rosters_and_metric_key_ties():
    rows = {
        "key": np.array(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC",
                         "DDDDDDDDDDDDDD"], dtype="S14"),
        "predicted_formula": np.array([1, 1, 1, 1, 0], dtype=bool),
    }
    bench = SimpleNamespace(
        queries=pl.DataFrame({
            "query_id": ["ties", "empty", "unscored", "other_formula"],
            "panel": ["panel"] * 4, "stratum": ["source"] * 4,
            "truth_key": ["AAAAAAAAAAAAAA", "EEEEEEEEEEEEEE", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
        }),
        query_off=np.array([0, 3, 3, 4, 5]),
        rows=rows,
        row_mask=lambda _: rows["predicted_formula"],
    )
    rr = query_rr(bench, {"scorer": np.array([0., 0., 0., np.nan, 1.])}, "predicted")
    np.testing.assert_allclose(rr["scorer"], [.75, 0, 0, 0])
    assert rr["truth_retrieved"].to_list() == [True, False, True, False]
    assert rr["scorer_truth_scored"].to_list() == [True, False, False, False]


def test_bootstrap_preserves_all_stratum_sizes_and_pairing():
    pairs = paired_intervals(
        np.array([[1, -1], [1, -1], [0, 0], [0, 0]]), np.array(["a", "a", "b", "b"]), 129
    )
    np.testing.assert_array_equal(pairs, [[.5, .5], [-.5, -.5]])


def test_projected_rr_preserves_ties_empty_queries_and_unscored_truth():
    from casmi.bench.__main__ import projected_rr

    rr, scored = projected_rr(
        np.array([0, 1, 1, 2, 3]), np.array([0, 2, 2, 4]),
        np.array([True, False, True, False]), np.array([0., 0., -1., np.nan, 0.]),
    )
    np.testing.assert_allclose(rr, [.75, 0, 0])
    np.testing.assert_array_equal(scored, [True, False, False])


def test_membership_uses_owner_aliases_and_preserves_bench_strata(tmp_path):
    queries = pl.DataFrame({"qid": [2, 0, 1], "mol_id": [4, 3, 5], "truth_key": ["X", "Y", "Z"]})
    owners = tmp_path / "owners.parquet"
    pl.DataFrame({"mol_id": [3, 4, 5], "key": ["Y", "X", "Z"],
                  "train_ik14s": [["A", "B"], ["A"], []]}).write_parquet(owners)
    db = tmp_path / "db.parquet"
    pl.DataFrame({"ik14": ["A", "B", "X"], "in_coconut": [False, False, True],
                  "in_lotus": [False, True, False]}).write_parquet(db)
    members = classify(queries, owners, db)
    assert members["qid"].to_list() == [2, 0, 1]
    assert members["np_member"].to_list() == [False, True, False]
    rows = members.with_columns(panel=pl.lit("historical"), stratum=pl.Series(["pub/C2", "pub/C2", "e180/C2"]),
                                scorer=pl.Series([0., 1., .5]), truth_retrieved=pl.lit(True),
                                scorer_truth_scored=pl.lit(True))
    summary = summarize(rows, ("scorer",), 4)
    assert {(x["stratum"], x["np_member"]): x["rr"] for x in summary} == {
        ("pub/C2", None): .5, ("pub/C2", True): 1., ("pub/C2", False): 0.,
        ("e180/C2", None): .5, ("e180/C2", False): .5,
    }


def test_cleaned_peaks_take_each_querys_richest_spectrum_and_count_no_spectra_as_zero():
    # three scans: query 0 holds scans 0 and 1, query 1 none, query 2 scan 2
    mz = np.array([50.0, 80.0, 120.0, 99.5, 60.0, 60.01, 150.0])
    intensity = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1e-4, 1.0])
    b = SimpleNamespace(
        mz=mz, intensity=intensity, peak_off=np.array([0, 3, 4, 7]),
        scan_meta=pl.DataFrame({"peak_row": [0, 1, 2], "precursor_mz": [200.0, 100.0, 100.0]}),
        scan_off=np.array([0, 2, 2, 3]),
    )
    # scan 1's only peak sits inside the precursor window; scan 2 keeps 60 (the 1e-4 shoulder is noise, 150 > precursor)
    counts = Bench.cleaned_peaks(b)
    np.testing.assert_array_equal(counts, [3, 0, 1])
    np.testing.assert_array_equal(bench.peak_strata(counts), ["multi", "single", "single"])


def test_summary_reports_peak_strata_beside_the_panel_and_its_strata():
    per_query = pl.DataFrame({
        "panel": ["p"] * 4, "stratum": ["a", "a", "b", "b"], "peaks": ["single", "multi", "multi", "multi"],
        "truth_retrieved": [True] * 4, "scorer": [1.0, .5, 0.0, 1.0], "inc": [0.0, .5, 0.0, .5],
        "scorer_truth_scored": [True] * 4, "inc_truth_scored": [True] * 4,
    })
    cells = summarize(per_query, ("scorer", "inc"), 16)
    by = {(c["stratum"], c.get("peaks")): c for c in cells}
    assert set(by) == {(None, None), ("a", None), ("b", None), (None, "single"), (None, "multi")}
    assert by[None, None]["queries"] == 4
    assert by[None, "single"]["queries"] == 1 and by[None, "single"]["comparisons"][0]["delta"] == 1.0
    assert by[None, "multi"]["queries"] == 3 and by[None, "multi"]["rr"] == pytest.approx(.5)
