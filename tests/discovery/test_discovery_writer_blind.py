"""The release maps physical acquisitions to only predictions, in native order."""

import numpy as np
import polars as pl
import pytest

from casmi.chem import ELECTRON
from scripts.discovery import prepare_blind as prep
from scripts.discovery import resolve_blind as resolve
from scripts.discovery import writer_offers as archive
from scripts.discovery import writer_order


def test_scan_hash_typed_order_and_no_duplicates():
    assert archive.scan_hash(np.array([4, 1], dtype=">u4")) == archive.scan_hash([4, 1])
    assert archive.scan_hash([4, 1]) != archive.scan_hash([1, 4])
    for values in ([1, 1], [-1], [], [0.5], [np.uint64(2**63)]):
        with pytest.raises(ValueError):
            archive.scan_hash(values)


def test_incomplete_acquisition_is_an_empty_response():
    hashes = [archive.scan_hash(t) for t in ([1], [2, 3])]
    counts = pl.DataFrame({"scan_hash": hashes, "count": [0, 1]}, schema=archive.COUNT_COLUMNS)
    offers = pl.DataFrame([(hashes[1], 1, "A" * 14, "C", "CH4", 16.0)], schema=archive.COLUMNS, orient="row")
    store = archive.WriterOffers(counts, offers)
    assert store.lookup([1]) == ()
    assert store.lookup([2, 3])[0].metric_key == "A" * 14
    with pytest.raises(KeyError):
        store.lookup([3, 2])
    with pytest.raises(ValueError, match="native rank"):
        archive.WriterOffers(counts, offers.with_columns(rank=pl.lit(2, pl.UInt16)))
    with pytest.raises(ValueError, match="unexpected columns"):
        archive.WriterOffers(counts, offers.with_columns(is_true=pl.lit(False)))
    with pytest.raises(ValueError, match="counts"):
        archive.WriterOffers(counts, offers.clear())


def test_signed_exact_mass():
    assert resolve.exact_mass("C2H6O+2") == pytest.approx(archive.exact_mass("C2H6O") - 2 * ELECTRON)
    assert archive.exact_mass("C2H6O-") == pytest.approx(resolve.exact_mass("C2H6O") + ELECTRON)


def test_physical_scan_tape(tmp_path):
    query = pl.DataFrame(
        {
            "molecule_id": ["a", "a", "b"],
            "spectrum_id": ["r0", "r1", "r2"],
            "adduct": ["[M+H]+"] * 3,
            "precursor_mz": [101.1, 102.2, 303.3],
            "ms2_mzs": [[15.0], [17.1, 18.2], [100.0]],
            "ms2_normalized_intensities": [[1.0], [0.25, 0.75], [1.0]],
            "collision_energy_ev": [[20.0], None, [10.0, 30.0]],
            "truth": ["x", "y", "z"],
        }
    )
    dest = tmp_path / "scans"
    roster = prep.physical_queries(query, dest, ["[M+H]+"])
    assert roster.columns == ["molecule_id", "spectra"]
    assert roster["spectra"].to_list() == [[0, 1], [2]]
    assert prep.read(dest, "peak_off").tolist() == [0, 1, 3, 4]
    assert prep.read(dest, "mz").tolist() == [15.0, 17.1, 18.2, 100.0]
    assert prep.read(dest, "intensity").tolist() == [1.0, 0.25, 0.75, 1.0]
    assert np.isnan(prep.read(dest, "ce")[1]).all()
    assert "truth" not in pl.read_parquet_schema(dest / "meta.parquet")
    with pytest.raises(ValueError, match="unseen adduct"):
        prep.physical_queries(query, tmp_path / "bad", ["[M-H]-"])
    with pytest.raises(ValueError, match="contiguous"):
        prep.physical_queries(query[[0, 2, 1]], tmp_path / "shuffled", ["[M+H]+"])


def test_spelling_projection_excludes_ineligible_and_alternates():
    result = prep.project_spelling(
        np.array([False, True, False, True]),
        np.array([0, 1, 3, 4, 5]),
        np.array([0, 1, 4, 6, 7, 8]),
        np.array([99, 1, 2, 3, 88, 88, 99, 4], np.uint8),
    )
    for got, expected in zip(result, [[0, 1, 2, 3, 4], [0, 0, 3, 3, 4], [1, 2, 3, 4]], strict=True):
        np.testing.assert_array_equal(got, expected)


def test_posting_projection_removes_all_alias_peaks(tmp_path):
    dest = tmp_path / "safe"
    dest.mkdir()
    for tag, columns in (("lib", ["mz", "qw", "ent"]), ("cc", ["w", "mz"])):
        np.save(tmp_path / f"{tag}_off.npy", [0, 1, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 5])
        for c in columns:
            np.save(tmp_path / f"{tag}_{c}.npy", [1, 2, 99, 99, 3])
    for tag in ("f", "l"):
        np.save(tmp_path / f"{tag}_off.npy", [0, 3, 3, 5])
        np.save(tmp_path / f"{tag}_norm.npy", np.ones(12))
        np.save(tmp_path / f"{tag}_mol.npy", [0, 1, 2, 1, 0])
        for c in ("mz", "val"):
            np.save(tmp_path / f"{tag}_{c}.npy", [1, 99, 2, 99, 3])
    prep.project_postings(tmp_path, dest, np.array([True, False, True]))
    for tag in ("lib", "cc", "f", "l"):
        assert prep.read(dest, tag + "_mz").tolist() == [1, 2, 3]
    assert prep.read(dest, "f_off").tolist() == [0, 2, 2, 3]
    assert prep.read(dest, "l_mol").tolist() == [0, 2, 0]
    assert prep.read(dest, "cc_off").tolist() == [0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    assert not prep.read(dest, "f_norm")[4:8].any()


def test_prefix_matches_exhaustive_formula_checked_stable_rank():
    rng = np.random.default_rng(10)
    tokens = np.arange(128).reshape(4, 32, 1)
    scores = rng.integers(0, 4, (4, 32)).astype(float)
    done = rng.random((4, 32)) > 0.15
    scores[0, 2] = np.inf
    scores[1, 4] = np.nan
    done[-1] = False
    routes = np.repeat(np.arange(2), 16)
    formulas = [("H2O", "CH4")] * 4

    def lookup(batch):
        return [(str(int(i) % 7), str(i), ("H2O", "CH4", "CH4+", "bad")[i % 4]) for i in batch[:, 0]]

    ranked, info = resolve.rank(tokens, done, scores, routes, formulas, lookup, cap=5)
    for i, actual in enumerate(ranked):
        expected = {}
        for j in sorted(np.flatnonzero(done[i] & np.isfinite(scores[i])), key=lambda j: -scores[i, j]):
            key, spelling, formula = lookup(tokens[i, j : j + 1])[0]
            if formula.rstrip("+") == formulas[i][routes[j]]:
                expected.setdefault(key, (spelling, formula))
        assert list(actual.items()) == list(expected.items())[:5]
    assert info["checked"] <= info["eligible"]


def test_output_schema_and_empty_counts():
    roster = pl.DataFrame({"molecule_id": ["a", "b", "c"], "arm": [0, 1, 1]})
    records = [{"A" * 14: ("C", "CH4")}, {}]
    counts, offers = resolve.publish(roster, np.array([0, 2]), records)
    assert counts.to_dict(as_series=False) == {"molecule_id": ["a", "b", "c"], "count": [1, 0, 0]}
    assert dict(offers.schema) == resolve.COLUMNS
    with pytest.raises(ValueError, match="roster"):
        resolve.publish(roster, np.array([1, 1]), records)


def test_diagnostics_preserve_uncovered_and_unscored():
    rows = pl.DataFrame(
        dict(
            uid=["a", "a", "b", "b", "b"],
            mk=["x", "y", "x", "y", "z"],
            score=[1.0, 2.0, None, 1.0, 2.0],
            writer_rank=[None, None, 1, 2, None],
        )
    )
    panel = pl.DataFrame(dict(uid=["a", "b"], truth_key=["y", "x"]))
    rr = writer_order.rank(writer_order.scores(rows), panel)
    assert rr["score"].tolist() == [1.0, 0.0]
    assert rr["fused"][0] == 1.0 and rr["native"][0] == 0.0
    assert rr["shared"][1] == 0.0 and rr["native"][1] == 1.0


def test_partial_slab_route_order_and_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(resolve, "OUTPUT", tmp_path)
    live = np.r_[np.arange(1, 25), 27]
    files = {"routes.parquet"}
    routes = []
    changed = None
    for route, width in enumerate(resolve.DRAWS):
        routes.extend((i, route, width, f"C{route + 1}") for i in live)
        for slab, qids in enumerate((live[:24], live[24:])):
            name = f"formula-{route + 1}-{slab:03d}_w0p00.npz"
            files.add(name)
            values = np.repeat(qids[:, None], width, axis=1)
            batch = dict(
                qids=qids,
                ids=values[:, :, None].astype(np.uint8),
                done=np.ones_like(values, bool),
                score_cond=np.full_like(values, route, dtype=np.float32),
            )
            np.savez(tmp_path / name, **batch)
            if route == 2 and slab == 1:
                changed = tmp_path / name, batch
    pl.DataFrame(routes, schema=["qid", "route", "planned_draws", "formula"], orient="row").write_parquet(
        tmp_path / "routes.parquet"
    )
    qids, tokens, done, scores, route, formulas = resolve.tape({"files": files})
    np.testing.assert_array_equal(qids, live)
    np.testing.assert_array_equal(tokens[-1, :, 0], np.full(512, 27))
    np.testing.assert_array_equal(scores[3], route)
    assert done.all() and formulas[-1] == ("C1", "C2", "C3")
    name, batch = changed
    np.savez(name, **(batch | {"qids": np.array([28])}))
    with pytest.raises(ValueError, match="query order"):
        resolve.tape({"files": files})


def test_bootstrap_mix_reweights_classes_and_preserves_absent_pairs():
    from scripts.discovery.writer_uniform import bootstrap

    c3 = np.arange(64) < 16
    views = dict(
        v13_C1C2=~c3,
        c3=c3,
        members_clean=~c3,
        masked_clean=c3,
        tiny=np.arange(64) == 0,
        empty=np.zeros(64, bool),
    )
    result = bootstrap(np.arange(64) // 2, views, dict(gain=c3.astype(float)))
    assert result["exact"]["gain"]["delta"] == pytest.approx(0.15)
    assert result["exact"]["gain"]["ci95"] == pytest.approx([0.15, 0.15])
    assert result["tiny"]["gain"]["ci95"] is None
    assert "empty" not in result
