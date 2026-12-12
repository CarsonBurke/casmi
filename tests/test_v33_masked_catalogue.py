"""A masked catalogue must behave like an independent compact physical rebuild."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.retrieval.precursor_hypotheses import ELECTRON_MASS, ISO_C13_SHIFT
from casmi.v32 import retrieval
from casmi.v32.input import CleanQueryBag, CleanScan
from casmi.v32.retrieval import CuratedCatalogue, WholeDBRetriever

PMZ = 301.007276
MASSES = np.array([250.0, 300.0 - ISO_C13_SHIFT, 299.999, 300.0, 300.0, PMZ + ELECTRON_MASS, 360.0])
SIZES = np.array([1, 3, 1, 4, 1, 2, 2])
N = int(SIZES.sum())
REMOVED = [0, 2, 4, 6, 7, 9, 10, 13]
BAG = CleanQueryBag("q", (), PMZ, 300.0, "[M+H]+", "timstof")


def _catalogue(drop=()):
    """Make all test identities, fingerprints and priors without touching a store."""
    keep = ~np.isin(np.arange(N), drop)
    rows = np.flatnonzero(keep)
    groups = np.repeat(np.arange(len(SIZES)), SIZES)[rows]
    sizes = np.bincount(groups, minlength=len(SIZES))
    f = np.zeros((len(SIZES), 16), dtype=np.int16)
    f[:, 0] = np.arange(10, 10 + len(SIZES))
    smi = [f"s{r}".encode() for r in rows]
    fp = np.zeros((N, 32), dtype=np.uint64)
    fp[:, 0] = 1
    fp[:, 1] = np.arange(1, N + 1)
    fp[REMOVED, 0] = 255
    priors = np.zeros((N, 7), dtype=np.uint8)
    priors[REMOVED, :] = 255
    hints = np.flatnonzero(np.isin(rows, [0, 2, 3, 5, 6, 7, 11, 12, 13]))
    return WholeDBRetriever(
        group_mass=MASSES[sizes > 0],
        group_off=np.r_[0, np.cumsum(sizes[sizes > 0])].astype(np.uint32),
        group_formula=f[sizes > 0],
        smiles_heap=np.frombuffer(b"".join(smi), dtype=np.uint8),
        smiles_off=np.r_[0, np.cumsum([len(s) for s in smi])].astype(np.int64),
        ik14=np.array([f"raw{r}" for r in rows], dtype="S14"),
        flags=np.where(np.isin(rows, REMOVED), 6, 0).astype(np.uint8),
        fp_u64=fp[rows],
        a1_u8=priors[rows],
        key_rows=hints.astype(np.uint32),
        key_vals=np.array([f"hint{r}" for r in rows[hints]], dtype="S14"),
    )


@pytest.mark.parametrize("drop", [[], REMOVED[::-1], [1, 4, 5], [0, 4, 5, 6, 7, 8, 9], list(range(N))])
def test_projection_matches_physical_rebuild_and_preserves_source(drop):
    source = _catalogue()
    db = source.without_rows(drop)
    rebuilt = _catalogue(drop)
    assert len(source.ik14) == N
    assert source._read_smiles(2) == "s2"
    if not drop:
        assert db is source
    for name in (
        "group_off",
        "group_mass",
        "group_formula",
        "ik14",
        "flags",
        "a1_u8",
        "fp_u64",
        "key_rows",
        "key_vals",
    ):
        column = getattr(db, name)
        expected = getattr(rebuilt, name)
        assert column.shape == expected.shape
        np.testing.assert_array_equal(column[:], expected)
        np.testing.assert_array_equal(column[1:-1:2], expected[1:-1:2])
        np.testing.assert_array_equal(column[::-1], expected[::-1])
        if expected.size:
            np.testing.assert_array_equal(column[-1], expected[-1])

    for name, values in [("group_mass", MASSES), ("key_rows", np.arange(N))]:
        for side in ("left", "right"):
            a, b = (np.searchsorted(getattr(t, name), values, side=side) for t in (db, rebuilt))
            np.testing.assert_array_equal(a, b)

    for i, row in enumerate(r for r in range(N) if r not in drop):
        assert db.physical_row(i) == row
        assert db._read_smiles(i) == source._read_smiles(row)
    assert db.group_off[-1] == N - len(drop)


class _FingerprintSpy:
    def __init__(self):
        self.rows = []

    def score_fp_u64(self, enc, fp):
        self.rows.append(fp[:, 1].tolist())
        return fp[:, 0].astype(float)


def _retrieve(db):
    spy = _FingerprintSpy()
    formulas = []
    rows = db.retrieve(
        BAG,
        curated=CuratedCatalogue.load(None),
        max_db_candidates=1,
        dynamic_k=False,
        top_formulas_out=formulas,
        spec2fp_scorer=spy,
        spec2fp_enc=object(),
    )
    return rows, formulas, spy.rows


def test_remove_before_formula_candidate_ranking_and_both_alternative_precursor_paths():
    source = _catalogue()
    db = source.without_rows(REMOVED)
    result = _retrieve(db)
    assert result == _retrieve(_catalogue(REMOVED))
    rows, formulas, calls = result
    assert formulas == ["C13"]
    assert {r["precursor_hyp_type"] for r in rows} == {"declared", "iso_m1", "radical_M"}
    assert all(db.physical_row(r["_isomer_row"]) not in REMOVED for r in rows)
    assert [r["metric_key"] for r in rows] == ["hint5", "hint11", "raw1", "hint3"]
    assert calls == [[6, 9], [12], [2, 4]]
    assert _retrieve(source)[0][0]["s_ret"] == 255.0
    assert _retrieve(source.without_rows(range(N))) == ([], [], [])


def test_sirius_only_sees_remaining_formulas_with_recomputed_counts(monkeypatch):
    calls = []

    def trace(mzs, ints, pmz, formulas, *, n_iso, **kw):
        calls.append((formulas, n_iso.tolist()))
        post = np.full(len(formulas), 1 / len(formulas))
        return SimpleNamespace(allocation=SimpleNamespace(all_posteriors=post))

    monkeypatch.setattr(retrieval, "score_candidate_formulas", trace)
    x = np.array([23.0])
    scan = CleanScan(x, x, x, x, None, BAG.adduct, (), BAG.instrument)
    bag = replace(BAG, scans=(scan,))
    # Remove one whole formula group and half of another.
    db = _catalogue().without_rows([4, 6, 7])
    rows = db.retrieve(bag, curated=CuratedCatalogue.load(None))
    assert rows == _catalogue([4, 6, 7]).retrieve(bag, curated=CuratedCatalogue.load(None))
    assert calls == [(["C13", "C14"], [2, 1])] * 2


def test_adm_and_guided_seeds_filtered_before_top_k_and_similarity(monkeypatch):
    base = _catalogue()
    db = base.without_rows(REMOVED)
    rebuilt = _catalogue(REMOVED)

    def adm(store):
        spy = _FingerprintSpy()
        seeds = store.query_spec2fp_op_mass_seeds(300.0, spy, object(), op_deltas=[0.0], max_rows_per_delta=2)
        return seeds, spy.rows

    assert adm(db) == adm(rebuilt)
    assert adm(db)[1] == [[6, 9]]
    assert adm(db) != adm(base)
    calls = []

    def trace(fp, refs, pop):
        calls.append(fp[:, 1].tolist())
        return fp[:, 0].astype(float)

    monkeypatch.setattr(retrieval, "max_tanimoto_u64", trace)

    def guided(store):
        return store.query_tanimoto_guided_op_mass_seeds(
            [],
            300.0,
            [0.0],
            top_k_per_delta=1,
            ref_fp_u64=np.ones((1, 32), dtype=np.uint64),
            ref_fp_pop=np.array([32]),
        )

    assert guided(db) == guided(rebuilt) == {0.0: [("s5", "hint5", 1.0)]}
    assert calls == [[6, 9], [6, 9]]
    assert guided(base)[0.0][0][-1] == 255.0


def test_compaction_uses_mmap_views_for_unaffected_slices_and_rejects_full_materialization():
    db = _catalogue()
    compact = db.without_rows([5])
    assert np.shares_memory(compact.fp_u64[:5], db.fp_u64)
    assert np.shares_memory(compact.fp_u64[5:], db.fp_u64)
    np.testing.assert_array_equal(compact.fp_u64[[6, 4, 5, 4]], db.fp_u64[[7, 4, 6, 4]])
    with pytest.raises(TypeError, match="Slice"):
        np.asarray(compact.fp_u64)
    with pytest.raises(ValueError, match="original"):
        compact.without_rows([2])


@pytest.mark.parametrize(
    "rows", [[-1], [N], [0, 0], [[2]], [1.0], [True, 4], [2**64], np.array([True]), None]
)
def test_reject_ambiguous_or_out_of_range_masks(rows):
    with pytest.raises(ValueError):
        _catalogue().without_rows(rows)


def test_curated_removal_precedes_prior_aggregation_mass_sort_and_charge_index(tmp_path):
    prior, missing = tmp_path / "prior.parquet", tmp_path / "missing.parquet"
    hidden = "Z" * 14
    visible = "V" * 14
    pl.DataFrame(
        dict(
            metric_key=[hidden, visible, visible],
            ik14=["A" * 14, "B" * 14, "C" * 14],
            in_coconut=[True, True, False],
            in_lotus=[False] * 3,
            n_curated_dbs=[9, 10, 1],
        )
    ).write_parquet(prior)
    pl.DataFrame(
        dict(
            metric_key=[hidden, visible],
            smiles=["s0", "s1"],
            charge=[1, -1],
            exact_mass=[301.0, 199.0],
            charge_adj_mass=[300.0, 200.0],
        )
    ).write_parquet(missing)
    db = CuratedCatalogue.load(prior, missing, exclude_prior_rows=[0, 1], exclude_missing_rows=[0])
    assert db.prior_by_mk == {visible: (False, 1.0)}
    assert db.ik14_to_mk == {"C" * 14: visible}
    assert db.prior_by_ik14_bytes == {b"C" * 14: (False, 1.0)}
    assert not db.query_missing_by_mass(300.0) and not db.query_missing_by_mass(301.0)
    assert db.query_missing_by_mass(200.0)[0]["metric_key"] == visible
    assert db.query_missing_by_mass(199.0)[0]["metric_key"] == visible
    assert CuratedCatalogue.load(prior, missing).lookup_prior(visible, "") == (True, 10.0)
    with pytest.raises(ValueError, match="both curated"):
        CuratedCatalogue.load(prior, missing, exclude_prior_rows=[1])
    with pytest.raises(ValueError, match="explicit"):
        CuratedCatalogue.load(prior, None, exclude_prior_rows=[], exclude_missing_rows=[])
    with pytest.raises(ValueError, match="bounds"):
        CuratedCatalogue.load(prior, missing, exclude_prior_rows=[], exclude_missing_rows=[2])
