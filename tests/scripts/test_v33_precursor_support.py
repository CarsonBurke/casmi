from types import SimpleNamespace

import numpy as np
import pytest

from casmi.retrieval.precursor_hypotheses import ISO_2C13_SHIFT, PrecursorHypothesis
from scripts.v33.precursor_support import Pair, Window, count_pair, db_spans, skeleton_candidates, windows


def database(masses, counts, carbons):
    formulas = np.zeros((len(counts), 16), dtype=np.int16)
    formulas[:, 0] = carbons
    return SimpleNamespace(
        group_formula=formulas,
        group_mass=np.array(masses),
        group_off=np.cumsum([0, *counts]),
    )


def test_mass_window_is_closed_and_element_holes_and_banned_rows_survive():
    radius = 500 * 20 * 1e-6
    db = database([500 - radius, 500, 500 + radius, 500.02], [3, 2, 2, 1], [20, 19, 23, 24])
    hyp = PrecursorHypothesis("iso_m2_c13", True, 500, "[M+H]+", 0, "c20", -8.25, 4)
    spans = db_spans(db, np.array([1, 5]), hyp)
    assert spans == ((0, 1), (2, 3), (6, 7))
    assert skeleton_candidates(np.array([7, 7, 8, 7, 7, 7, 7, 7]), spans, 7) == [0, 6]
    with pytest.raises(ValueError, match="unresolved truth"):
        skeleton_candidates(np.array([0]), spans, 0)


def test_negative_ion_hypotheses_recover_nonhalogenated_rows_despite_halo_collision():
    mass = 726.2227277444999
    neutral = mass + ISO_2C13_SHIFT
    pmz = neutral - 1.007276
    scan = SimpleNamespace(adduct="[M-H]-", precursor_mz=pmz, raw_mzs=np.array([100]), raw_ints=np.ones(1))
    bag = SimpleNamespace(
        molecule_id="opaque",
        adduct=scan.adduct,
        neutral_mass=neutral,
        neutral_mass_clusters=(),
        precursor_mz=pmz,
        scans=[scan],
    )
    db = database([mass, neutral], [5, 2], [30, 30])
    lib = SimpleNamespace(
        mk_mol=[0],
        keys_near_mass=lambda *a, **kw: np.array([0]),
        smiles=lambda i: "hidden",
    )
    curated = SimpleNamespace(query_missing_by_mass=lambda m: [])
    pair = windows(bag, db, np.array([1]), curated, lib, {0})
    assert not any(w.refs for w in pair.ion)
    positive = count_pair(pair, {0}, set())
    assert positive["gained"] == positive["ion_iso_m2_c13"] == positive["ion_alt_only"] == 1
    assert positive["unique_added"] == 4
    assert positive["old_slots"] == 2
    assert positive["ion_slots"] == 6
    assert count_pair(pair, {1}, {"hidden"})["ion_eligible"] == 0
    assert count_pair(pair, {5}, set())["gained"] == 0


def test_repeated_visits_do_not_credit_already_eligible_answers():
    d = Window("declared", ((0, 200),), (), ())
    h = Window("iso_m2_hal", ((200, 225),), (), ())
    new = Window("iso_m2_c13", ((215, 230),), (), ())
    pair = Pair("opaque", False, (d, h), (d, h, new))
    row = count_pair(pair, {220}, set())
    assert row["ion_visits"] == 240
    assert row["unique_added"] == 5
    assert row["old_alt_only"] == row["ion_alt_only"] == 1
    assert row["gained"] == row["lost"] == 0
    assert row["ion_alt_slots"] == 12
    assert row["ion_slots"] == 212


def test_cross_source_rescue_and_physical_losses_are_separate():
    declared = Window("declared", (), ("curated",), ("reference",))
    old = Window("iso_m1", ((2, 3),), (), ())
    shifted = Window("iso_m1", ((4, 5),), (), ())
    pair = Pair("opaque", True, (declared, old), (declared, shifted))
    lost = count_pair(pair, {2}, set())
    assert lost["lost"] == lost["unique_added"] == lost["unique_removed"] == 1
    for src, literal in [("refs", "reference"), ("missing", "curated")]:
        supported = count_pair(pair, {2}, {literal})
        assert supported["ion_" + src] == supported["ion_declared"] == 1
        assert supported["lost"] == supported["old_alt_only"] == supported["ion_db"] == 0


def test_residual_checks_the_whole_visible_index_and_counts_wider_cost_on_all_inputs():
    import polars as pl

    from scripts.v33.precursor_support import residual

    # Same skeleton for all three, with one answer masked and two different exact identities.
    identities = np.array([b"A" * 14, b"B" * 14, b"C" * 14], dtype="S14")
    db = SimpleNamespace(
        skel=np.array([1, 1, 1], dtype=np.uint64), metric_keys=lambda rows, **kw: identities[rows]
    )
    panel = pl.DataFrame({"masked_c3": [False, False, False, True], "truth_key": [x * 14 for x in "ABCD"]})
    fields = pl.DataFrame(
        {"old_declared": [0, 0, 1, 0], "old_eligible": [0, 0, 1, 0], "old_db": [0, 0, 1, 0]}
    )
    diag = (((),), (((0, 1),),))
    pairs = [Pair(str(i), False, (), (), diag) for i in range(4)]
    actual = residual(db, pairs, np.array([1]), np.ones(4, dtype=np.uint64), panel, fields)
    assert actual == dict(
        index_hits=1,
        misses_in_index=1,
        misses_not_in_index=1,
        visits_50=0,
        visits_100=4,
        rescues_50=0,
        rescues_100=1,
        per_scan_added=0,
        other_carriers_added=0,
        per_scan_rescues=0,
        other_carriers_rescues=0,
        outside_100=0,
    )
    fields = fields.with_columns(pl.Series("old_db", [1, 0, 1, 0]))
    with pytest.raises(ValueError, match="different exact DB support"):
        residual(db, pairs, np.array([1]), np.ones(4, dtype=np.uint64), panel, fields)


def test_carrier_diagnostic_keeps_polarity_and_merges_scans():
    from casmi.chem import parse_adduct
    from scripts.v33.precursor_support import carrier_windows

    mz = parse_adduct("[M+Na]+").ion_mz(400)
    scan = SimpleNamespace(adduct="[M+H]+", precursor_mz=mz)
    declared_nm = parse_adduct(scan.adduct).neutral_mass(mz)
    negative_only = parse_adduct("[M-H]-").neutral_mass(mz)
    db = database([400, declared_nm, negative_only], [1, 1, 1], [22, 22, 22])
    declared = PrecursorHypothesis("declared", False, declared_nm, scan.adduct, 0, None, 0, 0)
    assert carrier_windows([scan, scan], db, np.array([], dtype=int), declared) == (((1, 2),), ((0, 1),))
