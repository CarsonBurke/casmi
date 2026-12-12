import numpy as np
import polars as pl

from scripts.discovery import prospective_c1_cover as cover


def test_transport_veto_closes_query_independent_families_and_unknowns():
    result = cover.transport_guard(
        np.array([4, 2, 1, 1, 8, -1]), np.array([1, 2]), np.array([9, 9, 0, 9, 1, 1]), np.array([0])
    )
    assert result.tolist() == [False, False, True, True, False, True]


def test_alias_chain_through_metric_correction_and_duplicate_raw_key():
    aliases = cover.aliases(
        pl.DataFrame(
            dict(
                mol_id=[0, 1, 2, 3],
                key=[x * 14 for x in "abcd"],
                train_ik14s=[[], ["x" * 14], ["b" * 14], []],
            )
        ),
        pl.DataFrame(dict(mol_id=[0], metric_key=["x" * 14])),
    )
    assert aliases.tolist() == [0, 0, 0, 3]


def test_both_vetoes_close_transitive_and_distinguish_other_competition():
    from scripts.discovery import prospective_c1_scans as scans

    mz = np.concatenate([np.arange(5) + x for x in [0, 0.0008, 0.0016, 0.0016, 4, 4]])
    rows = np.arange(6)
    labels = np.array([0, 0, 0, 1, 1, 1])
    mode = np.ones(6, np.int8)
    bits = np.array([3, 0, 0, 0, 2, 0], np.uint8)
    scans.components(
        rows, labels, np.full(6, 201.0), mode, np.arange(7) * 5, mz, np.ones(30, np.float32), bits
    )
    assert bits.tolist() == [3, 3, 3, 0, 2, 2]


def test_unstored_acquisition_vetoes_supported_subset_of_larger_donor():
    from scripts.discovery import prospective_c1_scans as scans

    rows = np.arange(3)
    bits = np.zeros(3, np.uint8)
    scans.quarantine_missing(
        np.array([0]),
        np.array([100.0]),
        np.array([1], np.int8),
        np.array([0, 8]),
        np.arange(8.0),
        np.ones(8, np.float32),
        rows,
        np.array([0, 0, 1]),
        np.full(3, 100.0),
        np.array([1, -1, 1], np.int8),
        np.arange(4) * 9,
        np.tile(np.arange(9.0), 3),
        np.ones(27, np.float32),
        bits,
    )
    assert bits.tolist() == [3, 0, 0]


def test_supplemental_guard_ignores_formal_charges_and_preserves_unrelated_formulas():
    from scripts.discovery import prospective_supplemental as supplemental

    flags = supplemental.formula_conflict(
        pl.Series(["H2O+", "C3H8", "H2O-2", "C3H8+", "H2O"]), np.array([0]), 2
    )
    assert flags.tolist() == [True, False, True]


def test_supplemental_contact_reads_noncontiguous_rows(monkeypatch):
    from types import SimpleNamespace

    from scripts.discovery import prospective_supplemental as sup

    source = SimpleNamespace(
        peak_off=np.arange(4) * 8,
        mz=np.concatenate([np.arange(8.0) + v for v in [0, 100, 200]]),
        intensity=np.ones(24, np.float32),
    )
    monkeypatch.setattr(sup.ext.physical, "_arrays", lambda *_: source)
    q = sup.audit.Peaks(
        np.array([9]),
        np.array([100.0]),
        np.array([1], np.int8),
        np.array([0, 8]),
        np.arange(8.0),
        np.ones(8, np.float32),
    )
    flags, _ = sup.contacts(q, np.array([2, 0]), np.array([100.0, 100.0]), np.array([1, 1], np.int8))
    assert list(flags != 0) == [False, True]
