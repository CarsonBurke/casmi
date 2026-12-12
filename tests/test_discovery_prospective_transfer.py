import numpy as np
import polars as pl
import pytest

from scripts.discovery import prospective_transfer_guard as guard


def test_empty_scaffolds_are_disjoint_and_none_is_unknown():
    core = pl.Series(["", "", "a", "b", "a"])
    deny = np.array([True, False, True, False, False])
    assert guard.scaffold_contacts(core, deny).tolist() == [False, False, True, False, True]
    with pytest.raises(ValueError, match="unresolved"):
        guard.scaffold_contacts(pl.Series([None, "", "a", "b", "a"]), deny)


def test_chemistry_direct_hit_vetoes_hard_component_and_preserves_others():
    group = np.array([-1, 0, 0, 1, 1, 2, 2], np.int32)
    excluded = guard.close_direct(
        group, np.array([False, False, True, False, False, False, False]), np.array([4])
    )
    assert excluded.tolist() == [True, True, True, True, True, False, False]
    with pytest.raises(ValueError, match="outside"):
        guard.close_direct(group, np.zeros(7, bool), np.array([0]))


def test_omitted_raw_screen_checks_all_scans_and_polarities(monkeypatch):
    from types import SimpleNamespace

    from scripts.discovery import prospective_transfer_contacts as contact

    library = SimpleNamespace(
        peak_off=np.arange(4) * 8,
        mz=np.concatenate([np.arange(8.0) + v for v in [0, 0, 200]]),
        intensity=np.ones(24, np.float32),
    )
    monkeypatch.setattr(contact.EXT.physical, "_arrays", lambda *_: library)
    q = contact.supplement.audit.Peaks(
        np.array([0]),
        np.array([100.0]),
        np.array([1], np.int8),
        np.array([0, 8]),
        np.arange(8.0),
        np.ones(8, np.float32),
    )
    hits, bands = contact.overlap(q, np.array([1, 2, 0]), np.full(3, 100.0), np.array([-1, 1, 1], np.int8))
    assert hits.tolist() == [False, False, True]
    assert sum(v["scans"] for v in bands) == 3
