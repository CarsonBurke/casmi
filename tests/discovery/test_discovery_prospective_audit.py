import numpy as np
import pytest

from scripts.discovery import prospective_audit as audit


def peaks(ids, pmz, peaks, mode=None):
    return audit.Peaks(
        group=np.array(ids, np.int64),
        pmz=np.array(pmz, np.float64),
        mode=np.ones(len(ids), np.int8) if mode is None else np.array(mode, np.int8),
        off=np.r_[0, np.cumsum(list(map(len, peaks)), dtype=np.int64)],
        mz=np.array(np.concatenate(peaks), np.float64),
        intensity=np.ones(sum(map(len, peaks)), np.float32),
    )


@pytest.mark.parametrize(
    ("delta", "mode", "source", "want"),
    [
        (1.45, 1, np.arange(8), [True, False, False]),
        (1.51, 1, np.arange(8), [False, False, False]),
        (0.02, -1, np.arange(8), [False, False, False]),
        (0.01, 1, np.arange(8), [True, True, False]),
        (0.01, 1, np.arange(9), [False, True, False]),
        (0.01, 1, np.arange(4, 11), [False, False, False]),
        (0.11, 1, np.arange(9), [False, False, False]),
    ],
)
def test_physical_contact_profiles(delta, mode, source, want):
    query = peaks([2], [200], [np.arange(8)])
    reference = peaks([-1, -1], [200 + delta, 200 + delta], [source, source], [mode, mode])
    flags = np.zeros((3, 1, 3), bool)
    audit.contacts(query, reference, np.array([0, 1], np.int8), flags, np.array([0]))
    assert flags[:, 0].tolist() == [want, want, [False] * 3]


def test_short_contacts_do_not_imply_registered_copies():
    query = peaks([2, 2, 3, 4], [200, 200, 210, 210], [[1, 2, 3]] * 4)
    flags = np.zeros((3, 4, 3), bool)
    audit.contacts(query, query, np.full(4, 2, np.int8), flags, np.arange(4))
    assert np.count_nonzero(flags) == 2
    assert flags[2, :, 2].tolist() == [False, False, True, True]


def test_ragged_gather_preserves_order_and_empty_spectra():
    assert audit._indices(np.array([19, 10, 31]), np.array([2, 0, 3])).tolist() == [19, 20, 31, 32, 33]


def test_known_mass_selector_does_not_count_lower_resolution():
    import polars as pl

    from scripts.discovery import prospective_counts as support

    meta = pl.DataFrame(
        {
            "group": [0, 0, 1, 2],
            "scan": [25, 4, 3, None],
            "ppm": [-20.0, 0.0, 20.01, None],
            "n_peaks": [3, 20, 4, None],
            "high_res": [True, False, True, None],
            "adduct_id": [0, 0, 1, None],
        }
    )
    raw = pl.DataFrame({"adduct": ["[M+H]+"] * 3 + ["[2M+Na]+"]})
    owners = pl.DataFrame({"molecule_id": ["x", "y", "z"]})
    result = support.counts(raw, meta, owners, {"owners": ["x", "y", "z"], "contacts": []})
    assert result["n_in_corpus_20"].to_list() == [2, 0, 0]
    assert result["n_high_min3"].to_list() == [1, 1, 0]
    assert result["n_old_usable"].to_list() == [1, 0, 0]
    assert result["failed_only_ppm"].to_list() == [False, True, False]
    assert result["failed_before_ppm"].to_list() == [False, False, True]
