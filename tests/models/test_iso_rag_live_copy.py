from pathlib import Path

import numpy as np
import pytest

from casmi.isoformer.library_copy import quarantine_donors


class Spectra:
    def __init__(self, path, rows):
        self.path = Path(path)
        self.peak_off = np.r_[0, np.cumsum([len(mz) for mz, _ in rows])].astype(np.int64)
        self.mz = np.concatenate([np.asarray(mz, dtype=np.float64) for mz, _ in rows])
        self.intensity = np.concatenate([np.asarray(w, dtype=np.float32) for _, w in rows])

    def __len__(self):
        return len(self.peak_off) - 1


def test_copy_closure_includes_other_hidden_scans_and_indirect_donors():
    base = np.arange(40, 48, dtype=np.float64)
    short = np.array([82.0, 108.0, 139.0])
    omitted_hidden = np.arange(60, 68, dtype=np.float64)
    q = Spectra("hidden", [(base, [1] * 8), (omitted_hidden, [1] * 8), (short, [1, 2, 3])])
    r = Spectra("library", [
        (base + 5.0, [1] * 8),
        (np.r_[base + .0007, 175.0], [0] * 8 + [1]),
        (np.r_[base + .0014, 175.0007], [1] * 9),
        (short + .0004, [3, 6, 9]),
        (short + .0004, [9, 1, 1]),
        (omitted_hidden, [1] * 8),
        (np.r_[short, 140], [1] * 4),
    ])
    np.testing.assert_array_equal(quarantine_donors(q, r, [2, 0], range(len(r))), [1, 2, 3])
    np.testing.assert_array_equal(quarantine_donors(q, r, [0, 2], [0, 2, 3, 4]), [3])


def test_equal_length_processed_copy_can_match_only_in_other_direction():
    q = Spectra("hidden", [(np.arange(40, 48), [1] * 8)])
    r = Spectra("library", [(np.r_[np.arange(40, 47), 46.0005], [1] * 8)])
    np.testing.assert_array_equal(quarantine_donors(q, r, [0], [0]), [0])


def test_same_physical_row_and_boundaries_are_explicit():
    q = Spectra("hidden", [([], []), ([80.0], [1]), ([100.0], [1])])
    np.testing.assert_array_equal(quarantine_donors(q, q, [0, 2], [0, 1, 2]), [0, 2])
    np.testing.assert_array_equal(quarantine_donors(q, q, [], [0]), np.array([], np.int64))
    with pytest.raises(ValueError, match="physical rows"):
        quarantine_donors(q, q, [3], [0])
    with pytest.raises(ValueError, match="physical rows"):
        quarantine_donors(q, q, [0], [-1])


def test_malformed_peaks_fail_closed():
    q = Spectra("hidden", [([70, 60], [1, 1])])
    r = Spectra("library", [([60, 70], [1, 1])])
    with pytest.raises(ValueError, match="sorted finite masses"):
        quarantine_donors(q, r, [0], [0])


class SpectraWithMeta(Spectra):
    def __init__(self, path, rows, precursors, modes):
        super().__init__(path, rows)
        import polars as pl

        self.precursor_mz = np.asarray(precursors, dtype=np.float64)
        self.meta = pl.DataFrame({"mode": list(modes)})


def test_subset_copy_gates_precursor_and_polarity_and_blocks_rr_snowball():
    base = np.arange(40, 48, dtype=np.float64)
    # Hidden scan at prec=200.0 positive
    q = SpectraWithMeta("hidden", [(base, [1] * 8)], [200.0], ["positive"])
    # Ref 0: genuine subset copy (same prec 200.01, positive) -> MUST veto
    # Ref 1: unrelated precursor (prec=432.0, positive) containing base peaks -> MUST NOT veto
    # Ref 2: opposite polarity (prec=200.0, negative) containing base peaks -> MUST NOT veto
    # Ref 3: larger ref spectrum at prec=200.02 containing ref 0 + extra peaks -> MUST NOT snowball via asymmetric R-R!
    # Ref 4: exact equal-length shifted copy of ref 0 (same prec 200.01, positive) -> closes copy group!
    r = SpectraWithMeta(
        "library",
        [
            (np.r_[base + 0.0005, 175.0], [1] * 9),
            (np.r_[base, 120.0, 250.0], [1] * 10),
            (np.r_[base, 120.0], [1] * 9),
            (np.r_[base + 0.0005, 175.0, 190.0, 195.0], [1] * 11),
            (np.r_[base + 0.0012, 175.0005], [1] * 9),
        ],
        [200.01, 432.0, 200.0, 200.02, 200.01],
        ["positive", "positive", "negative", "positive", "positive"],
    )
    # Ref 0 is direct subset copy of q[0]; ref 3 is ALSO direct subset copy of q[0] (8 peaks <= 11 peaks at dprec=0.02),
    # whereas ref 1 (dprec=232) and ref 2 (negative) are NOT vetoed, and ref 4 closes equal-length copy with ref 0.
    vetoed = quarantine_donors(q, r, [0], range(len(r)))
    assert 0 in vetoed
    assert 4 in vetoed
    assert 1 not in vetoed
    assert 2 not in vetoed

    # Now test pure asymmetric R-R snowball prevention: r[0] matches q[0] at prec=200,
    # r[1] does NOT match q[0] directly (base shifted 0.0014 > TOL) AND has more peaks than r[0] (11 > 9).
    r_snow = SpectraWithMeta(
        "library_snow",
        [
            (np.r_[base + 0.0007, 175.0], [1] * 9),
            (np.r_[base + 0.0014, 175.0005, 190.0, 195.0], [1] * 11),
        ],
        [200.0, 200.0],
        ["positive", "positive"],
    )
    np.testing.assert_array_equal(quarantine_donors(q, r_snow, [0], [0, 1]), [0])


def test_live_donors_quarantine_false_skips_veto(tmp_path):
    import polars as pl
    from test_iso_rag_pack import _persist_spectrum_store, _Spectra
    from casmi.isoformer.library_live import live_donors
    from casmi.spectra import SpectrumStore

    q, ref = tmp_path / "q", tmp_path / "ref"
    _persist_spectrum_store(_Spectra([([50, 63, 90, 199], 200), ([80, 120], 200)], [8, 9]), q)
    _persist_spectrum_store(_Spectra([([80, 120], 300), ([50, 90], 200)], [3, 5]), ref)
    for store, collection in ((q, "enveda-np-examples"), (ref, "massbank")):
        meta_path = store / "meta.parquet"
        pl.read_parquet(meta_path).with_columns(lib=pl.lit(collection)).write_parquet(meta_path)
    qstore, library = SpectrumStore(q), SpectrumStore(ref)
    active = pl.DataFrame({"qid": [15], "spectra": [[0]]})
    searched = pl.DataFrame({"qid": [15, 16], "spectra": [[0], [1]]})
    hits = pl.DataFrame({"qid": [15, 15], "mol_id": [3, 5], "lib_row": [0, 1], "sim": [0.95, 0.8]})
    owners = pl.DataFrame({"mol_id": [3, 5], "formula": ["CH4"] * 2, "metric_key": ["A" * 14, "B" * 14]})

    d_on, rep_on = live_donors(active, searched, hits, qstore, library, owners, quarantine=True)
    d_off, rep_off = live_donors(active, searched, hits, qstore, library, owners, quarantine=False)
    assert rep_on["vetoed_rows"] == 1
    assert rep_off["vetoed_rows"] == 0
    assert d_on["lib_row"].to_list() == [1]
    assert d_off["lib_row"].to_list() == [0, 1]
