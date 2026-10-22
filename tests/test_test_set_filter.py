"""`casmi.data.test_set`: a test molecule's query holds just its readable spectra (an adduct of the corpus
vocabulary and at least one peak after cleaning); a molecule with none is no query."""

import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.data import test_set
from casmi.spectra import SpectrumStore

VOCAB = ["[M+H]+", "[M-H]-", "[M+NH4]+"]

# (molecule, adduct, precursor m/z, peaks as (m/z, intensity)); readable or not, and why.
SPECTRA = [
    ("m_b", "[M+H]+", 300.0, [(100.0, 0.5), (150.0, 1.0)], True),
    ("m_b", "[M+Na]+", 322.0, [(100.0, 1.0)], False),                 # adduct outside the vocabulary
    ("m_a", "[M-H]-", 250.0, [(80.0, 1.0)], True),
    ("m_b", "[M+H]+", 300.0, [(400.0, 1.0), (302.5, 0.3)], False),    # every peak above precursor + 2
    ("m_c", "[M+H]+", 200.0, [(50.0, 0.0), (60.0, 0.0)], False),      # zero intensities only
    ("m_c", "[M+K]+", 238.0, [(50.0, 1.0)], False),                   # unknown adduct
    ("m_a", "[M+NH4]+", 267.0, [], False),                            # no peaks at all
    ("m_d", "[M-H]-", 180.0, [(90.0, 1.0), (float("nan"), 1.0)], True),  # one finite peak survives
    ("m_b", "[M+H]+", 300.0, [(301.5, 1.0)], True),                   # within precursor + 2
    ("m_a", "[M-H]-", 250.0, [(70.0, 0.2)], True),
]


def _src(path) -> None:
    n = len(SPECTRA)
    pq.write_table(pa.table({
        "molecule_id": pa.array([s[0] for s in SPECTRA], pa.large_string()),
        "spectrum_id": pa.array([f"s_{i}" for i in range(n)], pa.large_string()),
        "ms2_mzs": pa.array([[p[0] for p in s[3]] for s in SPECTRA], pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array([[p[1] for p in s[3]] for s in SPECTRA], pa.list_(pa.float64())),
        "base_peak_intensity": pa.array(np.full(n, 1e6)),
        "adduct": pa.array([s[1] for s in SPECTRA], pa.large_string()),
        "ionization_mode": pa.array(["positive" if s[1].endswith("+") else "negative" for s in SPECTRA], pa.large_string()),
        "instrument_type": pa.array(["timsTOF"] * n, pa.large_string()),
        "precursor_mz": pa.array([s[2] for s in SPECTRA]),
        "collision_energy_orig": pa.array(["20,40"] * n, pa.large_string()),
        "collision_energy_ev": pa.array([[20.0, 40.0]] * n, pa.list_(pa.float64())),
        "collision_energy_orig_units": pa.array(["eV"] * n, pa.large_string()),
    }), path)


def test_queries_hold_just_the_readable_spectra(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus"
    (corpus / "spectra_store").mkdir(parents=True)
    (corpus / "spectra_store/adducts.txt").write_text("\n".join(VOCAB))
    monkeypatch.setattr(test_set, "CORPUS", corpus)
    _src(tmp_path / "test.parquet")
    out = tmp_path / "test"
    monkeypatch.setattr(sys, "argv", ["test_set", "--src", str(tmp_path / "test.parquet"), "--out", str(out)])
    test_set.main()

    readable = {}
    for i, (mol, *_, ok) in enumerate(SPECTRA):
        if ok:
            readable.setdefault(mol, []).append(i)
    queries = pl.read_parquet(out / "queries.parquet")
    molecules = sorted({s[0] for s in SPECTRA})
    # m_c has no readable spectrum: no query. The rest keep their readable spectra in store order.
    assert queries["molecule_id"].to_list() == ["m_a", "m_b", "m_d"]
    assert queries["mol_id"].to_list() == [molecules.index(m) for m in ("m_a", "m_b", "m_d")]
    assert {m: sorted(s) for m, s in zip(queries["molecule_id"], queries["spectra"].to_list(), strict=True)} == readable

    # Every spectrum stays in the store (unreadable ones too), labelled with the proxy library.
    store = SpectrumStore(out / "spectra_store")
    assert store.meta.height == len(SPECTRA)
    assert store.adducts.names == VOCAB  # the corpus vocabulary, not one derived from the test spectra
    assert (store.meta["lib"] == test_set.PROXY_LIB).all()
    ids = np.concatenate(queries["spectra"].to_list())
    assert (store.meta["adduct_id"].to_numpy()[ids] >= 0).all() and (store.meta["n_peaks"].to_numpy()[ids] > 0).all()
    spectra = pl.read_parquet(out / "spectra.parquet")
    assert spectra["n_peaks"].to_list() == [2, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    assert spectra["spectrum_id"].to_list() == [f"s_{i}" for i in range(len(SPECTRA))]

    printed = capsys.readouterr().out
    assert "test: 4 molecules, 10 spectra, unknown adducts 2, empty spectra 3; 3 queries of the 5 readable spectra" in printed
