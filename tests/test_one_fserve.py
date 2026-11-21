import numpy as np
import polars as pl

from casmi.one import fread, fserve
from casmi.spectra import AdductVocab


class Spectra:
    """Four spectra in the `PackedSpectra.build` interface of a `SpectrumStore`, the last of an unknown adduct."""

    adducts = AdductVocab(["[M+H]+", "[M-H]-"])
    adduct_id = np.array([0, 1, 0, -1])
    lib_id = domain_id = np.zeros(4, np.int64)
    precursor_mz = np.array([47.05, 93.03, 47.05, 47.05])
    ce = np.full((4, 4), np.nan, np.float32)

    def peaks(self, s):
        return np.array([29.0, 31.0 + s]), np.array([1.0, 0.5], np.float32)


def test_rows_are_read_once_a_structure_and_spectrum_and_summed_over_their_querys_spectra(tmp_path):
    rows = pl.DataFrame({"qid": [0, 0, 0, 1], "ik14": ["a", "b", "c", "d"], "smiles": ["CCO", "Oc1ccccc1", None, "CCO"]})
    queries = pl.DataFrame({"qid": [1, 0], "spectra": [[2, 3], [0, 1]]})  # F reads no spectrum 3
    t, report = fserve.prepare(rows, queries, Spectra(), tmp_path, 1)
    assert any(tmp_path.rglob("graph_drawn_*"))  # the graphs are drawn into the work directory, not the shared store
    assert t["supported"].to_list() == [True, True, False, True] and t["spec_id"].to_list() == [[0, 1], [0, 1], [0, 1], [2]]
    ethanol, phenol = t["graph"][0], t["graph"][1]
    with np.load(tmp_path / "instances.npz") as d:
        got = sorted(zip(d["row"].tolist(), d["spec"].tolist(), strict=True))
        assert got == list(zip(d["row"].tolist(), d["spec"].tolist(), strict=True))  # sorted by (graph, spectrum)
        assert got == sorted([(ethanol, 0), (ethanol, 1), (ethanol, 2), (phenol, 0), (phenol, 1)])
        ll = np.array([-1.0, -2.0, -4.0, -8.0, np.nan]) if ethanol < phenol else np.array([-8.0, np.nan, -1.0, -2.0, -4.0])
        f0 = fread.row_scores(t, d["row"], d["spec"], ll).to_list()
    assert f0 == [-3.0, None, None, -4.0]  # phenol's second spectrum unread: its row is unscored, as is c (no SMILES)
    assert report["instances"] == 5 and report["rows_without_smiles"] == 1 and report["spectra"] == 3
    assert report["spectra_unknown_adduct"] == 1
