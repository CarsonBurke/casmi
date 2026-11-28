import numpy as np
import polars as pl
import pytest

import casmi.e2s.kgroups as kgroups
import casmi.molstore as molstore
from casmi.one import fdata, fread, fserve
from casmi.spectra import MAX_CE_VALUES, AdductVocab


class Spectra:
    """Four spectra in the `PackedSpectra.build` interface of a `SpectrumStore`, the last of an unknown adduct."""

    adducts = AdductVocab(["[M+H]+", "[M-H]-"])
    adduct_id = np.array([0, 1, 0, -1])
    lib_id = domain_id = np.zeros(4, np.int64)
    precursor_mz = np.array([47.05, 93.03, 47.05, 47.05])
    ce = np.full((4, MAX_CE_VALUES), np.nan, np.float32)

    def peaks(self, s):
        return np.array([29.0, 31.0 + s]), np.array([1.0, 0.5], np.float32)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """The shared molecule cache, in a temporary directory."""
    from casmi.structure.graph import graph_cache

    def tmp_cache():
        return molstore.GraphRecordCache(tmp_path / "cache/molstore", graph_cache(tmp_path / "cache"))

    monkeypatch.setattr(molstore, "mol_cache", tmp_cache)
    monkeypatch.setattr(kgroups, "mol_cache", tmp_cache)
    return tmp_cache


def test_rows_are_read_once_a_structure_and_spectrum_and_summed_over_their_querys_spectra(tmp_path, cache):
    rows = pl.DataFrame({"qid": [0, 0, 0, 1, 2], "ik14": ["a", "b", "c", "d", "e"],
                         "smiles": ["CCO", "Oc1ccccc1", None, "CCO", "CCO"]})
    queries = pl.DataFrame({"qid": [1, 0, 2], "spectra": [[2, 3], [0, 1], [3]]})  # F reads no spectrum 3
    t, report = fserve.prepare(rows, queries, Spectra(), tmp_path / "work", 1)
    assert len(cache()) == 2  # each structure featurised once, into the molecule cache omni's serve path reads
    assert t["supported"].to_list() == [True, True, False, True, True]
    assert t["spec_id"].to_list() == [[0, 1], [0, 1], [0, 1], [2], []]  # query 2 has no spectrum F reads
    ethanol, phenol = t["graph"][0], t["graph"][1]
    with np.load(tmp_path / "work/instances.npz") as d:
        got = sorted(zip(d["row"].tolist(), d["spec"].tolist(), strict=True))
        assert got == list(zip(d["row"].tolist(), d["spec"].tolist(), strict=True))  # sorted by (graph, spectrum)
        assert got == sorted([(ethanol, 0), (ethanol, 1), (ethanol, 2), (phenol, 0), (phenol, 1)])
        ll = np.array([-1.0, -2.0, -4.0, -8.0, np.nan]) if ethanol < phenol else np.array([-8.0, np.nan, -1.0, -2.0, -4.0])
        f0 = fread.row_scores(t, d["row"], d["spec"], ll).to_list()
    # phenol's second spectrum unread: its row is unscored, as are c (no SMILES) and e (no spectrum F reads)
    assert f0 == [-3.0, None, None, -4.0, None]
    assert report["instances"] == 5 and report["rows_without_smiles"] == 1 and report["spectra"] == 3
    assert report["spectra_unknown_adduct"] == 2


@pytest.mark.parametrize("wire", [False, True])
def test_the_read_batches_every_instance_from_the_molecule_cache(tmp_path, cache, wire):
    rows = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "d"], "smiles": ["CCO", "Oc1ccccc1", "CCO"]})
    queries = pl.DataFrame({"qid": [1, 0], "spectra": [[2], [0, 1]]})
    fserve.prepare(rows, queries, Spectra(), tmp_path / "work", 1)
    with np.load(tmp_path / "work/instances.npz") as d:
        n = len(d["row"])
        jobs = fread.chunks(d["row"], np.asarray(molstore.MolStore(cache()).atom_off))
    stream = fread.Stream(tmp_path / "work", jobs, wire=wire)
    stream.molstore_rows = True
    slots = []
    for batch in stream:
        if wire:
            shape = fdata.SHAPES[int(batch["bucket"])]
            inst = fdata.wire_of(shape).views(batch["buf"])["slot"]
        else:
            inst = batch["inst"]
        slots.extend(inst[inst >= 0].tolist())
    assert sorted(slots) == list(range(n)) == list(range(5))
