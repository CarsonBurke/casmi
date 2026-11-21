import dataclasses

import numpy as np
import polars as pl
import pytest

import casmi.e2s.kgroups as kgroups
import casmi.molstore as molstore
from casmi.e2s.kpack import PackedStore
from casmi.one import fdata, fread, fserve
from casmi.one.fread_runtime import SortedRecords
from casmi.spectra import MAX_CE_VALUES, AdductVocab


class Spectra:
    """Four spectra in the `PackedSpectra.build` interface of a `SpectrumStore`, the last of an unknown adduct."""

    adducts = AdductVocab(["[M+H]+", "[M-H]-"])
    adduct_id = np.array([0, 1, 0, -1])
    lib_id = domain_id = np.zeros(4, np.int64)
    precursor_mz = np.array([47.05, 93.03, 47.05, 47.05])
    ce = np.full((4, MAX_CE_VALUES), np.nan, np.float32)
    peak_off = np.array([0, 2, 4, 6, 8])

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


def test_the_pack_holds_each_structure_once_and_f0_sums_its_known_adduct_spectra(tmp_path, cache):
    rows = pl.DataFrame({"qid": [0, 0, 0, 1], "ik14": ["a", "b", "c", "d"], "smiles": ["CCO", "Oc1ccccc1", None, "CCO"]})
    queries = pl.DataFrame({"qid": [1, 0], "spectra": [[2, 3], [0, 1]]})  # F reads no spectrum 3
    d = tmp_path / "pack"
    report = fserve.pack(rows, queries, Spectra(), d, 1)
    assert len(PackedStore(d / "packed").status) == 2 and not (d / "records").exists()  # one copy of each structure
    table = pl.read_parquet(d / "table.parquet")  # omni's layout: its scorer reads the same directory
    assert table["row"].to_list() == [0, 1, None, 0] and table["ok"].to_list() == [True, True, False, True]
    assert pl.read_parquet(d / "queries.parquet")["spectra"].to_list() == [[2, 3], [0, 1]]  # all of them
    assert np.load(d / "raw_peaks.npy").tolist() == [2, 2, 2, 2]
    t = fserve.instances(d)
    assert t["supported"].to_list() == [True, True, False, True] and t["spec_id"].to_list() == [[0, 1], [0, 1], [0, 1], [2]]
    with np.load(d / "instances.npz") as x:
        got = list(zip(x["row"].tolist(), x["spec"].tolist(), strict=True))
        assert got == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]  # sorted by (store row, spectrum)
        f0 = fread.row_scores(t, x["row"], x["spec"], np.array([-1.0, -2.0, -4.0, -8.0, np.nan])).to_list()
    assert f0 == [-3.0, None, None, -4.0]  # phenol's second spectrum unread: its row is unscored, as is c (no SMILES)
    assert report["rows_without_smiles"] == 1 and report["structures"] == 2
    assert report["spectra"] == 3 and report["spectra_unknown_adduct"] == 1  # packed: what any scorer may read


def test_the_read_batches_every_instance_from_the_pack(tmp_path, cache):
    rows = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "d"], "smiles": ["CCO", "Oc1ccccc1", "CCO"]})
    queries = pl.DataFrame({"qid": [1, 0], "spectra": [[2], [0, 1]]})
    d = tmp_path / "pack"
    fserve.pack(rows, queries, Spectra(), d, 1)
    fserve.instances(d)
    with np.load(d / "instances.npz") as x:
        n = len(x["row"])
        jobs = fread.chunks(x["row"], np.asarray(PackedStore(d / "packed").atom_off))
    stream = fread.Stream(d, jobs, wire=False)
    stream.packed = d / "packed"
    slots = np.concatenate([b["inst"][b["inst"] >= 0] for b in stream])
    assert sorted(slots.tolist()) == list(range(n)) == list(range(5))


@pytest.mark.parametrize("frags", [fdata.SHAPES[-1].frags, 8])
def test_a_pack_reads_as_the_molecule_cache_it_copies(tmp_path, cache, frags):
    """Each structure's `fdata.record` from the pack (featurised from its SMILES) equals the shared cache's record
    (featurised from the drawn graph) in stable mass order (`SortedRecords`, the read F0's offline scores came from),
    with and without the fragment cap."""
    smiles = ["OC(=O)c1ccccc1O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    rows = pl.DataFrame({"qid": [0] * 3, "ik14": list("abc"), "smiles": smiles})
    fserve.pack(rows, pl.DataFrame({"qid": [0], "spectra": [[0]]}), Spectra(), tmp_path / "pack", 1)
    packed = PackedStore(tmp_path / "pack/packed")
    row = dict(kgroups.records(pl.Series(smiles), 1, log=lambda *_: None).iter_rows())
    cached = SortedRecords(molstore.MolStore(cache()))  # opened after `records` appended them
    for i, idx in enumerate(row[x] for x in smiles):
        a, b = fdata.record(packed, i, frags), fdata.record(cached, idx, frags)
        assert a is not None and b is not None
        for f in dataclasses.fields(a):
            np.testing.assert_array_equal(getattr(a, f.name), getattr(b, f.name), err_msg=f"{smiles[i]} {f.name}")
