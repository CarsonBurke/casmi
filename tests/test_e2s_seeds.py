"""Analog seeds at serving (`casmi.e2s.seeds`): a query's library analogs as SMILES, from the shipped files alone."""

from __future__ import annotations

import shutil

import polars as pl
import pytest

from casmi.data.domains import DOMAINS
from casmi.e2s import seeds
from casmi.spectra import LIBS, SpectrumStore, build_spectrum_store

# Library structures: 0 and 2 are analogs of the queries (phenylpropanoid esters), 1 is unrelated.
SMILES = {0: "COC(=O)/C=C/c1ccc(O)cc1", 1: "CCCCCCCCCCCCCCCC(=O)O", 2: "CCOC(=O)/C=C/c1ccc(O)cc1"}
FRAGMENTS = [91.054, 119.049, 147.044]


def spectrum_store(path, rows) -> SpectrumStore:
    """A store of (mol_id, precursor, mz, intensity) positive spectra."""
    path.mkdir()
    pl.DataFrame({
        "spec_id": [f"s{i}" for i in range(len(rows))], "mol_id": [r[0] for r in rows], "lib": LIBS[0],
        "domain": DOMAINS[0], "high_res": True, "adduct": "[M+H]+", "mode": "positive",
        "precursor_mz": [r[1] for r in rows], "ppm": 5.0, "n_peaks": [len(r[2]) for r in rows],
        "ce": [[20.0]] * len(rows), "mz": [r[2] for r in rows], "intensity": [r[3] for r in rows],
    }).write_parquet(path / "spectra.parquet")
    build_spectrum_store(path / "spectra.parquet", path / "store", vocab=["[M+H]+"])
    return SpectrumStore(path / "store")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("seeds")
    library = spectrum_store(root / "library", [
        (0, 179.070, FRAGMENTS, [30.0, 60.0, 100.0]),
        (1, 257.248, [57.07, 71.086, 239.237], [100.0, 80.0, 20.0]),
        (2, 193.086, FRAGMENTS, [20.0, 70.0, 100.0])])
    structures = pl.DataFrame({"mol_id": list(SMILES), "smiles": list(SMILES.values())})
    seeds.build(library, structures, root / "index", workers=2)
    test = spectrum_store(root / "test", [
        (-1, 207.101, FRAGMENTS, [20.0, 70.0, 100.0]),  # the second library spectrum's intensities: structure 2 first
        (-1, 301.200, [57.07, 71.086, 239.237], [100.0, 80.0, 20.0]),
        (-1, 150.000, [40.0, 41.5], [100.0, 50.0])])  # no ion of the library's: no analog
    return root, test


def test_a_querys_analogs_are_its_seeds_best_first(built):
    root, test = built
    queries = pl.DataFrame({"qid": [7, 8, 9], "spectra": [[0], [1], [2]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    found = seeds.analog_seeds(root / "index", queries, test, workers=2)
    assert found.columns == ["qid", "smiles", "sim"]
    by_qid = dict(found.group_by("qid", maintain_order=True).agg("smiles").iter_rows())
    assert by_qid == {7: [SMILES[2], SMILES[0]], 8: [SMILES[1]]}
    assert found.filter(pl.col("qid") == 7)["sim"].is_sorted(descending=True)


def test_the_shipped_files_alone_are_searched(built, tmp_path):
    root, test = built
    for file in seeds.files(root / "index"):
        target = tmp_path / file.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, target)
    queries = pl.DataFrame({"qid": [7], "spectra": [[0]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    assert seeds.analog_seeds(tmp_path / "index", queries, test, workers=1).equals(
        seeds.analog_seeds(root / "index", queries, test, workers=1))
