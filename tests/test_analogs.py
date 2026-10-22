import numpy as np
import polars as pl
import pytest

from casmi.analogs import FEATURES, analog_features, build_index, index_ready, search_analogs
from casmi.chem import morgan_fingerprints, tanimoto
from casmi.data.domains import DOMAINS
from casmi.spectra import LIBS, SpectrumStore, build_spectrum_store

# Library structures: 0 and 2 are analogs of the query (phenylpropanoid esters), 1 is unrelated.
SMILES = {0: "COC(=O)/C=C/c1ccc(O)cc1", 1: "CCCCCCCCCCCCCCCC(=O)O", 2: "CCOC(=O)/C=C/c1ccc(O)cc1"}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("analogs")
    frag = [91.054, 119.049, 147.044]
    rows = [  # (mol_id, mode, precursor, mz, intensity)
        (0, "positive", 179.070, frag, [30.0, 60.0, 100.0]),
        (1, "positive", 257.248, [57.07, 71.086, 239.237], [100.0, 80.0, 20.0]),
        (2, "positive", 193.086, frag, [20.0, 70.0, 100.0]),
        (0, "negative", 177.055, [133.066], [100.0]),
        (9, "positive", 207.101, frag, [25.0, 65.0, 100.0]),  # the query: same fragments, another mass
    ]
    pl.DataFrame({
        "spec_id": [f"s{i}" for i in range(len(rows))], "mol_id": [r[0] for r in rows], "lib": LIBS[0],
        "domain": DOMAINS[0], "high_res": True, "adduct": "[M+H]+", "mode": [r[1] for r in rows],
        "precursor_mz": [r[2] for r in rows], "ppm": 5.0, "n_peaks": [len(r[3]) for r in rows],
        "ce": [[20.0]] * len(rows), "mz": [r[3] for r in rows], "intensity": [r[4] for r in rows],
    }).write_parquet(out / "spectra.parquet")
    build_spectrum_store(out / "spectra.parquet", out / "store", vocab=["[M+H]+"])
    s = SpectrumStore(out / "store")
    usable = s.mol_id != 9
    build_index(s, usable, out / "index", workers=2)
    assert index_ready(out / "index", usable) and not index_ready(out / "index", np.ones(len(s), bool))
    return s, out / "index"


def test_tanimoto_matches_definition():
    fp = morgan_fingerprints(list(SMILES.values()) + ["not a smiles"])
    t = tanimoto(fp, fp)
    assert np.allclose(np.diag(t)[:3], 1.0)
    assert t[3, 3] == 0.0  # unparsable: empty fingerprint
    assert t[0, 2] > t[0, 1]
    bits = np.unpackbits(fp.view(np.uint8), axis=1).astype(bool)
    assert np.isclose(t[0, 1], (bits[0] & bits[1]).sum() / (bits[0] | bits[1]).sum())


def test_search_finds_analogs_at_other_masses(store):
    s, index = store
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    analogs = search_analogs(queries, s, index, workers=2)
    assert set(analogs["mol_id"].to_list()[:2]) == {0, 2}  # same fragments, different precursor masses
    sims = dict(zip(analogs["mol_id"].to_list(), analogs["sim"].to_list(), strict=True))
    assert min(sims[0], sims[2]) > 0.8 and 1 not in sims  # no shared ions: similarity 0, not an analog
    assert 9 not in sims  # unusable spectra are not indexed
    loo = search_analogs(queries.with_columns(exclude_mol=pl.lit(0, pl.Int64)), s, index, workers=2)
    assert loo["mol_id"].to_list() == [2]


def test_search_names_each_analogs_best_spectrum(store):
    s, index = store
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    analogs = search_analogs(queries, s, index, workers=2, rows=True)
    assert analogs.columns == ["qid", "mol_id", "sim", "lib_row"]
    assert sorted(analogs["lib_row"].to_list()) == [0, 2]  # the analogs' positive-mode spectra, as rows of the store
    assert s.mol_id[analogs["lib_row"].to_numpy()].tolist() == analogs["mol_id"].to_list()
    assert analogs.drop("lib_row").equals(search_analogs(queries, s, index, workers=2))


def test_features_reward_candidates_like_the_analogs():
    analogs = pl.DataFrame({"qid": [0, 0, 1], "mol_id": [0, 1, 1], "sim": [0.9, 0.2, 0.7]})
    mols = pl.DataFrame({"mol_id": list(SMILES), "smiles": list(SMILES.values())})
    cands = pl.DataFrame({
        "qid": [0, 0, 1, 2], "ik14": ["A", "B", "C", "D"],
        "smiles": [SMILES[2], "CCCCCCCCCCCCCC(=O)O", SMILES[2], SMILES[0]],
    })
    f = analog_features(cands, analogs, mols, workers=2, rows_per_task=2)
    assert f.columns == ["qid", "ik14", *FEATURES]
    a, b = f.row(0, named=True), f.row(1, named=True)
    assert a["ana_max"] > b["ana_max"] and a["ana_t1"] > b["ana_t1"] and a["ana_s1"] == pytest.approx(0.9)
    assert f.filter(pl.col("qid") == 2)["ana_max"].is_null().all()  # no analogs for that query


def test_morgan_fingerprints_are_rdkit_bit_vectors():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    from casmi.chem import MORGAN_BITS, MORGAN_RADIUS

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    smiles = list(SMILES.values())
    ref = np.stack([np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(bool)) for s in smiles])
    assert np.array_equal(morgan_fingerprints(smiles).view(np.uint8), ref)
