import numpy as np
import pytest

from casmi.studies import observe as ob

pytest.importorskip("rdkit")


def _store(spectra):
    mz = np.concatenate([np.asarray(s[0], float) for s in spectra])
    it = np.concatenate([np.asarray(s[1], np.float32) for s in spectra])
    off = np.concatenate([[0], np.cumsum([len(s[0]) for s in spectra])]).astype(np.int64)
    prec = np.array([s[2] for s in spectra], float)
    return mz, it, off, prec


def test_pair_features_identical_and_disjoint():
    a = ([50.0, 80.0, 100.0, 150.0], [0.05, 0.2, 1.0, 0.5], 200.0)
    b = ([60.0, 90.0], [1.0, 0.4], 200.0)
    mz, it, off, prec = _store([a, a, b])
    f = ob.pair_features(np.array([0, 0]), np.array([1, 2]), mz, it, off, prec)
    cos, ent = ob.FEATURES.index("cosine"), ob.FEATURES.index("entropy")
    assert f[0, cos] == pytest.approx(1.0, abs=1e-6) and f[0, ent] == pytest.approx(1.0, abs=1e-5)
    assert f[1, cos] == 0.0
    # identical spectra: every peak on the diagonal of the class histogram, none unmatched
    diag = [i for i, (t, q) in enumerate(ob.CELLS) if t == q]
    assert f[0, diag].sum() == 4 and f[0, :len(ob.CELLS)].sum() == 4
    # disjoint: 4 query-only and 2 template-only peaks
    qonly = [i for i, (t, q) in enumerate(ob.CELLS) if t == 0]
    tonly = [i for i, (t, q) in enumerate(ob.CELLS) if q == 0]
    assert f[1, qonly].sum() == 4 and f[1, tonly].sum() == 2


def test_pair_features_drops_peaks_above_precursor_and_below_floor():
    a = ([50.0, 100.0, 300.0], [0.001, 1.0, 1.0], 200.0)  # 50 below the floor, 300 above the precursor
    mz, it, off, prec = _store([a, a])
    f = ob.pair_features(np.array([0]), np.array([1]), mz, it, off, prec)
    assert f[0, :len(ob.CELLS)].sum() == 1


@pytest.mark.parametrize("a,b,rel", [
    ("OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O",
     "OCC1OC(Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)c(O)c4)oc3c2)C(O)C(O)C1O", "glycoside position"),
    ("COc1cccc(-c2cc(=O)c3ccccc3o2)c1", "COc1ccc(-c2cc(=O)c3ccccc3o2)cc1", "substituent position"),
    ("CCCc1ccccc1", "CC(C)c1ccccc1", "side-chain isomer"),
    ("COc1ccc(-c2cc(=O)c3ccccc3o2)cc1", "Cc1ccc2oc(-c3ccc(O)cc3)cc(=O)c2c1", "substituent exchange"),
    ("CCCC(=O)O", "CC(C)C(=O)O", "chain isomer"),
    ("c1ccc2ncccc2c1", "c1ccc2cnccc2c1", "ring heteroatom/unsaturation"),
    ("CCc1ccccc1", "C1CCC=CC=C1", "skeletal"),
])
def test_relation(a, b, rel):
    keys = list(ob.ANNOTATION_SCHEMA)
    ra, rb = (dict(zip(keys, ob.annotate_one(s), strict=True)) for s in (a, b))
    assert ob.relation(ra, rb) == rel


def test_annotate_families_and_sugars():
    keys = list(ob.ANNOTATION_SCHEMA)
    q3g = dict(zip(keys, ob.annotate_one("OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"), strict=True))
    assert q3g["family"] == "flavone/flavonol" and q3g["n_sugar"] == 1
    assert q3g["aglycone"] == dict(zip(keys, ob.annotate_one("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"), strict=True))["aglycone"]
    chol = dict(zip(keys, ob.annotate_one("CC(C)CCCC(C)C1CCC2C3CC=C4CC(O)CCC4(C)C3CCC12C"), strict=True))
    assert chol["family"] == "steroid"
    assert ob.annotate_one("not a smiles")[0] is None
