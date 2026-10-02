import numpy as np

from casmi.inverse.data import FingerprintStore, build_fp_store, collate_fingerprints, concat_fingerprints


def test_fp_store_gather_and_batch_match_rowwise(tmp_path):
    smiles = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1"]
    build_fp_store(smiles, tmp_path, workers=2, chunk=2)
    store = FingerprintStore.load(tmp_path)
    assert len(store) == len(smiles)
    rows = np.array([4, 0, 2, 2])
    for got, ref in ((store.gather(rows), [store.get(int(r)) for r in rows]),
                     (store.batch(1, 4), [store.get(r) for r in range(1, 4)])):
        ref = collate_fingerprints(ref)
        assert all((got[k] == ref[k]).all() for k in got)


def test_concat_fingerprints_matches_rowwise(tmp_path):
    smiles = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1"]
    build_fp_store(smiles, tmp_path, workers=2)
    store = FingerprintStore.load(tmp_path)
    a, b = np.array([3, 1]), np.array([0, 4, 4])
    got = concat_fingerprints(store.gather(a), store.gather(b))
    ref = collate_fingerprints([store.get(int(r)) for r in np.r_[a, b]])
    assert all((got[k] == ref[k]).all() for k in got)
