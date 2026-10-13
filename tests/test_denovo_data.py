import json

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.denovo.data import Arrays, cap_similarities, prepare_arrays, relative_batch
from casmi.denovo.tokens import Vocab, random_smiles


def test_randomization_is_stateless_and_preserves_structure():
    mol = Chem.MolFromSmiles('CC(O)CC(=O)N')
    first = [random_smiles(mol, np.random.default_rng(i)) for i in range(20)]
    # Unrelated RDKit RNG calls cannot change a resumed sample.
    Chem.MolToSmiles(mol, doRandom=True)
    again = [random_smiles(mol, np.random.default_rng(i)) for i in range(20)]
    assert first == again
    assert len(set(first)) > 1
    assert {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in first} == {Chem.MolToSmiles(mol)}


def test_uint64_packed_similarity_and_empty():
    target = np.zeros((2, 32), np.uint64)
    target[0, 0] = (1 << 63) | 3
    relatives = np.zeros((2, 3, 32), np.uint64)
    relatives[0, 0, 0] = target[0, 0]
    relatives[0, 1, 0] = 3
    relatives[0, 2, 0] = 4
    result = cap_similarities(target, relatives)
    np.testing.assert_allclose(result[0], [1, 2 / 3, 0])
    np.testing.assert_array_equal(result[1], 0)


def test_array_alignment_and_equivalent_relative_exclusion(tmp_path):
    corpus, out = tmp_path / 'corpus', tmp_path / 'arrays'
    corpus.mkdir()
    vocab = Vocab.build({'C', 'O', '[Cu]'})
    (corpus / 'vocab.json').write_text(json.dumps({'tokens': vocab.tokens}))
    pl.DataFrame({'smiles': ['CCO', 'OCC', '[Cu]'], 'formula': ['C2H6O', 'C2H6O', 'Cu'],
                  'tokens': [vocab.encode(s)[1:-1].tolist() for s in ['CCO', 'OCC', '[Cu]']],
                  'excluded': [False, False, True]}).write_parquet(corpus / 'corpus.parquet')
    prepare_arrays(corpus, out)
    np.save(out / 'keys.npy', np.array(['LFQSCWFLJHTTHZ', 'LFQSCWFLJHTTHZ', ''], dtype='S14'))
    arrays = Arrays(out)
    assert [arrays.smiles(i) for i in range(3)] == ['CCO', 'OCC', '[Cu]']
    np.testing.assert_array_equal(arrays.counts[2], 0)
    fp = np.zeros((3, 32), np.uint64)
    fp[0, 0], fp[1, 0] = 1, 2
    result = relative_batch(np.array([[1]]), np.array([[.9]]), np.array([0]), np.array([.9]),
                            arrays, np.ones((3, 512)), fp, 4, np.random.default_rng(0), 0)
    assert not result['relative_tokens'].any()
