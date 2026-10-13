import numpy as np
import polars as pl

from casmi.chem import morgan_fingerprints, tanimoto
from casmi.denovo.bench import eligibility, equivalent_mask, identify, quantile_caps, write_masks
from casmi.denovo.tokens import Vocab


def test_quantile_matching_preserves_order_and_ties():
    a = np.array([.9, .1, .5, .5])
    caps = quantile_caps(a, np.array([.2, .4, .6, .8]))
    assert caps[1] < caps[2] == caps[3] < caps[0]
    np.testing.assert_allclose(caps, [.725, .275, .5, .5])


def test_metric_equivalent_holdout_includes_different_standard_ik14():
    rows = identify(pl.DataFrame({'smiles': ['CC(=O)C', 'C=C(O)C', 'CCO'],
                                 'formula': ['C3H6O', 'C3H6O', 'C2H6O']}))
    truth = rows.head(1)
    assert rows['ik14'][0] != rows['ik14'][1]
    np.testing.assert_array_equal(equivalent_mask(rows, truth), [True, True, False])


def test_streamed_masks_equal_dense_strict_caps_and_union(tmp_path):
    rows = identify(pl.DataFrame({'smiles': ['CCO', 'CCCO', 'CCCCO', 'c1ccccc1', 'CC(=O)C', 'C=C(O)C'],
                                 'formula': ['C2H6O', 'C3H8O', 'C4H10O', 'C6H6', 'C3H6O', 'C3H6O'],
                                 'excluded': [False, False, False, True, False, False]}))
    b1 = rows.head(2).with_columns(cap=pl.Series([.5, .6]))
    b2 = rows.slice(4, 1)
    fps = morgan_fingerprints(rows['smiles'].to_list())
    got = write_masks(rows, fps, b1, b2, tmp_path, block=2)
    packed = np.load(tmp_path / 'b1_excluded.packbits.npy')
    masks = np.unpackbits(packed, axis=1, bitorder='little')[:, :len(rows)].astype(bool)
    held = equivalent_mask(rows, pl.concat([b1, b2], how='diagonal_relaxed'))
    expected = tanimoto(fps[:2], fps) >= b1['cap'].to_numpy()[:, None]
    expected |= held | rows['excluded'].to_numpy()
    np.testing.assert_array_equal(masks, expected)
    np.testing.assert_array_equal(np.load(tmp_path / 'train_excluded.npy'), expected.any(0))
    np.testing.assert_array_equal(got['knowledge_remaining'], (~expected).sum(1))
    assert np.all(got['nearest_remaining'].to_numpy() < b1['cap'].to_numpy())


def test_cap_equality_is_excluded(tmp_path):
    rows = identify(pl.DataFrame({'smiles': ['CCO', 'CCCO'], 'formula': ['C2H6O', 'C3H8O']}))
    truth = identify(pl.DataFrame({'smiles': ['CCCCO'], 'formula': ['C4H10O']}))
    fps = morgan_fingerprints(rows['smiles'].to_list())
    truth_fp = morgan_fingerprints(truth['smiles'].to_list())
    truth = truth.with_columns(cap=pl.lit(float(tanimoto(truth_fp, fps)[0, 0])))
    write_masks(rows, fps, truth, truth.head(0), tmp_path, block=1)
    assert np.unpackbits(np.load(tmp_path / 'b1_excluded.packbits.npy'), bitorder='little')[0]


def test_unsupported_rows_retained_in_denominator():
    rows = pl.DataFrame({'smiles': ['CCO', 'CCCC', '[SiH4]'], 'formula': ['C2H6O', 'C4H10', 'H4Si']})
    result = eligibility(rows, Vocab.build({'C', 'O'}), max_tokens=3)
    assert len(result) == 3
    assert result['eligible'].to_list() == [True, False, False]
    assert result['unsupported_reason'][1] == 'length'


def test_prep_freezes_rows_masks_and_detects_tampering(tmp_path):
    import json
    from types import SimpleNamespace

    import pytest

    from casmi.chem import metric_key
    from casmi.denovo.bench import prep, verify

    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    rows = identify(pl.DataFrame({'smiles': ['CCCO', 'CCCCO', 'c1ccccc1'],
                                 'formula': ['C3H8O', 'C4H10O', 'C6H6'], 'excluded': [False] * 3}))
    rows.write_parquet(corpus / 'corpus.parquet')
    np.save(corpus / 'fps.npy', morgan_fingerprints(rows['smiles'].to_list()))
    (corpus / 'vocab.json').write_text(json.dumps({'tokens': list(Vocab.build({'C', 'O'}).tokens)}))
    truth = identify(pl.DataFrame({'smiles': ['CCO'], 'formula': ['C2H6O']}))
    pl.DataFrame({'qid': [17], 'pool': ['np'], 'cls': ['C3'], 'smiles': ['CCO'], 'formula': ['C2H6O'],
                  'key': [metric_key('CCO')], 'mass': [46.0419]}).write_parquet(tmp_path / 'queries.parquet')
    pl.DataFrame({'ik14': [truth['ik14'][0], 'fake'], 'set': ['eval_np', 'recent'],
                  'smiles': ['CCO', '[SiH4]'], 'formula': ['C2H6O', 'H4Si'],
                  'nn_sim': [.8, .5]}).write_parquet(tmp_path / 'distance.parquet')
    args = SimpleNamespace(out=tmp_path / 'bench', corpus=corpus, queries=tmp_path / 'queries.parquet',
                           distance=tmp_path / 'distance.parquet', workers=1, block=1, max_tokens=160)
    prep(args)
    manifest = verify(args.out)
    assert (manifest['n_b1'], manifest['n_b2'], manifest['n_b2_eligible']) == (1, 1, 0)
    assert pl.read_parquet(args.out / 'b1.parquet')['qid'].to_list() == [17]
    assert np.load(args.out / 'train_excluded.npy').shape == (3,)
    with pytest.raises(FileExistsError):
        prep(args)
    (args.out / 'b2.parquet').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='frozen benchmark changed'):
        verify(args.out)


def test_baseline_binding_rejects_changed_products_and_missing_provenance(tmp_path):
    import json

    import pytest

    from casmi.denovo.bench import sha256, verify_baseline

    (tmp_path / 'manifest.json').write_text('{}')
    products = tmp_path / 'baseline_products.parquet'
    pl.DataFrame({'qid': [1], 'smiles': ['CCO']}).write_parquet(products)
    metadata = {'benchmark_sha256': sha256(tmp_path / 'manifest.json'),
                'products_sha256': sha256(products)}
    (tmp_path / 'baseline.json').write_text(json.dumps(metadata))
    assert verify_baseline(tmp_path, products) == metadata
    pl.DataFrame({'qid': [1], 'smiles': ['CCN']}).write_parquet(products)
    with pytest.raises(ValueError, match='baseline products changed'):
        verify_baseline(tmp_path, products)
    metadata.pop('products_sha256')
    (tmp_path / 'baseline.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='lack frozen provenance'):
        verify_baseline(tmp_path, products)
