import numpy as np
import pytest

from casmi.denovo.measured import development_key, formula_features, permitted_rows


def test_exact_formula_scales_and_unsupported_elements():
    value = formula_features(['C2H6O'])
    assert value.shape == (1, 13)
    assert value[0, 0] == pytest.approx(.02)
    assert value[0, -1] == pytest.approx(.046041865)
    with pytest.raises(ValueError, match='unsupported'):
        formula_features(['NaCl'])


def test_identity_exclusion_and_split_are_equivalence_key_based():
    keys = np.array(['same', 'other', '', 'same'])
    assert permitted_rows(keys, {'same'}).tolist() == [False, True, False, False]
    assert development_key('same') == development_key('same')


def test_competition_lineage_checks_rows_structure_mapping_and_forbidden_origins():
    import polars as pl

    from casmi.denovo.measured import competition_lineage

    raw = pl.DataFrame({'ingest_lib': ['mona', 'HMDB'], 'inchikey14': ['a', 'b']})
    structures = pl.DataFrame({'mol_id': [0, 1], 'train_ik14s': [['a'], ['b']]})
    meta = pl.DataFrame({'spec_id': [1, 0], 'mol_id': [1, 0], 'lib': ['HMDB', 'mona']})
    assert competition_lineage(meta, structures, raw).tolist() == [False, True]
    with pytest.raises(ValueError, match='lineage'):
        competition_lineage(meta.with_columns(lib=pl.lit('other')), structures, raw)


def test_cpu_planner_applies_identity_global_masks_and_raw_lineage(tmp_path):
    from types import SimpleNamespace

    import polars as pl
    import torch

    from casmi.chem import metric_key
    from casmi.denovo.measured import plan, verify

    n = 40
    spectra, corpus = tmp_path / 'spectra', tmp_path / 'corpus'
    spectra.mkdir()
    corpus.mkdir()
    smiles = ['C' * (i + 1) for i in range(n)]
    keys = [metric_key(s) for s in smiles]
    structures = tmp_path / 'structures.parquet'
    pl.DataFrame({'mol_id': range(n), 'smiles': smiles, 'key': keys,
                  'formula': [f'C{i + 1}H{2 * (i + 1) + 2}' for i in range(n)],
                  'n_heavy': range(1, n + 1), 'train_ik14s': [[k] for k in keys]}).write_parquet(structures)
    meta = pl.DataFrame({'spec_id': range(n), 'mol_id': range(n), 'lib': ['mona'] * n,
                         'adduct_id': [0] * n, 'n_peaks': [30] * n, 'ppm': [0.] * n, 'high_res': [True] * n})
    meta.write_parquet(spectra / 'meta.parquet')
    for name in ('ce', 'mz', 'intensity', 'peak_off'):
        np.save(spectra / f'{name}.npy', np.zeros(n))
    (spectra / 'adducts.txt').write_text('[M+H]+')
    raw = tmp_path / 'raw.parquet'
    pl.DataFrame({'ingest_lib': ['mona'] * n, 'inchikey14': keys}).write_parquet(raw)
    masks = {}
    for name, values in [('validation', [0]), ('excluded_mols', [1]), ('excluded_spectra', [2])]:
        masks[name] = tmp_path / f'{name}.npy'
        np.save(masks[name], np.asarray(values, dtype=np.int64))
    arrays_dir, bench_dir = tmp_path / 'arrays', tmp_path / 'bench'
    arrays_dir.mkdir()
    bench_dir.mkdir()
    key_path, exclusion = arrays_dir / 'keys.npy', bench_dir / 'train_excluded.npy'
    np.save(key_path, np.asarray(keys, dtype='S14'))
    mask = np.zeros(n, bool)
    mask[3] = True
    np.save(exclusion, mask)
    pl.DataFrame({'excluded': np.zeros(n, bool)}).write_parquet(corpus / 'corpus.parquet')
    import json

    from casmi.denovo.prepare_hash import digest

    corpus_digest = digest(corpus / 'corpus.parquet')
    (arrays_dir / 'manifest.json').write_text(json.dumps({'inputs': {'corpus.parquet': corpus_digest}, 'outputs': {'keys.npy': digest(key_path)}}))
    (bench_dir / 'manifest.json').write_text(json.dumps({'inputs': {str(corpus / 'corpus.parquet'): corpus_digest}, 'outputs': {'train_excluded.npy': digest(exclusion)}}))
    truths = tmp_path / 'truths.parquet'
    pl.DataFrame({'smiles': [smiles[4]]}).write_parquet(truths)
    checkpoint = tmp_path / 'inverse.pt'
    torch.save({'config': {'min_peaks': 5, 'max_abs_ppm': 10, 'high_res_only': False}}, checkpoint)
    out = tmp_path / 'prepared'
    plan(SimpleNamespace(out=out, checkpoint=checkpoint, structures=structures, spectra=spectra,
                         corpus=corpus, raw=raw, keys=key_path, train_excluded=exclusion,
                         queries=truths, recent=truths, **masks))
    manifest = verify(out)
    prepared = pl.read_parquet(out / 'structures.parquet')
    assert prepared['mol_id'].min() == 5
    assert manifest['structures'] == n - 5
    assert manifest['allowed_measured_libraries'] == ['mona']
    assert manifest['development_identities'] > 0
