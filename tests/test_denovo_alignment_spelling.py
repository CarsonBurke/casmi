import numpy as np
import pytest

from casmi.denovo.alignment_spelling import exclusion_union, identity_maximum


def test_maximum_both_spelling_sets_and_exact_equality():
    fp = np.array([[1], [3], [4]], dtype=np.uint64)
    refs = np.array([[8], [1]], dtype=np.uint64)
    keys, maximum, c, r = identity_maximum(['a', 'a', 'b'], fp, refs, block=1)
    assert keys.tolist() == ['a', 'b']
    assert maximum.tolist() == [1., 0.]
    assert c.tolist() == [0, 2]
    assert r.tolist() == [1, 0]
    result = dict(exclusion_union(['a', 'a', 'b'], fp, {7: refs}, {7: 1.}, block=2))[7]
    assert result['excluded'].tolist() == [True, False]


def test_identity_max_matches_dense_and_block_invariant():
    rng = np.random.default_rng(0)
    c = rng.integers(1, 128, (30, 2), dtype=np.uint64)
    r = rng.integers(1, 128, (7, 2), dtype=np.uint64)
    k = np.array([str(i // 3) for i in range(30)])
    inter = np.bitwise_count(c[:, None] & r).sum(-1)
    dense = inter / (np.bitwise_count(c).sum(1)[:, None] + np.bitwise_count(r).sum(1) - inter)
    a = identity_maximum(k, c, r, block=1)
    b = identity_maximum(k, c, r, block=13)
    for left, right in zip(a, b, strict=True):
        assert np.array_equal(left, right)
    for i, key in enumerate(a[0]):
        assert a[1][i] == dense[k == key].max()
        assert a[1][i] == dense[a[2][i], a[3][i]]


def test_invalid_or_empty_fingerprints_fail():
    with pytest.raises(ValueError):
        identity_maximum(['a'], np.array([[0]], dtype=np.uint64), np.array([[1]], dtype=np.uint64))
    with pytest.raises(ValueError):
        list(exclusion_union(['a'], np.array([[1]], dtype=np.uint64), {1: np.array([[1]], dtype=np.uint64)}, {1: float('nan')}))


def test_raw_lineage_preserves_original_rows_and_rejects_wrong_owner_or_library():
    import polars as pl

    from casmi.denovo.alignment_spelling import verified_raw_occurrences

    meta = pl.DataFrame(dict(spec_id=[17], mol_id=[3], lib=['enveda-180']))
    raw = pl.DataFrame(dict(spec_id=[17], ingest_lib=['enveda-180'], inchikey14=['raw-key'], normalized_smiles=['CCO']))
    measured = pl.DataFrame(dict(mol_id=[3], train_ik14s=[['raw-key']], key=['metric-key']))
    result = verified_raw_occurrences(meta, raw, measured, {'metric-key'})
    assert result.to_dicts() == [dict(metric_key='metric-key', smiles='CCO', source_row=17)]
    with pytest.raises(ValueError, match='lineage'):
        verified_raw_occurrences(meta, raw.with_columns(ingest_lib=pl.lit('other')), measured, {'metric-key'})
    with pytest.raises(ValueError, match='lineage'):
        verified_raw_occurrences(meta, raw.with_columns(inchikey14=pl.lit('other')), measured, {'metric-key'})
    with pytest.raises(ValueError, match='prohibited'):
        verified_raw_occurrences(meta.with_columns(lib=pl.lit('hmdb')), raw.with_columns(ingest_lib=pl.lit('hmdb')), measured, {'metric-key'})


def test_validation_shard_binding_missing_and_changed_fail(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import polars as pl

    from casmi.denovo.alignment_selection import file_digest

    path = Path(__file__).resolve().parents[1] / 'scripts/v13/audit_alignment_spellings.py'
    spec = importlib.util.spec_from_file_location('spelling_cli', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    variants = tmp_path / 'variants.parquet'
    pl.DataFrame(dict(variant_id=[0], metric_key=['test'], smiles=['CCO'])).write_parquet(variants)
    chemistry = dict(rdkit=module.rdBase.rdkitVersion, chem_sha256=file_digest(Path(module.chemistry.__file__)),
                     radius=2, bits=2048, grouping='metric_key only; fingerprint each original observed spelling without tautomer canonicalization')
    (tmp_path / 'discovery.json').write_text(json.dumps(dict(outputs_sha256={'variants.parquet': file_digest(variants)}, chemistry=chemistry)))
    monkeypatch.setattr(module.chemistry, 'metric_key', lambda _: 'test')
    module.validate(SimpleNamespace(output=tmp_path, discovery_sha256=file_digest(tmp_path / 'discovery.json')))
    receipt = tmp_path / 'validated/000000000.json'
    receipt.unlink()
    with pytest.raises(ValueError, match='prior validation shard set'):
        module.validate(SimpleNamespace(output=tmp_path, discovery_sha256=file_digest(tmp_path / 'discovery.json'), previous_validation_sha256=file_digest(tmp_path / 'validation.json')))


def test_validation_identity_disagreement_stops_before_committing(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import polars as pl

    from casmi.denovo.alignment_selection import file_digest

    path = Path(__file__).resolve().parents[1] / 'scripts/v13/audit_alignment_spellings.py'
    spec = importlib.util.spec_from_file_location('spelling_cli2', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    variants = tmp_path / 'variants.parquet'
    pl.DataFrame(dict(variant_id=[0], metric_key=['wrong'], smiles=['CCO'])).write_parquet(variants)
    chemistry = dict(rdkit=module.rdBase.rdkitVersion, chem_sha256=file_digest(Path(module.chemistry.__file__)),
                     radius=2, bits=2048, grouping='metric_key only; fingerprint each original observed spelling without tautomer canonicalization')
    (tmp_path / 'discovery.json').write_text(json.dumps(dict(outputs_sha256={'variants.parquet': file_digest(variants)}, chemistry=chemistry)))
    with pytest.raises(ValueError, match='disagrees'):
        module.validate(SimpleNamespace(output=tmp_path, discovery_sha256=file_digest(tmp_path / 'discovery.json')))
    assert not list((tmp_path / 'validated').glob('*.parquet'))
    assert json.loads((tmp_path / 'ambiguity.json').read_text())['status'] == 'stopped_metric_identity_disagreement'


def test_reference_specific_caps_not_cap_of_closest_reference():
    fp = np.array([[7]], dtype=np.uint64)
    references = {'closer': np.array([[3]], dtype=np.uint64), 'lower_cap': np.array([[1]], dtype=np.uint64)}
    result = dict(exclusion_union(['a'], fp, references, {'closer': .9, 'lower_cap': .3}))
    assert result['closer']['maximum'][0] > result['lower_cap']['maximum'][0]
    assert not result['closer']['excluded'][0]
    assert result['lower_cap']['excluded'][0]


@pytest.mark.parametrize('corruption', ['count', 'identity', 'fingerprint'])
def test_rebound_shard_receipt_cannot_hide_wrong_population_or_shape(tmp_path, corruption):
    import importlib.util
    from pathlib import Path

    import polars as pl

    from casmi.denovo.alignment_selection import file_digest

    path = Path(__file__).resolve().parents[1] / 'scripts/v13/audit_alignment_spellings.py'
    spec = importlib.util.spec_from_file_location('spelling_shard_check', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = pl.DataFrame(dict(variant_id=[0], metric_key=['key'], smiles=['CCO']))
    shard = expected.with_columns(fingerprint=pl.Series([[1] * 32], dtype=pl.List(pl.UInt64)))
    proof = dict(count=1, start=0, variants_sha256='source', chemistry={})
    report = dict(outputs_sha256={'variants.parquet': 'source'}, chemistry={})
    if corruption == 'count':
        proof['count'] = 5
    elif corruption == 'identity':
        shard = shard.with_columns(variant_id=pl.lit(1, dtype=pl.Int64))
    else:
        shard = shard.with_columns(fingerprint=pl.Series([[1]], dtype=pl.List(pl.UInt64)))
    target = tmp_path / 'shard.parquet'
    shard.write_parquet(target)
    proof['sha256'] = file_digest(target)
    with pytest.raises(ValueError, match='validation shard'):
        module.validate_shard(target, proof, expected, report)
