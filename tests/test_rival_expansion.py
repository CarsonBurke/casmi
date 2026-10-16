"""Tiny source-closure fixtures; no normalization, DB scan or model execution."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('rival_expansion', Path(__file__).parents[1]
    / 'scripts/experiments/prepare_rival_expansion.py')
expansion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expansion)


def fixture(tmp_path):
    packet, normalization, baseline, decoys = [tmp_path / p for p in ('parent', 'normalization', 'baseline', 'decoys')]
    for p in (packet / 'frozen', normalization, baseline, decoys):
        p.mkdir(parents=True)
    queries = pl.DataFrame({'query_id': ['train:7'], 'split': ['train'], 'formula': ['C2H6O'],
                           'truth_key': ['TRUTH'], 'spectra': [[4, 9]]})
    current = pl.DataFrame({'query_id': ['train:7', 'train:7'], 'smiles': ['truth', 'existing'],
                           'metric_key': ['TRUTH', 'EXIST'], 'origin': ['supervised_training_positive', 'hard_training_rival']})
    for name, frame in [('queries', queries), ('candidates', current),
                        ('molecules', pl.DataFrame({'smiles': ['truth', 'existing']}))]:
        frame.write_parquet(packet / f'{name}.parquet')
    originals = ['truth-alias', 'key-changed', 'unknown', 'existing-raw', 'excluded', 'wrong-formula']
    hard = decoys / 'hard.parquet'
    pl.DataFrame({'mol_id': [7] * 6 + [8], 'formula': ['C2H6O'] * 7,
                  'smiles': originals + ['other-owner'],
                  'key': ['OLDTRUTH', 'EXCLUDED', 'UNKNOWN', 'EXIST', 'OLD-X', 'OLD-F', 'OTHER'],
                  'tanimoto': [.9, .8, .7, .6, .5, .4, .3]}, schema_overrides={'mol_id': pl.UInt32, 'tanimoto': pl.Float32}).write_parquet(hard)
    source = normalization / 'implementation.py'
    source.write_text('# Frozen normalization fixture, never executed.\n')
    binding = {'implementation': {str(source): expansion.digest(source)}, 'schema': 'fixture-normalization'}
    binding_sha = expansion.json_hash(binding)
    database = normalization / 'records.sqlite'
    records = [('truth-alias', 'truth', 'C2H6O'), ('key-changed', 'new', 'C2H6O'),
               ('existing-raw', 'existing', 'C2H6O'), ('excluded', 'excluded-canonical', 'C2H6O'),
               ('wrong-formula', 'wrong', 'CH4')]
    metrics = [('truth', 'TRUTH'), ('new', 'NEW'), ('existing', 'EXIST'), ('excluded-canonical', 'EXCLUDED'), ('wrong', 'WRONG')]
    with sqlite3.connect(database) as con:
        con.execute('CREATE TABLE metadata (binding TEXT NOT NULL)')
        con.execute('INSERT INTO metadata VALUES (?)', (json.dumps(binding),))
        con.execute('CREATE TABLE canonical (original TEXT PRIMARY KEY, smiles TEXT, formula TEXT, checksum TEXT)')
        con.execute('CREATE TABLE metric (smiles TEXT PRIMARY KEY, key TEXT, checksum TEXT)')
        con.executemany('INSERT INTO canonical VALUES (?,?,?,?)', [(*r, expansion.json_hash([binding_sha, *r])) for r in records])
        con.executemany('INSERT INTO metric VALUES (?,?,?)', [(*r, expansion.json_hash([binding_sha, *r])) for r in metrics])
    norm_manifest = normalization / 'manifest.json'
    norm_manifest.write_text(json.dumps({'binding': binding, 'binding_sha256': binding_sha,
                                         'outputs': {'records.sqlite': expansion.digest(database)}}))
    manifest = {'normalization_manifest': str(norm_manifest), 'normalization_manifest_sha256': expansion.digest(norm_manifest),
                'excluded_metric_keys': ['EXCLUDED'], 'sources': {str(hard): expansion.digest(hard)},
                'outputs': {f'{name}.parquet': expansion.digest(packet / f'{name}.parquet') for name in ('queries', 'candidates', 'molecules')}}
    (packet / 'manifest.json').write_text(json.dumps(manifest))
    packet_sha = expansion.digest(packet / 'manifest.json')
    np.save(packet / 'frozen/counts.npy', np.array([4, 4], np.int32))
    (packet / 'frozen/manifest.json').write_text(json.dumps({'packet_sha256': packet_sha, 'checkpoint_sha256': 'weights',
        'encoder_provenance_sha256': 'provenance', 'files': {'counts.npy': expansion.digest(packet / 'frozen/counts.npy')}}))
    pl.DataFrame({'query_id': ['train:7', 'train:7'], 'smiles': ['existing'] * 2, 'metric_key': ['EXIST'] * 2,
                  'spectrum_position': [4, 9], 'supported': [True, True], 'spec_ll': [-1., -2.]}).write_parquet(baseline / 'per_acquisition.parquet')
    (baseline / 'complete.json').write_text(json.dumps({'packet_sha256': packet_sha, 'checkpoint_sha256': 'weights',
        'outputs': {'per_acquisition.parquet': expansion.digest(baseline / 'per_acquisition.parquet')}}))
    return dict(root=tmp_path, parent_packet=packet, out=tmp_path / 'published', normalization_manifest=norm_manifest,
                normalization_db=database, hard_source=hard, baseline_cache=baseline, frozen_packet=packet,
                new_normalization_cache=tmp_path / 'new-normalization')


def test_full_source_bound_packet_handles_collisions_keys_and_dependencies(tmp_path):
    args = fixture(tmp_path)
    database_before = args['normalization_db'].read_bytes()
    result = expansion.prepare(**args)
    assert result['status'] == 'NONREADY_REQUEST_PACKET' and result['trainable'] is False
    rows = pl.read_parquet(args['out'] / 'candidate_readiness.parquet')
    assert rows.height == 6 and not rows['trainable'].any()
    by_original = {r['original_smiles']: r for r in rows.iter_rows(named=True)}
    collision = by_original['truth-alias']
    assert collision['canonical_metric_key'] == collision['truth_key']
    assert collision['candidate_status'] == 'REJECTED_CANONICAL_IDENTITY_OR_FORMULA'
    assert not any(collision[key] for key in ('normalization_requested', 'allowed_membership_requested', 'frozen_state_requested', 'baseline_ll_requested'))
    changed = by_original['key-changed']
    assert changed['raw_key_provisional_excluded'] is True
    assert changed['canonical_formula_and_exclusion_valid'] is True
    assert changed['canonical_metric_key'] == 'NEW' and changed['hard_source_key_disagrees']
    assert changed['allowed_source_status'] == 'UNVERIFIED_ALLOWED_DB_FLAGS'
    assert changed['allowed_membership_requested'] and changed['frozen_state_requested'] and changed['baseline_ll_requested']
    unknown = by_original['unknown']
    assert unknown['normalization_requested'] and unknown['missing_baseline_spectrum_positions'] == [4, 9]
    assert unknown['frozen_state_status'] == 'PENDING_NORMALIZATION'
    existing = by_original['existing-raw']
    assert existing['allowed_source_status'] == 'INHERITED_PARENT_CANONICAL_PAIR'
    assert existing['baseline_status'] == 'EXISTING_EXACT_SUPPORTED_SCALAR_COVERAGE'
    assert not existing['allowed_membership_requested'] and not existing['baseline_ll_requested'] and not existing['frozen_state_requested']
    assert args['normalization_db'].read_bytes() == database_before
    assert not args['new_normalization_cache'].exists()
    assert pl.read_parquet(args['out'] / 'known_valid_canonical_candidates.parquet').height == 2
    raw = pl.read_parquet(args['out'] / 'selected_raw_candidates.parquet')
    assert raw['hard_row_index'].to_list() == list(range(6))
    assert result['hard_source']['whole_file_sha256_freshly_verified'] is False
    assert result['hard_source']['selected_semantic_sha256'] == expansion.semantic(raw)


def test_existing_publication_cannot_be_overwritten(tmp_path):
    args = fixture(tmp_path)
    expansion.prepare(**args)
    manifest = (args['out'] / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError, match='immutable publication'):
        expansion.prepare(**args)
    assert (args['out'] / 'manifest.json').read_bytes() == manifest


@pytest.mark.parametrize('mode', ['normalization-cache', 'output-under-input', 'cache-under-output'])
def test_readonly_cache_and_output_write_guards(tmp_path, mode):
    args = fixture(tmp_path)
    before = args['normalization_db'].read_bytes()
    if mode == 'normalization-cache':
        args['new_normalization_cache'] = args['normalization_db'].parent
    elif mode == 'output-under-input':
        args['out'] = args['parent_packet'] / 'new-output'
    else:
        args['new_normalization_cache'] = args['out'] / 'new-cache'
    with pytest.raises(ValueError, match='readonly|separate'):
        expansion.prepare(**args)
    assert args['normalization_db'].read_bytes() == before


def test_modified_indexed_row_checksum_is_rejected_without_writes(tmp_path):
    args = fixture(tmp_path)
    with sqlite3.connect(args['normalization_db']) as con:
        con.execute("UPDATE metric SET key='CHANGED' WHERE smiles='new'")
    with pytest.raises(ValueError, match='row checksum'):
        expansion.prepare(**args)
    assert not args['out'].exists()


@pytest.mark.parametrize('value', [None, float('nan'), float('inf')])
def test_supported_missing_or_nonfinite_scalar_cannot_suppress_scoring_request(tmp_path, value):
    args = fixture(tmp_path)
    path = args['baseline_cache'] / 'per_acquisition.parquet'
    frame = pl.read_parquet(path).with_columns(pl.Series('spec_ll', [value, -2.], dtype=pl.Float64))
    frame.write_parquet(path)
    manifest = args['baseline_cache'] / 'complete.json'
    bound = json.loads(manifest.read_text())
    bound['outputs']['per_acquisition.parquet'] = expansion.digest(path)
    manifest.write_text(json.dumps(bound))
    with pytest.raises(ValueError, match='scalar is not finite'):
        expansion.prepare(**args)
    assert not args['out'].exists()


def test_explicit_root_resolves_relative_paths_independently_of_cwd(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    relative = {name: value.relative_to(tmp_path) if name != 'root' else value for name, value in args.items()}
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = expansion.prepare(**relative)
    assert result['parent_packet'] == str(args['parent_packet'])
    assert args['out'].exists()



def test_publication_retains_exact_producer_bytes_and_rejects_changed_loaded_source(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    result = expansion.prepare(**args)
    retained = Path(result['reproducer']['path'])
    assert retained.is_relative_to(args['out'])
    assert retained.read_bytes() == expansion.PRODUCER_BYTES
    assert expansion.digest(retained) == result['reproducer']['sha256']
    assert result['reproducer']['source_snapshot_inside_packet'] is True
    other = dict(args, out=tmp_path / 'other-output')
    monkeypatch.setattr(expansion, 'PRODUCER_BYTES', b'changed loaded source')
    with pytest.raises(ValueError, match='producer source changed'):
        expansion.prepare(**other)
    assert not other['out'].exists()
