"""Exact audited spellings, canonical aliases and durable normalization progress."""
import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.action_evidence import normalization as module
from casmi.action_evidence.chemistry import canonical_molecule
from casmi.chem import metric_key


class InlinePool:
    """Keep failure injection deterministic; a separate test exercises real spawn."""

    def __init__(self, **kwargs):
        assert kwargs['max_workers'] <= 4
        assert kwargs['mp_context'].get_start_method() == 'spawn'

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, values, **kwargs):
        return map(function, values)


@pytest.fixture
def audit(tmp_path, monkeypatch):
    structures = pl.DataFrame({'mol_id': [0, 1], 'smiles': ['CCO', 'OCC'],
                               'key': [metric_key('CCO'), metric_key('OCC')],
                               'formula': ['C2H6O', 'C2H6O']})
    corpus = tmp_path / module.STRUCTURES
    corpus.parent.mkdir(parents=True)
    structures.write_parquet(corpus)
    cache = tmp_path / module.AUDIT
    cache.parent.mkdir(parents=True)
    structures.with_columns(pl.col('key').alias('metric_key')).write_parquet(cache)
    protocol = tmp_path / module.PROTOCOL
    protocol.write_text(json.dumps({'artifacts': {'corrected_corpus_metric_keys.parquet': {
        'path': module.AUDIT, 'sha256': module._digest(cache)}}, 'source_changed_during_audit': False,
        'executing_source_hashes': {'src/casmi/chem.py': module.AUDIT_CHEM_SHA256}}))
    monkeypatch.setattr(module, 'AUDIT_PINS', {name: module._digest(tmp_path / name)
                                              for name in (module.AUDIT, module.PROTOCOL, module.STRUCTURES)})
    return tmp_path, structures


def test_full_audit_exact_spelling_and_source_pins(audit):
    root, structures = audit
    keys, bindings = module.load_corpus_keys(root, structures)
    assert keys == {'CCO': metric_key('CCO'), 'OCC': metric_key('OCC')}
    assert bindings[str((root / module.AUDIT).resolve())] == module._digest(root / module.AUDIT)
    with pytest.raises(ValueError, match='exact-spelling'):
        module.load_corpus_keys(root, structures.with_columns(pl.lit('COC').alias('smiles')))
    (root / module.PROTOCOL).write_text('{}')
    with pytest.raises(ValueError, match='source changed'):
        module.load_corpus_keys(root, structures)


def test_audited_reuse_rejects_changed_rdkit_or_metric_implementation(audit, tmp_path, monkeypatch):
    root, structures = audit
    keys, bindings = module.load_corpus_keys(root, structures)
    monkeypatch.setattr(module.rdBase, 'rdkitVersion', '2099.01.1')
    with pytest.raises(ValueError, match='RDKit'):
        module.load_corpus_keys(root, structures)
    with pytest.raises(ValueError, match='RDKit'):
        module.normalize_many(['CCO'], tmp_path / 'cache', audited_keys=keys, source_bindings=bindings)
    monkeypatch.setattr(module.rdBase, 'rdkitVersion', module.AUDITED_RDKIT)
    monkeypatch.setattr(module, 'METRIC_SHA256', 'wrong-code')
    with pytest.raises(ValueError, match='audited metric implementation'):
        module.normalize_many(['CCO'], tmp_path / 'cache', audited_keys=keys, source_bindings=bindings)


def test_canonical_alias_uses_only_exact_normalized_audit_key(audit, tmp_path, monkeypatch):
    root, structures = audit
    keys, bindings = module.load_corpus_keys(root, structures)
    monkeypatch.setattr(module, 'ProcessPoolExecutor', InlinePool)
    seen = []
    original = module._identify

    def identify(s):
        seen.append(s)
        return original(s)

    monkeypatch.setattr(module, '_identify', identify)
    result = module.normalize_many(['OCC', 'CCO', 'NCC', 'CCN', 'bad', 'OCC'], tmp_path / 'cache',
                                    audited_keys=keys, source_bindings=bindings)
    assert result['OCC'] == {'canonical_smiles': 'CCO', 'metric_key': keys['CCO'], 'formula': 'C2H6O'}
    assert seen == ['CCN', 'bad']  # Both aliases share one new canonical-key calculation.
    assert result['NCC'] == result['CCN']
    assert result['bad'] == {'canonical_smiles': 'bad', 'metric_key': None, 'formula': None}
    assert list(result) == sorted(result)
    again = module.normalize_many(list(result), tmp_path / 'cache',
                                   audited_keys=keys, source_bindings=bindings)
    assert again == result and seen == ['CCN', 'bad']
    progress = json.loads((tmp_path / 'cache/progress.json').read_text())
    assert progress['canonical_cache_hits'] == len(result)
    assert progress['metric_unknown_unique'] == 0


def test_original_audit_alias_does_not_authorize_unseen_canonical_spelling(audit, tmp_path, monkeypatch):
    root, structures = audit
    # The audit need not contain the exact canonical spelling. Keep only OCC;
    # CCO must then be independently keyed even though its source alias is audited.
    structures = structures.slice(1)
    structures.write_parquet(root / module.STRUCTURES)
    structures.with_columns(pl.col('key').alias('metric_key')).write_parquet(root / module.AUDIT)
    protocol = json.loads((root / module.PROTOCOL).read_text())
    protocol['artifacts']['corrected_corpus_metric_keys.parquet']['sha256'] = module._digest(root / module.AUDIT)
    (root / module.PROTOCOL).write_text(json.dumps(protocol))
    monkeypatch.setattr(module, 'AUDIT_PINS', {name: module._digest(root / name)
                                             for name in module.AUDIT_PINS})
    keys, bindings = module.load_corpus_keys(root, structures)
    monkeypatch.setattr(module, 'ProcessPoolExecutor', InlinePool)
    seen = []
    monkeypatch.setattr(module, '_identify', lambda s: (seen.append(s) or s, 'INDEPENDENTKEY'))
    actual = module.normalize_many(['OCC'], tmp_path / 'cache', audited_keys=keys, source_bindings=bindings)
    assert seen == ['CCO']
    assert actual['OCC']['metric_key'] == 'INDEPENDENTKEY'


def test_interrupted_metric_chunks_resume_without_repeating_canonical_work(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(module, 'CHUNK', 1)
    original = module._identify
    seen = []

    def fail_second(s):
        seen.append(s)
        if len(seen) == 2:
            raise RuntimeError('injected interruption')
        return original(s)

    monkeypatch.setattr(module, '_identify', fail_second)
    with pytest.raises(RuntimeError, match='interruption'):
        module.normalize_many(['CCO', 'CCN'], tmp_path / 'cache')
    monkeypatch.setattr(module, '_canonicalize', lambda s: pytest.fail('canonicalization should resume'))
    resumed = []
    monkeypatch.setattr(module, '_identify', lambda s: (resumed.append(s) or original(s)))
    result = module.normalize_many(['CCO', 'CCN'], tmp_path / 'cache')
    assert list(result) == ['CCN', 'CCO']
    assert resumed == ['CCO']


def test_changed_bindings_or_rows_cannot_reuse_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'ProcessPoolExecutor', InlinePool)
    cache = tmp_path / 'cache'
    module.normalize_many(['CCO'], cache)
    with sqlite3.connect(cache / 'records.sqlite') as database:
        database.execute("UPDATE canonical SET smiles = 'COC'")
    with pytest.raises(ValueError, match='canonical row changed'):
        module.normalize_many(['CCO'], cache)
    with pytest.raises(ValueError, match='one to four'):
        module.normalize_many(['CCO'], tmp_path / 'invalid', workers=5)


def test_spawn_normalization_matches_original_chemistry(tmp_path):
    strings = ['OCC', '[CH3:1]O', 'CC(=O)C', 'bad', 'C.C']
    result = module.normalize_many(strings, tmp_path / 'spawn', workers=4)
    for s in strings:
        try:
            normalized = Chem.MolToSmiles(canonical_molecule(s))
        except ValueError:
            normalized = s
        mol = Chem.MolFromSmiles(normalized)
        assert result[s] == {'canonical_smiles': normalized, 'metric_key': metric_key(normalized),
                              'formula': None if mol is None else CalcMolFormula(mol)}


def test_metric_pin_tracks_function_and_enumerator():
    source = Path(metric_key.__code__.co_filename).read_bytes()
    assert module._metric_digest(source) == module.METRIC_SHA256
    assert module._metric_digest(source + b'\ndef other(): return Chem.MolFromSmiles("C")\n') == module.METRIC_SHA256
    assert module._metric_digest(source.replace(b'[:14]', b'[:13]', 1)) != module.METRIC_SHA256
    assert module._metric_digest(source + b'\n_TAUTOMER.SetMaxTautomers(1)\n') != module.METRIC_SHA256
