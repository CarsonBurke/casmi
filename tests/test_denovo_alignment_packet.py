"""Tiny provenance adversaries only; no real data, model or training run."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

# Publication tree has no historical denovo package. Avoid importing mutable main.
ROOT = Path(__file__).resolve().parents[1]
PREFIX = '_packet_test'
package = types.ModuleType(PREFIX)
package.__path__ = []
sys.modules[PREFIX] = package
for name in ('alignment_selection', 'alignment_packet'):
    spec = importlib.util.spec_from_file_location(PREFIX + '.' + name,
        ROOT / 'src/casmi/denovo' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
p = sys.modules[PREFIX + '.alignment_packet']


def fixture():
    structures = {'mol_id': [10, 20, 30], 'metric_key': ['a', 'b', 'c'],
                  'development': [False, True, False]}
    retention = {**structures, 'retained': np.array([True, False, True])}
    owner = np.array([0, 1, 0, 2, 1])
    spectra = np.array([2, 4, 5, 9, 12])
    retained = {'original_acquisition_row': np.array([0, 2, 3]),
                'original_prepared_owner': np.array([0, 0, 2]),
                'store_spectrum_indices': np.array([2, 5, 9])}
    witnesses = [{'scope': 'both', 'kind': 'b1', 'prepared_row': 1, 'metric_key': 'b',
                  'similarity': .8, 'threshold': .7}]
    return [structures, retention, owner, spectra, retained, np.array([False, True, False]),
            np.zeros(3, bool), witnesses]


def test_explicit_original_owner_remapping():
    rows, remap = p.validate_retention(*fixture())
    assert rows.tolist() == [0, 2]
    assert remap.tolist() == [0, -1, 1]


@pytest.mark.parametrize('mutation', ['reorder', 'compact_owner', 'omitted', 'wrong_key', 'witness'])
def test_retention_rejects_subtle_substitutions(mutation):
    args = fixture()
    if mutation == 'reorder':
        args[1]['mol_id'] = [20, 10, 30]
    elif mutation == 'compact_owner':
        args[4]['original_prepared_owner'] = np.array([0, 0, 1])
    elif mutation == 'omitted':
        args[4]['original_acquisition_row'] = np.array([0, 3])
    elif mutation == 'wrong_key':
        args[7][0]['metric_key'] = 'a'
    else:
        args[7] = []
    with pytest.raises(ValueError):
        p.validate_retention(*args)


def test_inventory_rejects_subset_fallback_and_byte_drift(tmp_path):
    paths = {'src/casmi/inverse/model.py': 'frozen', **{n: n for n in p.OVERLAYS}}
    for name, contents in paths.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    hashes = {n: p.file_digest(tmp_path / n) for n in paths}
    measured = {'verified_source_sha256': {n: h for n, h in hashes.items() if n not in p.OVERLAYS}}
    overlay = {n: hashes[n] for n in p.OVERLAYS}
    assert p.runtime_inventory(tmp_path, measured, overlay) == hashes
    with pytest.raises(ValueError, match='exact reviewed'):
        p.runtime_inventory(tmp_path, measured, {})
    (tmp_path / 'src/casmi/inverse/data.py').write_text('mutable fallback')
    with pytest.raises(ValueError, match='inventory'):
        p.runtime_inventory(tmp_path, measured, overlay)
    (tmp_path / 'src/casmi/inverse/data.py').unlink()
    (tmp_path / 'src/casmi/inverse/model.py').write_text('main drift')
    with pytest.raises(ValueError, match='digest'):
        p.runtime_inventory(tmp_path, measured, overlay)


def test_prep_is_not_execution_packet(tmp_path):
    packet = tmp_path / 'packet.json'
    packet.write_text(json.dumps({'version': 1, 'status': 'blocked_missing_embeddings'}))
    with pytest.raises(ValueError, match='CPU preparation only'):
        p.verify_training_packet(packet, p.file_digest(packet), tmp_path, tmp_path)
    with pytest.raises(ValueError, match='digest'):
        p.verify_training_packet(packet, '0' * 64, tmp_path, tmp_path)


def test_loaded_module_outside_runtime_is_rejected(tmp_path, monkeypatch):
    module = types.ModuleType('casmi.fake')
    module.__file__ = str(tmp_path.parent / 'mutable.py')
    monkeypatch.setitem(sys.modules, 'casmi.fake', module)
    with pytest.raises(ValueError):
        p.verify_loaded_modules(tmp_path, {})


def test_historical_roles_are_not_arbitrary_subset():
    selection = {'source_files': {'a/prepared/structures.parquet': 'a' * 64,
                                  'a/validation.parquet': 'b' * 64}}
    assert p.files_binding(selection, '/prepared/structures.parquet')['path'] == 'a/prepared/structures.parquet'
    with pytest.raises(ValueError, match='exact historical'):
        p.files_binding(selection, '/calibration.npz')
    selection['source_files']['b/prepared/structures.parquet'] = 'c' * 64
    with pytest.raises(ValueError, match='exact historical'):
        p.files_binding(selection, '/prepared/structures.parquet')


def test_historical_relocation_rejects_unrelated_paths():
    assert p.relocate_historical_inputs({
        '/home/marvin/Documents/repositories/casmi/data/x': 'a' * 64}) == {'data/x': 'a' * 64}
    for path in ('data/x', '/other/data/x'):
        with pytest.raises(ValueError, match='outside original'):
            p.relocate_historical_inputs({path: 'a' * 64})


def test_finalization_cannot_invent_frozen_parents(tmp_path):
    prep = tmp_path / 'prep.json'
    prep.write_text(json.dumps({'status': 'blocked_missing_embeddings', 'parents': {}}))
    with pytest.raises(ValueError, match='parents'):
        p.finalize_packet(prep, p.file_digest(prep), source_root=tmp_path, runtime_root=tmp_path,
                          certificate=tmp_path / 'nonexistent', recipe=tmp_path / 'nonexistent',
                          output=tmp_path / 'ready.json')
    assert not (tmp_path / 'ready.json').exists()


def test_stale_runtime_bytecode_is_rejected(tmp_path):
    cache = tmp_path / 'src/casmi/__pycache__'
    cache.mkdir(parents=True)
    (cache / 'model.cpython-312.pyc').write_bytes(b'stale executable code')
    with pytest.raises(ValueError, match='bytecode cache forbidden'):
        p.runtime_inventory(tmp_path, {'verified_source_sha256': {}},
                            {name: 'a' * 64 for name in p.OVERLAYS})


def test_ready_packet_requires_reviewed_environment_before_sources(tmp_path):
    packet = tmp_path / 'packet.json'
    packet.write_text(json.dumps({'version': 1, 'status': 'ready_for_separately_authorized_execution',
                                  'environment': {'packages': {}}}))
    with pytest.raises(ValueError, match='environment binding'):
        p.verify_training_packet(packet, p.file_digest(packet), tmp_path, tmp_path)
