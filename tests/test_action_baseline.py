import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SPEC = importlib.util.spec_from_file_location('baseline', Path(__file__).parents[1] / 'src/casmi/action_evidence/baseline.py')
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def packet_fixture(tmp_path):
    packet = tmp_path / 'packet'
    packet.mkdir()
    pl.DataFrame({'query_id': ['train:1'], 'spectra': [[7, 7, 3]]}).write_parquet(packet / 'queries.parquet')
    pl.DataFrame({'query_id': ['train:1', 'train:1'], 'metric_key': ['same', 'same'],
                  'smiles': ['CC', 'C=C']}).write_parquet(packet / 'candidates.parquet')
    pl.DataFrame({'smiles': ['CC', 'C=C']}).write_parquet(packet / 'molecules.parquet')
    return packet


def test_exact_spelling_and_repeated_acquisition_occurrences(tmp_path):
    packet = packet_fixture(tmp_path)
    frame, queries = baseline.expected_rows(packet)
    assert len(frame) == 6
    assert queries == {'train:1': [7, 7, 3]}
    for _, group in frame.group_by('smiles'):
        assert group['acquisition_index'].to_list() == [0, 1, 2]
        assert group['spectrum_position'].to_list() == [7, 7, 3]
    assert frame['molecule_index'].n_unique() == 2


def test_lookup_requires_ordered_occurrence_slice(tmp_path):
    packet = packet_fixture(tmp_path)
    frame, queries = baseline.expected_rows(packet)
    cache = object.__new__(baseline.BaselineScores)
    cache.queries = queries
    cache.values = {(r['query_id'], r['metric_key'], r['smiles'], r['acquisition_index']):
                    (-(r['acquisition_index'] + 1.), r['smiles'] == 'CC') for r in frame.iter_rows(named=True)}
    rows = [{'metric_key': 'same', 'smiles': 'CC'}, {'metric_key': 'same', 'smiles': 'C=C'}]
    ll, support = cache.lookup('train:1', rows, [7, 3], 1)
    np.testing.assert_array_equal(ll, [[-2., -3.], [0., 0.]])
    np.testing.assert_array_equal(support, [[True, True], [False, False]])
    assert ll.dtype == np.float32
    with pytest.raises(ValueError):
        cache.lookup('train:1', rows, [7, 3], 0)
    with pytest.raises(KeyError):
        cache.lookup('train:1', [{'metric_key': 'same', 'smiles': 'CCC'}], [7], 0)


def test_support_and_universe_fail_closed(tmp_path):
    expected, _ = baseline.expected_rows(packet_fixture(tmp_path))
    frame = expected.with_columns(pl.lit(-2.).alias('spec_ll'), pl.lit(True).alias('supported'))
    baseline.validate_payload(frame, expected)
    with pytest.raises(ValueError):
        baseline.validate_payload(frame.head(5), expected)
    with pytest.raises(ValueError):
        baseline.validate_payload(frame.with_columns(pl.lit(None, dtype=pl.Float64).alias('spec_ll')), expected)
    with pytest.raises(ValueError):
        baseline.validate_payload(frame.with_columns(pl.lit(False).alias('supported')), expected)
    baseline.validate_payload(frame.with_columns(pl.lit(None, dtype=pl.Float64).alias('spec_ll'), pl.lit(False).alias('supported')), expected)


def test_modified_packet_payload_rejected(tmp_path):
    packet = packet_fixture(tmp_path)
    payload = {'outputs': {name: baseline.sha256(packet / name) for name in ['queries.parquet', 'candidates.parquet', 'molecules.parquet']}}
    (packet / 'manifest.json').write_text(json.dumps(payload))
    chemistry = {'schema': 'action-evidence-cpu-chemistry-v1', 'population_sha256': baseline.sha256(packet / 'manifest.json'),
                 'molecules_sha256': payload['outputs']['molecules.parquet'], 'files': {}}
    (packet / 'chemistry_manifest.json').write_text(json.dumps(chemistry))
    (packet / 'queries.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='population payload changed'):
        baseline.verify_packet(packet)


def test_packed_full_store_retains_split_destinations(monkeypatch):
    from casmi.forward import data, train
    monkeypatch.setattr(data, 'pack_greedy', lambda costs, limits: np.array([2]))
    class Shape:
        def limits(self):
            return ()
    class Collator:
        shape = Shape()
    sentinel = object()
    observed = []
    monkeypatch.setattr(data, 'MoleculeSource', lambda store, molecule: (store, molecule))
    def split(collator, items):
        observed.extend(items)
        return [(None, {'n_spectra': 2}), (None, {'n_spectra': 1})]
    monkeypatch.setattr(train, 'collate_fitting', split)
    units = [(np.array([10, 11]), 0, [7, 7]), (np.array([12]), 1, [3])]
    batches = list(baseline.PackedAcquisitions(sentinel, Collator(), units, np.zeros((2, 1))))
    assert observed == [((sentinel, 0), [7, 7]), ((sentinel, 1), [3])]
    assert [b['destination'].tolist() for b in batches] == [[10, 11], [12]]


def test_publication_preserves_existing_and_never_marks_partial(tmp_path, monkeypatch):
    staging, out = tmp_path / 'stage', tmp_path / 'out'
    staging.mkdir()
    (staging / 'per_acquisition.parquet').write_bytes(b'complete payload')
    (staging / 'complete.json').write_text('{}')
    out.mkdir()
    with pytest.raises(FileExistsError):
        baseline.publish_directory(staging, out)
    assert list(out.iterdir()) == []
    out.rmdir()
    real_link = baseline.os.link
    def fail_completion(source, destination):
        if Path(destination).name == 'complete.json':
            raise KeyboardInterrupt
        return real_link(source, destination)
    monkeypatch.setattr(baseline.os, 'link', fail_completion)
    with pytest.raises(KeyboardInterrupt):
        baseline.publish_directory(staging, out)
    assert not (out / 'complete.json').exists()
    assert (out / 'per_acquisition.parquet').read_bytes() == b'complete payload'
    with pytest.raises(FileExistsError):
        baseline.publish_directory(staging, out)


@pytest.mark.parametrize('changed', ['marker', 'payload'])
def test_cache_replacement_during_read_is_not_certified(tmp_path, monkeypatch, changed):
    packet = packet_fixture(tmp_path)
    (packet / 'manifest.json').write_text('{}')
    directory = tmp_path / 'baseline'
    directory.mkdir()
    frame, _ = baseline.expected_rows(packet)
    frame = frame.with_columns(pl.lit(-1.).alias('spec_ll'), pl.lit(True).alias('supported'))
    payload = directory / 'per_acquisition.parquet'
    frame.write_parquet(payload)
    marker = directory / 'complete.json'
    marker.write_text(json.dumps({'schema': baseline.SCHEMA, 'packet_sha256': baseline.sha256(packet / 'manifest.json'),
                                 'bindings': {str(packet / 'manifest.json'): baseline.sha256(packet / 'manifest.json')},
                                 'outputs': {'per_acquisition.parquet': baseline.sha256(payload)}}))
    monkeypatch.setattr(baseline, 'verify_packet', lambda packet: None)
    real_read = baseline.pl.read_parquet
    def replacing_read(path, *args, **kwargs):
        result = real_read(path, *args, **kwargs)
        if Path(path) == payload:
            if changed == 'marker':
                value = json.loads(marker.read_text())
                value['unrelated_replacement'] = True
                marker.write_text(json.dumps(value))
            else:
                frame.with_columns(pl.lit(-9.).alias('spec_ll')).write_parquet(payload)
        return result
    monkeypatch.setattr(baseline.pl, 'read_parquet', replacing_read)
    with pytest.raises(ValueError, match='changed while loading'):
        baseline.BaselineScores(directory, packet)


def test_original_acquisition_contract_keeps_order_and_rejects_bad_charge():
    from types import SimpleNamespace
    class Adducts:
        charge = np.array([1, -1])
        def __len__(self):
            return 2
    spectra = SimpleNamespace(adduct_id=np.array([0, 1]), adducts=Adducts(), lib_id=np.array([0, 0]),
                              domain_id=np.array([0, 0]), precursor_mz=np.array([100., 101.]))
    baseline.validate_acquisitions(spectra, np.array([1, 0, 1]))
    spectra.adducts.charge = np.array([2, -1])
    with pytest.raises(ValueError, match='single-charge'):
        baseline.validate_acquisitions(spectra, np.array([0]))
