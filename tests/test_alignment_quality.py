"""Declared paired quality statistics and resumable publications; no model runs."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/run_alignment_quality.py'
spec = importlib.util.spec_from_file_location('alignment_quality', SCRIPT)
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def fixture():
    rows = [{'qid': i, 'metric_key': str(i), 'eligible_acquisition_count': int(i != 3),
             'reporting_stratum': 'e180-containing' if i < 2 else 'other',
             'source_libraries': ['test-lib']} for i in range(4)]
    recipe = {'population': rows, 'statistics': {'np_pub_cells': 'unavailable'}, 'scope': 'development'}
    hits = {'U': [True, False, False, False], 'A': [True, True, True, False],
            'F': [True, True, False, False]}
    outcomes = {(i, arm): {'qid': i, 'metric_key': str(i), 'arm': arm,
        'status': 'unsupported' if i == 3 else 'ok', 'truth_reach128': hits[arm][i],
        'elapsed_seconds': 1.0, 'valid_metric_keys': 5} for i in range(4) for arm in quality.ARMS}
    return recipe, outcomes


def test_statistics_include_unsupported_misses_and_paired_attribution():
    recipe, outcomes = fixture()
    result = quality.aggregate(recipe, outcomes)
    assert result['denominator'] == 4
    assert result['contrasts']['A-U']['mean'] == .5
    assert result['contrasts']['A-F']['mean'] == .25
    assert result['contrasts']['A-U']['rescues'] == ['1', '2']
    assert result['contrasts']['A-F']['rescues'] == ['2']
    assert result['cells']['supported']['n'] == 3
    assert result['cells']['all4']['hits'] == {'U': 1, 'A': 3, 'F': 2}
    assert result['cells']['other']['rescues'] == {'A-U': 1, 'A-F': 1}
    assert result['np_pub_cells'] == 'unavailable'
    assert result == quality.aggregate(recipe, outcomes)


def test_fixed_population_requires_every_arm_and_unsupported_result():
    recipe, outcomes = fixture()
    del outcomes[3, 'F']
    with pytest.raises(ValueError, match='including unsupported'):
        quality.aggregate(recipe, outcomes)


@pytest.mark.parametrize('field,value', [('metric_key', 'wrong'), ('arm', 'F'), ('qid', 10)])
def test_results_bound_to_query_identity_and_arm(field, value):
    recipe, outcomes = fixture()
    outcomes[0, 'U'][field] = value
    with pytest.raises(ValueError, match='fixed population'):
        quality.aggregate(recipe, outcomes)


def test_unsupported_cannot_be_counted_as_reach():
    recipe, outcomes = fixture()
    outcomes[3, 'A']['truth_reach128'] = True
    with pytest.raises(ValueError, match='fixed population'):
        quality.aggregate(recipe, outcomes)


def test_atomic_shard_publish_resume_and_tamper_detection(tmp_path):
    folder = quality.shard_folder(tmp_path, 7, 'A')
    quality.publish_shard(folder, 'bound', {'status': 'unsupported', 'truth_reach128': False})
    assert quality.verify_shard(folder, 'bound') == {'status': 'unsupported', 'truth_reach128': False}
    with pytest.raises(ValueError, match='different protocol'):
        quality.verify_shard(folder, 'other')
    (folder / 'readout.json').write_text('{}')
    with pytest.raises(ValueError, match='output changed'):
        quality.verify_shard(folder, 'bound')


def test_partial_and_existing_shards_are_never_replaced(tmp_path):
    folder = quality.shard_folder(tmp_path, 7, 'A')
    folder.mkdir(parents=True)
    partial = folder / 'readout.json'
    partial.write_text('original')
    with pytest.raises(ValueError, match='partial shard preserved'):
        quality.verify_shard(folder, 'bound')
    with pytest.raises(ValueError, match='destination appeared'):
        quality.publish_shard(folder, 'bound', {})
    assert partial.read_text() == 'original'
    assert len(list(folder.parent.glob('A.partial-*'))) == 1


def test_failed_receipt_publication_leaves_no_partial_final(tmp_path, monkeypatch):
    path = tmp_path / 'complete.json'

    def fail(*args):
        raise InterruptedError()

    monkeypatch.setattr(quality.os, 'link', fail)
    with pytest.raises(InterruptedError):
        quality.atomic_json(path, {'complete': True})
    assert not path.exists()
    orphan, = tmp_path.glob('complete.json.partial-*')
    assert json.loads(orphan.read_text()) == {'complete': True}


def test_input_bindings_reject_changed_sources(tmp_path):
    source = tmp_path / 'source'
    source.write_text('frozen')
    binding = {'source': quality.bind(source, tmp_path)}
    quality.verify_bindings(tmp_path, binding)
    source.write_text('modified')
    with pytest.raises(ValueError, match='changed frozen input'):
        quality.verify_bindings(tmp_path, binding)


def test_canonical_binding_is_independent_of_dictionary_insertion_order():
    assert quality.canonical({'a': 1, 'b': 2}) == quality.canonical({'b': 2, 'a': 1})
    assert quality.BUDGET == {'draws': 128, 'sample_batch': 128, 'beam_width': 32, 'retained': 128,
                              'temperature': 1.0, 'max_len': 162, 'relative_count': 4}


def test_protocol_freezes_complete_population_and_runner_before_execution(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import polars as pl

    validation = tmp_path / 'validation.parquet'
    pl.DataFrame({'formula': ['CH4'] * 436, 'libs': [['library']] * 436}).write_parquet(validation)
    evaluation = tmp_path / 'data/splits/queries.parquet'
    evaluation.parent.mkdir(parents=True)
    pl.DataFrame({'key': ['outer']}).write_parquet(evaluation)
    gate = [{'qid': i, 'validation_row': i, 'metric_key': f'gate{i}',
             'eligible_acquisition_count': int(i < 428),
             'reporting_stratum': 'e180-containing' if i < 147 else 'other'} for i in range(436)]
    packet = {'_selection_contract': SimpleNamespace(gate=gate), 'runtime_sources': {},
              '_production_contract': {'source_roles': {}, 'parents': {},
                **{n: {'path': n, 'sha256': n} for n in ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')}},
              'data_files': {'validation': {'path': 'validation.parquet'}}}
    inputs = {}
    for name in ('packet', 'production_receipt', 'correctness'):
        path = tmp_path / (name + '.json')
        path.write_text('{}')
        inputs[name] = path
    args = SimpleNamespace(source_root=tmp_path, out=tmp_path / 'quality', **inputs)
    monkeypatch.setattr(quality, 'load_inputs', lambda args: (packet, None, None, None))
    receipt = quality.prepare(args)
    protocol = quality.read(args.out / 'protocol.json')
    assert receipt['status'] == 'prepared_no_models_executed'
    assert len(protocol['population']) == 436
    assert sum(bool(r['eligible_acquisition_count']) for r in protocol['population']) == 428
    assert protocol['population'][0]['source_libraries'] == ['library']
    assert protocol['statistics']['interval'].endswith('central95%;10000replicates')
    assert protocol['predictions']['A_over_U_reach_ratio'] == [1.5, 2.0]
    assert quality.digest(Path(receipt['frozen_runner'])) == quality.digest(SCRIPT)
    with pytest.raises(FileExistsError):
        quality.prepare(args)


def test_summary_intervals_and_reported_net_match_identity_rescues():
    recipe, outcomes = fixture()
    summary = quality.aggregate(recipe, outcomes)
    for contrast in summary['contrasts'].values():
        assert 'central95' in contrast
        assert contrast['mean'] == (len(contrast['rescues']) - len(contrast['losses'])) / summary['denominator']
        assert contrast['central95'][0] <= contrast['mean'] <= contrast['central95'][1]


def test_production_byte_verification_includes_weights_vocab_roles_and_parents(tmp_path):
    from types import SimpleNamespace

    names = ['bank', 'arrays_manifest', 'generator_checkpoint', 'corpus_vocab', 'parent']
    bindings = {}
    for name in names:
        path = tmp_path / name
        path.write_text(name)
        bindings[name] = quality.bind(path, tmp_path)
    packet = {'_production_contract': {
        'source_roles': {'embeddings': bindings['bank']}, 'parents': {'source': bindings['parent']},
        **{name: bindings[name] for name in ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')}}}
    assert set(quality.production_sources(packet)) == set(names)
    args = SimpleNamespace(source_root=tmp_path)
    quality.verify_production_sources(args, packet)
    (tmp_path / 'generator_checkpoint').write_text('different weights same shape')
    with pytest.raises(ValueError, match='source digest differs'):
        quality.verify_production_sources(args, packet)


def mocked_execution(tmp_path, monkeypatch, *, unsupported=False):
    """Exercise execute itself while replacing every neural/runtime operation."""
    import sys
    import types
    from dataclasses import dataclass
    from types import SimpleNamespace

    @dataclass
    class Config:
        width: int = 1

    calls = []

    def forbid(*args, **kwargs):
        pytest.fail('neural decoding called in offline control-flow test')

    modules = {
        'casmi.denovo.alignment_packet': {'verify_loaded_modules': lambda *a: None},
        'casmi.denovo.alignment_production': {'generator_condition': forbid},
        'casmi.denovo.condition_factorial': {
            'account': forbid, 'certify_caches': forbid, 'initialize_cuda': lambda: calls.append('initialize'),
            'proposal_readout': forbid, 'selected': forbid},
        'casmi.denovo.dev_generation': {'sampling_seed': forbid},
        'casmi.denovo.evaluate': {'load_generator': lambda *a: (calls.append('load') or SimpleNamespace(config=Config()), None, None)},
        'casmi.denovo.sample': {'beam_decode': forbid, 'sample_decode': forbid},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    root = tmp_path
    out = tmp_path / 'quality'
    out.mkdir()
    inputs = {}
    for name in ('packet', 'production_receipt', 'correctness'):
        path = tmp_path / (name + '.json')
        path.write_text('{}')
        inputs[name] = path
    row = {'qid': 0, 'metric_key': 'identity', 'eligible_acquisition_count': int(not unsupported),
           'reporting_stratum': 'other', 'source_libraries': ['library']}
    packet = {'runtime_sources': {}, '_production_contract': {
        'source_roles': {}, 'parents': {}, 'generator_config': {'width': 1},
        **{n: {'path': n, 'sha256': n} for n in ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')}}}
    recipe = {'runner_sha256': quality.digest(SCRIPT), 'budget': quality.BUDGET, 'arms': list(quality.ARMS),
        'inputs': {n: quality.bind(p, root) for n, p in inputs.items()},
        'population': [row], 'population_sha256': quality.canonical([row]), 'runtime_sources': {},
        'production_inputs': quality.production_sources(packet), 'statistics': {'np_pub_cells': 'unavailable'},
        'scope': 'offline control-flow fixture'}
    quality.atomic_json(out / 'protocol.json', recipe)
    args = SimpleNamespace(source_root=root, runtime_root=root, out=out, session_minutes=1, **inputs)
    monkeypatch.setattr(quality, 'load_inputs', lambda args: (packet, None, {'qid': []}, {'contexts': []}))
    monkeypatch.setattr(quality, 'population', lambda args, packet: [row])
    monkeypatch.setattr(quality, 'verify_production_sources', lambda *a: calls.append('verify_numerical_sources'))
    return args, calls


def test_execute_deadline_reaches_real_checkpoint_branch_without_gpu(tmp_path, monkeypatch):
    args, calls = mocked_execution(tmp_path, monkeypatch)
    clock = iter([10.0, 100.0])
    monkeypatch.setattr(quality.time, 'monotonic', lambda: next(clock))
    result = quality.execute(args)
    assert result == {'status': 'session_checkpoint', 'completed_arm_queries': 0, 'required': 3}
    assert calls == ['initialize', 'load', 'verify_numerical_sources']
    assert not (args.out / 'shards').exists()


def test_execute_unsupported_shards_complete_and_resume_without_model_reload(tmp_path, monkeypatch):
    import itertools

    args, calls = mocked_execution(tmp_path, monkeypatch, unsupported=True)
    clock = itertools.count()
    monkeypatch.setattr(quality.time, 'monotonic', lambda: float(next(clock)))
    result = quality.execute(args)
    assert result['status'] == 'complete'
    assert calls.count('load') == 1
    for arm in quality.ARMS:
        marker = quality.shard_folder(args.out, 0, arm) / 'complete.json'
        assert marker.exists()
        readout = quality.read(marker.parent / 'readout.json')
        assert readout['status'] == 'unsupported'
        assert readout['truth_reach128'] is False
    assert quality.read(args.out / 'complete.json')['denominator'] == 1
    assert quality.execute(args)['status'] == 'complete'
    assert calls.count('load') == 1  # completed resume exits before initialization/loading


def test_execute_declared_panel_skips_verified_reused_arm_and_resumes(tmp_path, monkeypatch):
    import itertools

    args, calls = mocked_execution(tmp_path, monkeypatch, unsupported=True)
    row = quality.read(args.out / 'protocol.json')['population'][0]
    reused = {(0, 'U'): {'qid': 0, 'metric_key': row['metric_key'], 'arm': 'U',
                         'status': 'unsupported', 'truth_reach128': False, 'elapsed_seconds': 0.0}}
    clock = itertools.count()
    monkeypatch.setattr(quality.time, 'monotonic', lambda: float(next(clock)))
    assert quality.execute(args, ordered_rows=[row], reused_outcomes=reused)['status'] == 'complete'
    assert not quality.shard_folder(args.out, 0, 'U').exists()
    assert quality.shard_folder(args.out, 0, 'A').exists()
    assert quality.shard_folder(args.out, 0, 'F').exists()
    assert calls.count('load') == 1
    assert quality.execute(args, ordered_rows=[row], reused_outcomes=reused)['status'] == 'complete'
    assert calls.count('load') == 1


def test_execute_panel_rows_must_equal_actual_source_identity_records(tmp_path, monkeypatch):
    args, calls = mocked_execution(tmp_path, monkeypatch)
    row = quality.read(args.out / 'protocol.json')['population'][0]
    with pytest.raises(ValueError, match='source identities'):
        quality.execute(args, ordered_rows=[{**row, 'metric_key': 'different'}])
    assert 'load' not in calls
