"""CPU validation of prepared row/slot plans and complete-only profile joining."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.inverse.collate import HostCollator
from casmi.inverse.data import InverseShape
from casmi.inverse.ranking import CachedCandidates, ShortlistEval


@pytest.fixture
def workflow():
    root = Path(__file__).resolve().parents[1]
    folder = root / 'scripts/inverse_architecture'
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location('inverse_bounded_profile', folder / 'benchmark_bounded.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(folder))


def test_prepared_ranking_roundtrip_preserves_exact_ids_formulas_slots_and_masks(workflow, monkeypatch, tmp_path):
    shape = InverseShape(spectra=2, rows=2, row_len=8, peaks=3, mols=5, entries=64, ce_values=2,
                         graph_rows=2, graph_row_len=136)
    ranking = object.__new__(ShortlistEval)
    ranking.shape = shape
    ranking.queries = pl.DataFrame({'qid': [12, 19], 'spectra': [[3, 8], [5]]})
    ranking.owner = np.array([0, 1, 0, 1, 2], np.int64)
    ranking.specs = np.array([3, 8, 5], np.int64)
    ranking.cand_row = np.array([0, 1, 0, 1, 2], np.int64)
    ranking.cand_src = np.zeros(5, np.int64)
    ranking.cand_spec = np.array([0, 0, 1, 1, 2], np.int64)
    ranking.cand_formula = np.arange(20, dtype=np.uint8).reshape(5, 4)
    ranking.units = np.array([[0, 0, 2], [1, 2, 4], [2, 4, 5]], np.int64)
    ranking.plans = [np.array([0, 1]), np.array([2])]
    ranking.mols = object.__new__(CachedCandidates)
    ranking.mols.fp_rows = np.array([8, 2, 6], np.int64)
    ranking.mols.graph_rows = np.array([4, 1, 3], np.int64)
    ranking.mols.hashes = np.array([2, 5, 8], np.int64)
    ranking.mols.fps = object()
    ranking.mols.graphs = object()
    ranking.spectra = object()
    # As `ShortlistEval.__init__` leaves them: a host collator over the (unpicklable) stores.
    ranking.collator = HostCollator(shape, ranking.spectra, ranking.mols)
    ranking.prefix, ranking.workers = '', 3
    monkeypatch.setattr(workflow, 'fp_cache', lambda: SimpleNamespace(root=tmp_path/'fps'))
    monkeypatch.setattr(workflow, 'graph_cache', lambda: SimpleNamespace(root=tmp_path/'graphs'))
    from casmi.inverse.data import FingerprintStore
    # Reopened stores: fingerprint entries and atoms per cache row, peaks per spectrum (5 each, 3 kept).
    fps = SimpleNamespace(lengths=lambda rows: np.full(len(rows), 4))
    graphs = SimpleNamespace(atoms=lambda rows: np.full(len(rows), 10))
    spectra = SimpleNamespace(peak_off=np.arange(0, 100, 5))
    monkeypatch.setattr(FingerprintStore, 'cached', lambda _: fps)
    monkeypatch.setattr(workflow.GraphStore, 'cached', lambda _: graphs)
    path = tmp_path/'ranking.pt'
    payload = workflow.ranking_payload(ranking)
    assert 'fps' not in payload['molecules'] and 'graphs' not in payload['molecules']
    assert not {'spectra', 'mols', 'collator'} & set(payload['ranking'])
    workflow.save_tensor(path, payload)
    restored = workflow.restore_ranking(torch.load(path, weights_only=False), spectra)
    assert restored.queries.equals(ranking.queries)
    assert restored.shape == shape
    assert (restored.prefix, restored.workers) == ('', 3)
    # The collator `IsomerEval` plans and collates with reads the reopened spectra and molecules.
    assert isinstance(restored.collator, HostCollator)
    assert restored.collator.shape == shape
    assert restored.collator.spectra is spectra and restored.collator.mols is restored.mols
    np.testing.assert_array_equal(restored.collator.sizes(restored.specs), [4, 4, 4])
    assert restored.mols.fps is fps and restored.mols.graphs is graphs
    for a, b in zip(restored._plan(), ranking.plans, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    for name in ('owner', 'specs', 'cand_row', 'cand_src', 'cand_spec', 'cand_formula', 'units'):
        np.testing.assert_array_equal(getattr(restored, name), getattr(ranking, name), strict=True)
    for a, b in zip(restored.plans, ranking.plans, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    for name in ('fp_rows', 'graph_rows', 'hashes'):
        np.testing.assert_array_equal(getattr(restored.mols, name), getattr(ranking.mols, name), strict=True)
    # Flat buffer roundtrip includes signed token indices, valid masks and padding.
    buffer = torch.arange(shape.layout()[1], dtype=torch.int64).remainder(251).to(torch.uint8)
    path = tmp_path/'buffer.pt'
    workflow.save_tensor(path, buffer)
    observed = torch.load(path, weights_only=True)
    assert torch.equal(buffer, observed)
    for name, view in shape.views(buffer).items():
        assert torch.equal(view.view(torch.uint8), shape.views(observed)[name].view(torch.uint8))
    payload['fp_cache_root'] = 'wrong-root'
    with pytest.raises(ValueError, match='cache roots'):
        workflow.restore_ranking(payload, 'spectra')


def make_join_inputs(workflow, tmp_path):
    prep = tmp_path/'prepared'
    prep.mkdir()
    (prep/'manifest.json').write_text(json.dumps({'training_steps_per_epoch': 1026}))
    common = {'status': 'complete', 'prepared_sha256': workflow.file_digest(prep/'manifest.json'),
              'config': {'epochs': 7, 'eval_every_epochs': 1, 'session_minutes': 0}, 'shape': {'spectra': 256},
              'source_hashes': {'src/model.py': 'bound'}, 'data_inputs': {'table': 'bound'},
              'protocol_sha256': 'bound', 'benchmark_sha256': 'bound', 'runtime_versions': {'torch': 'bound'},
              'ranking_bindings': {'protocol': 'bound', 'queries': 'bound', 'candidates': 'bound'}, 'gpu_name': 'boundGPU'}
    train = {**common, 'phase': 'train', 'production_wall_ms_per_step': 200.,
             'production_steady_ms_per_step': 100., 'resident_wall_ms_per_step': 80.,
             'collator_startup_seconds': 30., 'first_batch_seconds': .5}
    ranking = {**common, 'phase': 'ranking', 'ranking_steady_seconds': 12., 'ranking_ema_seconds': 13.}
    args = SimpleNamespace(prepared=prep, train_result=tmp_path/'train.json',
                           ranking_result=tmp_path/'ranking.json', out=tmp_path/'joined.json')
    return args, train, ranking


def test_join_uses_complete_matching_actual_recipe_and_measured_cost(workflow, tmp_path):
    args, train, ranking = make_join_inputs(workflow, tmp_path)
    args.train_result.write_text(json.dumps(train))
    args.ranking_result.write_text(json.dumps(ranking))
    workflow.join(args)
    result = json.loads(args.out.read_text())
    assert result['training_total_steps'] == 7182
    assert result['ranking_evaluations'] == 7
    assert result['projected_sessions'] == 1
    # One startup; a refill at the session start and after each evaluation but the last.
    assert result['projected_pipeline_refills'] == 7
    assert result['full_recipe_estimated_seconds'] == pytest.approx(30+7182*.1+7*.5+7*25)
    assert result['full_recipe_conservative_projection_seconds'] == pytest.approx(30+7182*.2+7*25)
    assert result['phase_inputs']['train']['sha256'] == workflow.file_digest(args.train_result)


@pytest.mark.parametrize('mutation', ['incomplete', 'config', 'source', 'prepared'])
def test_join_rejects_incomplete_or_mismatched_phases(workflow, tmp_path, mutation):
    args, train, ranking = make_join_inputs(workflow, tmp_path)
    if mutation == 'incomplete':
        train['status'] = ranking['status'] = 'incomplete'
    elif mutation == 'config':
        ranking['config'] = {'epochs': 6, 'eval_every_epochs': 1, 'session_minutes': 0}
    elif mutation == 'source':
        ranking['source_hashes'] = {'src/model.py': 'changed'}
    else:
        train['prepared_sha256'] = ranking['prepared_sha256'] = 'wrong'
    args.train_result.write_text(json.dumps(train))
    args.ranking_result.write_text(json.dumps(ranking))
    with pytest.raises(ValueError):
        workflow.join(args)
    assert not args.out.exists()


def test_gpu_preflight_rejects_changed_input_stats_without_streaming_cache(workflow, tmp_path):
    path = tmp_path/'cache.bin'
    path.write_bytes(b'immutable prefix')
    manifest = {'data_inputs': {str(path): {'stat': workflow.file_stat(path), 'append_only_prefix': True}}}
    workflow.check_prepared_stats(manifest)
    with path.open('ab') as stream:
        stream.write(b'allowed append needs separately queued CPU verification')
    with pytest.raises(ValueError, match='rerun CPU preparation'):
        workflow.check_prepared_stats(manifest)


def test_prepared_coverage_counts_explanations_queries_and_full_pairs(workflow):
    shape = InverseShape(spectra=1, rows=1, row_len=8, peaks=3, mols=3, entries=64, ce_values=2,
                         graph_rows=1, graph_row_len=136, cross_peaks=1, fragment_cuts=2,
                         fragment_alternatives=2)
    buffer = torch.zeros(shape.layout()[1], dtype=torch.uint8)
    fields = shape.views(buffer.numpy())
    fields['mol_valid'][:2] = True
    fields['x_alt_count'][0] = [[1, 1], [3, 0]]
    fields['x_alt_query'][0] = [[0, 1], [0, 0]]
    coverage = workflow.buffer_coverage([buffer], shape)
    assert coverage['pairs'] == 2
    assert coverage['full_explanations'] == 5
    assert coverage['retained_explanations'] == 4
    assert coverage['matched_queries'] == 3
    assert coverage['fully_retained_queries'] == 2
    assert coverage['explanation_coverage'] == .8
    assert coverage['full_pair_coverage'] == .5


def ranking_fixture(workflow, tmp_path):
    queries, candidates = tmp_path/'queries.parquet', tmp_path/'candidates.parquet'
    queries.write_bytes(b'frozen-query-ids-and-acquisitions')
    candidates.write_bytes(b'frozen-candidate-row-order')
    protocol = tmp_path/'protocol.json'
    protocol.write_text(json.dumps({'status': 'ready', 'inputs': {
        'dev_queries': {'path': str(queries), 'sha256': workflow.file_digest(queries)},
        'dev_candidates': {'path': str(candidates), 'sha256': workflow.file_digest(candidates)}}}))
    return protocol


def test_saved_preparation_rejects_changed_protocol_before_loading_buffers(workflow, monkeypatch, tmp_path):
    from dataclasses import asdict
    protocol = ranking_fixture(workflow, tmp_path)
    cfg = workflow.core.InverseTrainConfig()
    cfg.ranking_manifest = str(protocol)
    config = tmp_path/'config.json'
    config.write_text(json.dumps(asdict(cfg)))
    prepared = tmp_path/'prepared'
    prepared.mkdir()
    monkeypatch.setattr(workflow, 'source_hashes', lambda: {})
    monkeypatch.setattr(workflow, 'runtime_versions', lambda: {'torch': 'bound'})
    (prepared/'manifest.json').write_text(json.dumps({
        'status': 'complete', 'config': asdict(cfg), 'config_sha256': workflow.file_digest(config),
        'source_hashes': {}, 'runtime_versions': {'torch': 'bound'}, 'data_inputs': {},
        'ranking_bindings': workflow.ranking_bindings(cfg)}))
    changed = json.loads(protocol.read_text())
    changed['revision'] = 'changed-after-ranking-payload-was-saved'
    protocol.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='prepared development protocol'):
        workflow.load_prepared(SimpleNamespace(prepared=prepared, config=config), cfg)


def test_cpu_hash_checkpoint_resume_reuses_only_unchanged_verified_files(workflow, monkeypatch, tmp_path):
    protocol = ranking_fixture(workflow, tmp_path)
    monkeypatch.setattr(workflow.core, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow.core, 'enabled_training_sources', lambda _: (0, 1))
    fp_root, graph_root = tmp_path/'cache/fps', tmp_path/'cache/graphs'
    monkeypatch.setattr(workflow, 'fp_cache', lambda: SimpleNamespace(root=fp_root))
    monkeypatch.setattr(workflow, 'graph_cache', lambda: SimpleNamespace(root=graph_root))
    first = fp_root/'idx.bin'
    for path in (first, graph_root/'idx.bin', tmp_path/'data/corpus/structures.parquet',
                 tmp_path/'data/decoys/decoys.parquet'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'bound-input')
    cfg = SimpleNamespace(splits='splits', negative_exclusions='', ranking_manifest=str(protocol))
    original = workflow.file_digest
    calls = []
    def tracked(path, *args):
        if path == first:
            calls.append(path)
        return original(path, *args)
    monkeypatch.setattr(workflow, 'file_digest', tracked)
    checkpoint = tmp_path/'hash_checkpoint.json'
    def record(partial, _):
        workflow.atomic_json(checkpoint, partial)
    def stop_after_first():
        if checkpoint.exists():
            raise TimeoutError('lease expired')
    with pytest.raises(TimeoutError):
        workflow.provenance(cfg, on_record=record, check_budget=stop_after_first)
    partial = json.loads(checkpoint.read_text())
    assert len(partial) == 1
    before = len(calls)
    complete = workflow.provenance(cfg, partial)
    assert len(calls) == before  # unchanged already-hashed bin is not streamed again
    assert set(partial) <= set(complete)
    assert workflow.input_identifier(tmp_path, protocol) in complete
    for entry in json.loads(protocol.read_text())['inputs'].values():
        assert workflow.input_identifier(tmp_path, Path(entry['path'])) in complete
    with first.open('ab') as stream:
        stream.write(b'valid-append')
    appended = workflow.provenance(cfg, complete)
    identifier = workflow.input_identifier(tmp_path, first)
    assert appended[identifier]['sha256'] == original(first)
    first.write_bytes(b'changed-prefix')
    with pytest.raises(ValueError, match='cache prefix changed'):
        workflow.provenance(cfg, appended)


@pytest.mark.parametrize('field,value', [('production_wall_ms_per_step', float('nan')),
                                       ('production_steady_ms_per_step', 0.),
                                       ('collator_startup_seconds', -1.),
                                       ('first_batch_seconds', 0.),
                                       ('resident_wall_ms_per_step', True)])
def test_projection_rejects_invalid_measured_cost(workflow, tmp_path, field, value):
    _, train, ranking = make_join_inputs(workflow, tmp_path)
    train[field] = value
    with pytest.raises(ValueError, match='measured cost'):
        workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 1026})


def test_projection_charges_a_refill_per_fractional_evaluation_and_no_epoch_boundary(workflow, tmp_path):
    _, train, ranking = make_join_inputs(workflow, tmp_path)
    train['config']['eval_every_epochs'] = .5
    costs = workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 1026})
    assert costs['ranking_evaluations'] == 14
    assert costs['projected_sessions'] == 1
    assert costs['projected_pipeline_refills'] == 14
    assert costs['full_recipe_estimated_seconds'] == pytest.approx(30+7182*.1+14*.5+14*25)
    # Epoch boundaries are free: halving the epoch length (twice the epochs) adds no startup or refill.
    train['config']['eval_every_epochs'], train['config']['epochs'] = 1, 14
    halved = workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 513})
    assert halved['training_total_steps'] == 7182
    assert halved['projected_pipeline_refills'] == 14
    assert halved['full_recipe_estimated_seconds'] == pytest.approx(costs['full_recipe_estimated_seconds'])


def test_projection_charges_one_collator_startup_per_session(workflow, tmp_path):
    _, train, ranking = make_join_inputs(workflow, tmp_path)
    one = workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 1026})
    work = 7182*.1+6*.5+7*25  # 896.2 s, however it is split
    train['config']['session_minutes'] = 10  # 600 s, 569.5 s of work after startup and refill
    split = workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 1026})
    assert split['projected_sessions'] == 2
    assert split['projected_pipeline_refills'] == 8
    assert split['full_recipe_estimated_seconds'] == pytest.approx(work+2*(30+.5))
    assert split['full_recipe_estimated_seconds']-one['full_recipe_estimated_seconds'] == pytest.approx(30+.5)
    assert split['full_recipe_conservative_projection_seconds'] == pytest.approx(2*30+7182*.2+7*25)
    train['config']['session_minutes'] = .5  # 30 s: no time left after the 30.5 s startup and refill
    with pytest.raises(ValueError, match='collator startup'):
        workflow.projected_cost(train, ranking, {'training_steps_per_epoch': 1026})
