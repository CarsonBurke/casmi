import pytest
import torch

from casmi.inverse.acquisitions import AcquisitionConfig, AcquisitionReadout, shared_initialization

_CUDA_CHECKS = set()


@pytest.fixture(scope='module', autouse=True)
def record_cuda_source_proof(request):
    # Module scope: the proof binds the sources (all of src/casmi among them) across this module's CUDA checks.
    # Session-scoped, its window was the whole suite, so any edit in the tree during a full run failed it.
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script = root / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_source_proof', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    before = workflow.source_binding()
    yield
    expected = {f'{phase}-{arm}' for phase in ('gradient', 'capture') for arm in ('set', 'independent', 'scalar')}
    if request.session.testsfailed == 0 and expected | {'spectrum-tail'} == _CUDA_CHECKS:
        assert before == workflow.source_binding(), 'executing source changed during CUDA correctness validation'
        path = root / 'data/inverse_architecture/acquisition_cuda_tests.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps({'source_files': before, 'passed_cuda_checks': sorted(_CUDA_CHECKS)}, indent=2))
        temporary.replace(path)


@pytest.mark.parametrize('arm', ['set', 'independent', 'scalar'])
@pytest.mark.skipif(not torch.cuda.is_available(), reason='queue CUDA correctness through mlq')
def test_permutation_padding_empty_and_gradients(arm):
    torch.manual_seed(37)
    model = AcquisitionReadout(AcquisitionConfig(input_dim=11, width=16, heads=4), arm).cuda()
    x = torch.randn(3, 5, 11, requires_grad=True, device='cuda')
    mask = torch.tensor([[True, True, False, False, False], [True] * 5, [False] * 5], device='cuda')
    order = torch.tensor([4, 1, 3, 0, 2], device='cuda')
    polluted = x.detach().clone()
    polluted[~mask] = torch.nan
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = model(x, mask)
        torch.testing.assert_close(y, model(x[:, order], mask[:, order]), atol=0.02, rtol=0.02)
        torch.testing.assert_close(y, model(polluted, mask))
    assert y[2] == 0
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[mask].abs().sum() > 0
    assert x.grad[~mask].count_nonzero() == 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    _CUDA_CHECKS.add(f'gradient-{arm}')


def test_like_input_control_shared_projection_and_parameter_budget():
    cfg = AcquisitionConfig(280)
    models = {arm: AcquisitionReadout(cfg, arm) for arm in ('set', 'independent')}
    shared_initialization(models)
    torch.testing.assert_close(models['set'].input.weight, models['independent'].input.weight)
    counts = [sum(p.numel() for p in m.parameters()) for m in models.values()]
    assert max(counts) / min(counts) < 1.1


def test_evidence_identity_audit_rejects_upstream_and_split_leakage(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    import numpy as np

    evidence = tmp_path / 'evidence'
    evidence.mkdir()
    arrays = {'features': np.ones((6, 2, 5), np.float32), 'valid': np.ones((6, 2), bool),
              'qid': np.array(['a', 'a', 'b', 'b', 'c', 'c']),
              'candidate_key': np.array(['A', 'X', 'B', 'Y', 'C', 'Z']),
              'truth_key': np.array(['A', 'A', 'B', 'B', 'C', 'C']),
              'split': np.array(['train', 'train', 'development', 'development', 'outer', 'outer']),
              'cell': np.array(['np_C2'] * 6)}
    for field, values in arrays.items():
        np.save(evidence / f'{field}.npy', values)
    train_file, heldout_file = tmp_path / 'baseline_train.json', tmp_path / 'baseline_heldout.json'
    train_file.write_text(json.dumps(['A']))
    heldout_file.write_text(json.dumps(['B', 'C']))
    manifest = {'feature_names': ['inv', 'xe', 'joint', 's0', 's1'], 'metric_equivalence': 'test',
                'clean_dependencies': True, 'checkpoint_sha256': 'bound', 'source_sha256': 'bound',
                'candidate_sha256': 'bound', 'protocol_sha256': 'bound',
                'baseline_training_keys': train_file.name, 'baseline_heldout_keys': heldout_file.name,
                'baseline_training_keys_sha256': workflow.sha256(train_file),
                'baseline_heldout_keys_sha256': workflow.sha256(heldout_file),
                'evidence_sha256': workflow.sha256(evidence)}
    manifest_file = tmp_path / 'manifest.json'
    manifest_file.write_text(json.dumps(manifest))
    _, groups, _ = workflow.load_evidence(evidence, manifest_file)
    assert len(groups) == 3
    manifest['clean_dependencies'] = False
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='nested clean'):
        workflow.load_evidence(evidence, manifest_file)
    manifest['clean_dependencies'] = True
    train_file.write_text(json.dumps(['A', 'C']))
    manifest['baseline_training_keys_sha256'] = workflow.sha256(train_file)
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='held-out metric-equivalence'):
        workflow.load_evidence(evidence, manifest_file)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='queue CUDA validation through mlq')
@pytest.mark.parametrize('arm', ['set', 'independent', 'scalar'])
def test_cuda_bf16_compiled_captured_parity(arm):
    model = AcquisitionReadout(AcquisitionConfig(280), arm).cuda().eval()
    x = torch.randn(512, 8, 280, device='cuda')
    valid = torch.ones(512, 8, device='cuda', dtype=torch.bool)
    valid[:32, 4:] = False
    valid[-1] = False
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        expected = model(x, valid)
        observed = compiled(x, valid)
        torch.testing.assert_close(expected, observed, atol=0.02, rtol=0.02)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compiled(x, valid)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = compiled(x, valid)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, observed, atol=0.02, rtol=0.02)
    _CUDA_CHECKS.add(f'capture-{arm}')


def test_packed_candidate_evidence_materializes_only_requested_batch(tmp_path):
    import importlib.util
    from pathlib import Path

    import numpy as np

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_packed_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    arrays = {'offsets': np.array([0, 2, 3, 6], np.int64),
              'scores': np.arange(18, dtype=np.float32).reshape(6, 3),
              'states': np.arange(24, dtype=np.float16).reshape(6, 4),
              'metadata': np.arange(12, dtype=np.float32).reshape(6, 2)}
    for key, value in arrays.items():
        np.save(tmp_path / f'{key}.npy', value)
    packed = workflow.PackedFeatures(tmp_path)
    valid = workflow.PackedValid(packed)
    rows = np.array([[2, 0], [1, 2]])
    result = packed[rows]
    assert result.shape == (2, 2, 3, 9)
    np.testing.assert_array_equal(result[0, 0, :, :3], arrays['scores'][3:6])
    np.testing.assert_array_equal(result[0, 1, :2, 3:7], arrays['states'][:2])
    assert not result[~valid[rows]].any()
    np.testing.assert_array_equal(valid[1], [True, False, False])


def test_ranking_scores_all_equivalents_then_deduplicates_and_counts_empty_queries():
    import importlib.util
    from pathlib import Path

    import numpy as np

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_metric_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    keys = np.array(['decoy', 'truth', 'decoy', 'truth'])
    scores = np.array([9., 1., 8., 7.])
    groups = [('a', np.arange(4), 'outer', 'npC2', np.array([False, True, False, True])),
              ('b', np.empty(0, np.int64), 'outer', 'npC2', np.empty(0, bool))]
    value, records, _ = workflow.metrics(scores, groups, {'npC2': 1}, keys)
    assert records[0]['rank'] == 2  # highest-scoring truth alternative beats lower stored truth row
    assert records[1]['rank'] is None
    assert value == .25
    # Equal logits retain frozen incoming order rather than selecting lexical metric keys.
    _, tied, _ = workflow.metrics(np.ones(4), groups[:1], {'npC2': 1}, keys)
    assert tied[0]['rank'] == 2
    invalid_keys = np.array(['None', 'truth', 'null', ''])
    _, filtered, _ = workflow.metrics(scores, groups[:1], {'npC2': 1}, invalid_keys)
    assert filtered[0]['rank'] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='queue spectrum encoding parity through mlq')
@torch.no_grad()
def test_captured_spectrum_tail_padding_preserves_real_states():
    import numpy as np

    from casmi.inverse.model import InverseConfig, InverseModel
    from casmi.inverse.score import encode_query_spectra, joint_functions

    class Spectra:
        precursor_mz = np.array([200., 350., 200.])
        adduct_id = np.array([0, 0, 0])
        domain_id = np.array([0, 0, 0])
        lib_id = np.array([0, 0, 0])
        ce = np.array([[10., np.nan], [20., 40.], [np.nan, np.nan]], np.float32)
        mz = np.array([25., 50., 100., 150., 125., 200., 250., 80.])
        intensity = np.array([1., 4., 2., 8., 1., 10., 1., 3.], np.float32)
        peak_off = np.array([0, 4, 7, 8])
        def peaks(self, i):
            span = slice(self.peak_off[i], self.peak_off[i + 1])
            return self.mz[span], self.intensity[span]

    cfg = InverseConfig(mol_tower='graph', d_model=32, n_layers=1, n_heads=4, d_embed=16,
                        graph_d=16, graph_layers=1, graph_heads=4, cross_layers=1,
                        cross_heads=4, cross_peaks=3, mol_hidden=32, n_fourier=8,
                        fragment_cuts=0, dropout=0.)
    model = InverseModel(cfg).cuda().eval()
    store = Spectra()
    ids = np.array([0, 1, 2])
    _, _, encoder = joint_functions(model, torch.bfloat16, False, True)
    expected = encode_query_spectra(model, store, ids, 8, 'cuda', chunk=2)
    observed = encode_query_spectra(model, store, ids, 8, 'cuda', chunk=2, encoder=encoder)
    for x, y in zip(expected[:3], observed[:3], strict=True):
        torch.testing.assert_close(x, y, atol=0.02, rtol=0.02)
    for x, y in zip(expected[3], observed[3], strict=True):
        np.testing.assert_array_equal(x, y)
    assert joint_functions(model, torch.bfloat16, False, True)[2] is encoder
    _CUDA_CHECKS.add('spectrum-tail')


def test_extraction_chunking_preserves_whole_queries_and_both_live_state_budgets():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_chunk_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    queries = [(0, 4), (1, 4), (2, 124), (3, 2), (4, 8), (5, 10)]
    counts = {0: 32, 1: 32, 2: 500, 3: 500, 4: 32, 5: 0}
    chunks = workflow.extraction_chunks(queries, counts, max_spectra=128, max_candidates=600)
    assert [q for chunk in chunks for q in chunk] == [0, 1, 2, 3, 4]
    acquisitions = dict(queries)
    for chunk in chunks:
        assert sum(acquisitions[q] for q in chunk) <= 128
        assert sum(counts[q] for q in chunk) <= 600
    with pytest.raises(ValueError, match='exceeds declared'):
        workflow.extraction_chunks(queries, counts, max_spectra=64)


def test_population_concat_normalizes_unsigned_heldout_qids_without_changing_candidates():
    import importlib.util
    from pathlib import Path

    import polars as pl

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_population_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    train = pl.DataFrame({'qid': [1_000_000], 'metric_key': ['train'], 'smiles': ['C']},
                         schema_overrides={'qid': pl.Int64})
    heldout = pl.DataFrame({'qid': [7, 7, 2**32 - 1], 'metric_key': ['z', 'a', 'last'],
                           'smiles': ['CC', 'CCC', 'CCCC']}, schema_overrides={'qid': pl.UInt32})
    candidates = workflow.concat_population_tables([train, heldout])
    assert candidates.schema == train.schema
    assert candidates.rows() == [(7, 'z', 'CC'), (7, 'a', 'CCC'),
                                  (1_000_000, 'train', 'C'), (2**32 - 1, 'last', 'CCCC')]
    assert train['qid'].dtype == pl.Int64
    assert heldout['qid'].dtype == pl.UInt32


def test_chunk_acquisition_lookup_and_cached_metadata_preserve_slots_and_missing_ce():
    import importlib.util
    from pathlib import Path

    import numpy as np
    import polars as pl

    script = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_lookup_workflow', script)
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    queries = pl.DataFrame({'qid': [7, 8], 'spectra': [[3, 1], [1, 4]]})
    lookup = workflow.ChunkAcquisitionLookup(queries, 5)
    np.testing.assert_array_equal(lookup.slots(np.array([8, 7, 7, 8]), np.array([1, 1, 3, 4])), [0, 1, 0, 1])
    with pytest.raises(ValueError, match='outside'):
        lookup.slots(np.array([7]), np.array([4]))
    class Store:
        ce = np.array([[1., 2.], [np.nan, np.nan], [2., 5.], [10., np.nan], [20., 40.]])
        precursor_mz = np.arange(5) * 100.
        adduct_id = np.array([0, 1, 0, 0, 1])
        domain_id = np.array([0, 0, 0, 1, 1])
    metadata = workflow.acquisition_metadata(Store(), lookup.spectra, 2, 2)
    assert metadata.dtype == np.float32
    np.testing.assert_allclose(metadata[:, :5], [[.1, 0, 0, 0, 0], [.3, 1, .1, 0, 1], [.4, 1, .3, .2, 2]])
    assert np.isfinite(metadata).all()
    np.testing.assert_array_equal(metadata[:, 5:], [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]])
