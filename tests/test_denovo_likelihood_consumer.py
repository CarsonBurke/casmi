"""CPU tensors and metadata only: no neural model is loaded or executed."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / 'scripts/v13/score_likelihood_diagnostic.py'
SPEC = importlib.util.spec_from_file_location('_likelihood_consumer_test', PATH)
consumer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(consumer)


def constraint(logits, remaining, atoms, vocab):
    allowed = (atoms[None] <= remaining[:, None]).all(-1)
    allowed[:, vocab.pad] = False
    allowed[:, vocab.bos] = False
    allowed[:, vocab.eos] = (remaining == 0).all(-1)
    return logits.masked_fill(~allowed, -torch.inf)


def test_shifted_formula_masks_and_first_eos_gather_ignore_padded_tail():
    vocab = SimpleNamespace(pad=0, bos=1, eos=2)
    atoms = torch.tensor([[0.], [0.], [0.], [1.], [0.]])
    inputs = torch.tensor([[1, 3, 0], [1, 4, 3]])
    targets = torch.tensor([[3, 2, 0], [4, 3, 2]])
    heavy = torch.tensor([[1.], [1.]])
    logits = torch.zeros(2, 3, 5, dtype=torch.bfloat16)
    # At initial prefix EOS forbidden; after C, C forbidden and EOS available.
    values = consumer.score_logits(torch, logits, inputs, targets, heavy, atoms, [2, 3], vocab, constraint)
    assert values[0] == pytest.approx([-torch.log(torch.tensor(2.)).item()] * 2)
    assert values[1] == pytest.approx([-torch.log(torch.tensor(2.)).item()] * 3)
    assert all(torch.isfinite(torch.tensor(row)).all() for row in values)


def synthetic_query(qid, value):
    sequence = {'input_token_ids': [1, 3], 'target_token_ids': [3, 2], 'active_predictions': 2}
    return {'qid': qid, 'formula': 'CH4', 'heavy': [1], 'sequences': [{'sequence_id': 'target', 'sequence': sequence}],
        'conditions': {a: {'values': [value + i]} for i, a in enumerate(('U', 'A', 'F'))},
        'contexts': {'common': {'payload': {'tokens': [[1, 3, 2]], 'embeddings': [[value]],
            'scores': [value], 'heavy': [[1]]}}}}


def test_cross_identity_arm_batch_keeps_exact_condition_and_common_context_rows():
    queries = {0: synthetic_query(0, 10.), 1: synthetic_query(1, 20.)}
    cases = [{'qid': 1, 'sequence_id': 'target', 'arm': 'F', 'context': 'common'},
             {'qid': 0, 'sequence_id': 'target', 'arm': 'A', 'context': 'common'}]
    inputs, targets, lengths, condition = consumer.assemble_batch(torch, cases, queries, SimpleNamespace(pad=0), 'cpu', lambda _: (4, 16.))
    assert inputs.tolist() == [[1, 3], [1, 3]] and targets.tolist() == [[3, 2], [3, 2]]
    assert lengths == [2, 2]
    assert condition['embedding'].tolist() == [[22.], [11.]]
    assert condition['relative_embeddings'].tolist() == [[[20.]], [[10.]]]
    assert condition['hydrogen'].tolist() == [4, 4]
    empty = [{**c, 'context': 'empty'} for c in cases]
    _, _, _, omitted = consumer.assemble_batch(torch, empty, queries, SimpleNamespace(pad=0), 'cpu', lambda _: (4, 16.))
    assert set(omitted) == {'embedding', 'heavy', 'hydrogen', 'mass'}
    assert torch.equal(condition['embedding'], omitted['embedding'])
    with pytest.raises(ValueError, match='separate batches'):
        consumer.assemble_batch(torch, [cases[0], empty[1]], queries, SimpleNamespace(pad=0), 'cpu', lambda _: (4, 16.))


def test_stable_length_packer_preserves_every_identity_arm_context_once():
    request = {'queries': [synthetic_query(0, 0.), synthetic_query(1, 1.)]}
    request['cases'] = [{'qid': qid, 'sequence_id': 'target', 'arm': arm, 'context': context,
                         'case_id': f'{qid}-{arm}-{context}'}
                        for qid in range(2) for arm in ('U', 'A', 'F') for context in ('common', 'empty')]
    batches = consumer.plan_batches(request, 4)
    assert len(batches) == 4
    assert sorted(c['case_id'] for batch in batches for c in batch) == sorted(c['case_id'] for c in request['cases'])
    assert all(len({c['context'] for c in batch}) == 1 for batch in batches)
    reversed_request = copy.deepcopy(request)
    reversed_request['cases'].reverse()
    assert batches == consumer.plan_batches(reversed_request, 4)
    with pytest.raises(ValueError, match='batch size'):
        consumer.plan_batches(request, 0)


def test_frozen_actual_request_metadata_has_bound_contract_and_complete_packing():
    # Actual saved metadata only; skip if the local immutable packet is unavailable.
    root = PATH.parents[2]
    path = root / 'data/tmp/alignment_likelihood_diagnostic_20261016_v1/request.json'
    if not path.exists():
        pytest.skip('immutable local CPU packet absent')
    request = json.loads(path.read_bytes())
    contract = consumer.load_contract(root, request)
    batches = consumer.plan_batches(request, 64)
    assert len(batches) == 26
    memory_batches = consumer.plan_memory_batches(request, 64)
    assert len(memory_batches) == 4 and sum(len(b) for b in memory_batches) == 144
    assert sum(len(b) for b in batches) == request['coverage']['scored_sequences_required'] == 1650
    lengths = {(q['qid'], s['sequence_id']): s['sequence']['active_predictions'] for q in request['queries'] for s in q['sequences']}
    assert sum(len(b) * max(lengths[c['qid'], c['sequence_id']] for c in b) for b in batches) == 91840
    with pytest.raises(ValueError, match='external model scores absent'):
        contract.readout(request, {}, {})


def test_executor_refuses_unapproved_execution_before_any_model_import(tmp_path):
    args = SimpleNamespace(execution_authorized=False, queued_job_id=0)
    with pytest.raises(ValueError, match='execution authority'):
        consumer.execute(args)


@pytest.mark.parametrize('schema', [1, 2])
def test_mocked_complete_batch_loop_returns_contract_compatible_scores_and_rejects_omissions(schema):
    fixture_path = PATH.parents[2] / 'tests/test_denovo_likelihood_diagnostic.py'
    spec = importlib.util.spec_from_file_location('_likelihood_fixture', fixture_path)
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    if schema == 1:
        request, payload, receipt = fixture_module.fixture()
    else:
        _, request, payload, receipt = fixture_module.control_fixture()
    expected = {row['case_id']: row['token_log_probabilities'] for row in payload['scores']}
    active = {c['case_id']: next(s['sequence']['active_predictions'] for q in request['queries'] if q['qid'] == c['qid'] for s in q['sequences'] if s['sequence_id'] == c['sequence_id']) for c in request['cases']}
    current = []
    def prepare(cases):
        current[:] = cases
        lengths = [active[c['case_id']] for c in cases]
        return torch.zeros(len(cases), max(lengths)), None, lengths, {'heavy': None}
    def forward(inputs, condition, cases):
        return None  # Deliberately no model implementation or model call.
    def score(logits, inputs, targets, heavy, lengths):
        return [expected[c['case_id']][:n] for c, n in zip(current, lengths, strict=True)]
    batches = consumer.plan_batches(request, 64)
    scores, timings = consumer.score_batches(request, batches, prepare, forward, score)
    assert len(scores) == request['coverage']['scored_sequences_required'] and len(timings) == 6
    payload['scores'] = scores
    fixture_module.reseal(payload, receipt)
    result = fixture_module.diagnostic.readout(request, payload, receipt)
    assert result['summary']['all24']['contrasts']['A-U:common']['mean_delta_margin_nats'] == -1.
    if schema == 2:
        assert result['positive_controls_are_competitor_rivals'] is False
        assert result['queries'][0]['positive_controls'][0]['cells']['U:common']['sum_log_probability'] == pytest.approx(-.4)
    with pytest.raises(ValueError, match='exact frozen'):
        consumer.score_batches(request, batches[:-1], prepare, forward, score)
    with pytest.raises(ValueError, match='omitted active'):
        consumer.score_batches(request, batches, prepare, forward, lambda *args: [[] for _ in current])


def test_factorized_encoder_runs_once_per_condition_and_gathers_matching_rows():
    request = {'queries': [synthetic_query(0, 10.), synthetic_query(1, 20.)]}
    request['cases'] = [{'qid': q, 'arm': a, 'context': c, 'sequence_id': s, 'case_id': f'{q}-{a}-{c}-{s}'}
        for q in (0, 1) for a in ('U', 'A', 'F') for c in ('common', 'empty') for s in ('target', 'rival')]
    queries = {q['qid']: q for q in request['queries']}
    calls = []
    def prepare(cases):
        return consumer.assemble_batch(torch, cases, queries, SimpleNamespace(pad=0), 'cpu', lambda _: (4, 16.))
    def encode(condition):
        # Algebraic arithmetic fixture, no neural encoder.
        calls.append(condition['embedding'].shape[0])
        context_offset = 100. if 'relative_tokens' in condition else 0.
        memory = condition['embedding'][:, None, :] + context_offset
        return memory, torch.ones(memory.shape[:2], dtype=torch.bool)
    batches = consumer.plan_memory_batches(request, 4)
    memories, timing = consumer.encode_memories(batches, prepare, encode)
    assert sum(calls) == len(memories) == 12
    assert len(timing) == 4
    repeated = [request['cases'][0], request['cases'][1], request['cases'][-1]]
    memory, mask = consumer.gather_memories(torch, repeated, memories)
    assert memory.flatten().tolist() == [110., 110., 22.]
    assert mask.all()
    with pytest.raises(ValueError, match='more than once'):
        consumer.encode_memories([batches[0], batches[0]], prepare, encode)
