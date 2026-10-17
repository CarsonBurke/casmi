#!/usr/bin/env python3
"""GPU-only consumer for an explicitly authorized frozen likelihood request.

This CLI does not submit jobs. The prepared request grants no execution authority;
--execution-authorized records separate caller authority. Full teacher forcing is
one new scoring method, never a cached-decoder equivalence certificate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import struct
import sys
import tempfile
import time
from pathlib import Path

EXECUTOR_BYTES = Path(__file__).read_bytes()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('changed bound source: ' + str(path))
    return data


def publish(path, value):
    with tempfile.NamedTemporaryFile('w', prefix=path.name + '.partial-', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def load_contract(root, request):
    binding = request['sources']['preparation']['likelihood_diagnostic.py']
    source = checked_bytes(root / binding['path'], binding['sha256'])
    spec = importlib.util.spec_from_file_location('_frozen_likelihood_contract', root / binding['path'])
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(root / binding['path']), 'exec'), module.__dict__)
    module.validate_request(request)
    return module


def verify_sources(root, request):
    sources = request['sources']
    bindings = dict(sources['freshly_verified'])
    bindings.update({v['path']: v['sha256'] for v in sources['preparation'].values()})
    bindings.update({v['path']: v['sha256'] for v in sources.get('parent_preparation', {}).values()})
    for role in ('parent_request', 'truth_spelling_audit'):
        if role in sources:
            bindings[sources[role]['path']] = sources[role]['sha256']
    model = sources['model']
    bindings.update({str(Path(model['runtime_root']) / n): sha for n, sha in model['runtime_sources'].items()})
    for item in (model['checkpoint'], request['vocabulary']['source'], sources['parent_protocol'], sources['parent_complete']):
        bindings[item['path']] = item['sha256']
    for name, expected in bindings.items():
        if file_sha(root / name) != expected:
            raise ValueError('changed inference/request source: ' + name)
    environment = {'python': platform.python_version(), 'packages': {
        name: importlib.metadata.version(name) for name in request['environment']['packages']}}
    if environment != request['environment']:
        raise ValueError('frozen runtime environment differs')
    return len(bindings)


def plan_batches(request, batch_size):
    """One shared decoder; stable length ordering across all identities and arms."""
    if type(batch_size) is not int or not 1 <= batch_size <= 128:
        raise ValueError('batch size must be between1 and128')
    sequences = {(q['qid'], s['sequence_id']): s['sequence'] for q in request['queries'] for s in q['sequences']}
    batches = []
    for context in ('common', 'empty'):
        cases = sorted((c for c in request['cases'] if c['context'] == context),
                       key=lambda c: (sequences[c['qid'], c['sequence_id']]['active_predictions'], c['case_id']))
        batches.extend([cases[i:i + batch_size] for i in range(0, len(cases), batch_size)])
    return batches


def memory_key(case):
    return case['qid'], case['arm'], case['context']


def plan_memory_batches(request, batch_size):
    """Each condition/context is independent of the string prefix in frozen encode."""
    unique = {}
    for case in request['cases']:
        if case['sequence_id'] == 'target':
            unique[memory_key(case)] = case
    ordered = sorted(unique.values(), key=lambda c: (c['context'], c['qid'], c['arm']))
    batches = []
    for context in ('common', 'empty'):
        cases = [c for c in ordered if c['context'] == context]
        batches.extend([cases[i:i + batch_size] for i in range(0, len(cases), batch_size)])
    if set(unique) != {memory_key(c) for c in request['cases']}:
        raise ValueError('every condition/context requires its canonical target representative')
    return batches


def encode_memories(batches, prepare, encode):
    memories, timings = {}, []
    started = time.monotonic()
    for cases in batches:
        _, _, _, condition = prepare(cases)
        memory, mask = encode(condition)
        if memory.shape[0] != len(cases) or mask.shape[0] != len(cases):
            raise ValueError('encoder omitted condition/context rows')
        for i, case in enumerate(cases):
            key = memory_key(case)
            if key in memories:
                raise ValueError('condition/context encoded more than once')
            memories[key] = (memory[i], mask[i])
        timings.append({'memory_keys': [list(memory_key(c)) for c in cases],
                        'cumulative_host_seconds': time.monotonic() - started})
    return memories, timings


def gather_memories(torch, cases, memories):
    return (torch.stack([memories[memory_key(c)][0] for c in cases]),
            torch.stack([memories[memory_key(c)][1] for c in cases]))


def score_logits(torch, logits, inputs, targets, heavy, atoms, lengths, vocab, constrain_logits):
    """Shifted formula masks match frozen forward; padded predictions never score."""
    remaining = heavy[:, None] - atoms[inputs].cumsum(1)
    b, t, v = logits.shape
    constrained = constrain_logits(logits.float().reshape(b * t, v), remaining.reshape(b * t, -1), atoms, vocab)
    target_ids = targets.reshape(-1, 1)
    log_probabilities = constrained.log_softmax(-1)
    selected = log_probabilities.gather(1, target_ids)
    selected_logits = constrained.gather(1, target_ids)
    finite = torch.isfinite(constrained)
    strict_greater = (finite & (constrained > selected_logits)).sum(-1)
    tied_or_greater = (finite & (constrained >= selected_logits)).sum(-1)
    best_gap = log_probabilities.max(-1).values - selected[:, 0]
    # One batched transfer, no per-prefix GPU synchronization. Padding is removed
    # on CPU; rank intervals use exact FP32 equality after formula masking.
    packed = torch.stack((selected[:, 0], strict_greater + 1, tied_or_greater,
                          best_gap, finite.sum(-1), target_ids[:, 0]), -1).reshape(b, t, 6)
    rows = packed.detach().cpu().tolist()
    results = []
    for row, length in zip(rows, lengths, strict=True):
        active = row[:length]
        results.append({'token_log_probabilities': [v[0] for v in active], 'prefix_telemetry': [
            {'prefix_position': i + 1, 'selected_token_id': int(v[5]), 'rank_min': int(v[1]), 'rank_max': int(v[2]),
             'best_minus_selected_log_probability': v[3], 'finite_allowed_vocab': int(v[4])}
            for i, v in enumerate(active)]})
    return results


def validate_prefix_telemetry(values, token_ids):
    if not isinstance(values, list) or len(values) != len(token_ids):
        raise ValueError('telemetry must cover active prefixes only')
    for position, (value, token_id) in enumerate(zip(values, token_ids, strict=True), 1):
        ranks = [value.get(k) for k in ('rank_min', 'rank_max', 'finite_allowed_vocab')]
        gap = value.get('best_minus_selected_log_probability')
        if (value.get('prefix_position') != position or value.get('selected_token_id') != token_id
                or any(type(v) is not int for v in ranks) or not 1 <= ranks[0] <= ranks[1] <= ranks[2]
                or type(gap) not in (float, int) or not math.isfinite(gap) or gap < 0):
            raise ValueError('invalid active prefix rank/tie/gap telemetry')


def assemble_batch(torch, cases, queries, vocab, device, formula_features):
    """Stack exact frozen embeddings/common contexts; empty omits every relative."""
    sequences = [next(s['sequence'] for s in queries[c['qid']]['sequences'] if s['sequence_id'] == c['sequence_id']) for c in cases]
    lengths = [s['active_predictions'] for s in sequences]
    width = max(lengths)
    inputs = torch.tensor([s['input_token_ids'] + [vocab.pad] * (width - n) for s, n in zip(sequences, lengths, strict=True)], device=device)
    targets = torch.tensor([s['target_token_ids'] + [vocab.pad] * (width - n) for s, n in zip(sequences, lengths, strict=True)], device=device)
    rows = [queries[c['qid']] for c in cases]
    features = [formula_features(q['formula']) for q in rows]
    condition = {'embedding': torch.tensor([q['conditions'][c['arm']]['values'] for q, c in zip(rows, cases, strict=True)], dtype=torch.float32, device=device),
        'heavy': torch.tensor([q['heavy'] for q in rows], dtype=torch.float32, device=device),
        'hydrogen': torch.tensor([h for h, _ in features], device=device),
        'mass': torch.tensor([m for _, m in features], device=device)}
    if any(c['context'] != cases[0]['context'] for c in cases):
        raise ValueError('common and omitted relative contexts require separate batches')
    if cases[0]['context'] == 'common':
        contexts = [q['contexts']['common']['payload'] for q in rows]
        for name, field, dtype in (('relative_tokens', 'tokens', torch.long), ('relative_embeddings', 'embeddings', torch.float32),
                                   ('relative_scores', 'scores', torch.float32), ('relative_heavy', 'heavy', torch.float32)):
            condition[name] = torch.tensor([c[field] for c in contexts], dtype=dtype, device=device)
    return inputs, targets, lengths, condition


def score_batches(request, batches, prepare, forward, score):
    """Complete-grid orchestration seam; numerical operations supplied explicitly."""
    scores, timings = [], []
    token_ids = {(q['qid'], s['sequence_id']): s['sequence']['target_token_ids'] for q in request['queries'] for s in q['sequences']}
    started = time.monotonic()
    for cases in batches:
        inputs, targets, lengths, condition = prepare(cases)
        logits = forward(inputs, condition, cases)
        values = score(logits, inputs, targets, condition['heavy'], lengths)
        if len(values) != len(cases):
            raise ValueError('scorer omitted batch cases')
        for case, value, length in zip(cases, values, lengths, strict=True):
            active = value['token_log_probabilities']
            if len(active) != length:
                raise ValueError('scorer omitted active sequence predictions')
            row = {**case, 'token_log_probabilities': active + [None] * (request['max_len'] - 1 - length)}
            if 'prefix_telemetry' in value:
                validate_prefix_telemetry(value['prefix_telemetry'], token_ids[case['qid'], case['sequence_id']])
                row['prefix_telemetry'] = value['prefix_telemetry']
            scores.append(row)
        timings.append({'case_ids': [c['case_id'] for c in cases], 'padded_predictions': int(inputs.numel()),
                        'cumulative_host_seconds': time.monotonic() - started})
    if sorted(c['case_id'] for c in scores) != sorted(c['case_id'] for c in request['cases']):
        raise ValueError('scorer must complete the exact frozen identity/arm/context grid')
    return scores, timings


def validate_lineage(root, request, contract):
    sources, model = request['sources'], request['sources']['model']
    parent = json.loads(checked_bytes(root / sources['parent_protocol']['path'], sources['parent_protocol']['sha256']))
    if (parent['inputs']['generator_checkpoint'] != model['checkpoint']
            or parent['inputs']['corpus_vocab'] != request['vocabulary']['source']
            or parent['config']['runtime_root'] != model['runtime_root']
            or parent['runtime_sources'] != model['runtime_sources'] or parent['environment'] != request['environment']
            or contract.digest(model['runtime_sources']) != model['runtime_sources_sha256']):
        raise ValueError('request checkpoint/vocabulary/runtime differs from bound production parent')
    cfg = parent['production_contract']['generator_config']
    vocab = request['vocabulary']
    actual_vocab = json.loads(checked_bytes(root / vocab['source']['path'], vocab['source']['sha256']))
    if (actual_vocab['tokens'] != vocab['tokens'] or cfg['vocab'] != len(vocab['tokens']) or cfg['pad'] != vocab['pad']
            or request['max_len'] > cfg['max_len']):
        raise ValueError('bound generator vocabulary/position capacity differs')
    common_shapes = set()
    for query in request['queries']:
        for ref in query['conditions'].values():
            values = ref['values']
            if (len(values) != cfg['d_embed'] or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
                    or contract.digest({k: v for k, v in ref.items() if k != 'sha256'}) != ref['sha256']
                    or hashlib.sha256(struct.pack('<' + 'f' * len(values), *values)).hexdigest() != ref['value_bytes_sha256']):
                raise ValueError('bound condition vector/digest differs')
        for ref in query['contexts'].values():
            if contract.digest(ref['payload']) != ref['sha256']:
                raise ValueError('bound context payload differs')
        empty = query['contexts']['empty']['payload']
        if any(name not in empty or empty[name] is not None for name in
               ('relative_tokens', 'relative_embeddings', 'relative_scores', 'relative_heavy')):
            raise ValueError('empty context must explicitly omit all relative arguments')
        context = query['contexts']['common']['payload']
        count = len(context['tokens'])
        widths = {len(row) for row in context['tokens']}
        if not count or len(widths) != 1:
            raise ValueError('common contexts must be nonempty rectangular token arrays')
        common_shapes.add((count, next(iter(widths))))
        if (any(type(v) not in (float, int) or not math.isfinite(v) for row in context['embeddings'] for v in row)
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in context['scores'])
                or any(type(v) is not int or v < 0 for row in context['heavy'] for v in row)):
            raise ValueError('common context requires finite numeric vectors/scores and nonnegative integer heavy atoms')
        if (context['qid'] != query['qid'] or context['metric_key'] != query['metric_key'] or count > cfg['relatives']
                or any(len(context[k]) != count for k in ('embeddings', 'scores', 'heavy'))
                or any(len(row) > cfg['rel_len'] or any(type(t) is not int or not 0 <= t < cfg['vocab'] for t in row) for row in context['tokens'])
                or any(len(row) != cfg['d_embed'] for row in context['embeddings'])
                or any(len(row) != len(query['heavy']) for row in context['heavy'])):
            raise ValueError('bound common context exceeds generator shape/identity contract')
    if len(common_shapes) != 1:
        raise ValueError('common context shapes must match across cross-query batches')
    return cfg


def preflight_inputs(args):
    """Pure stdlib/hash validation. Never import numerical or neural libraries."""
    if not sys.dont_write_bytecode:
        raise ValueError('python -B required')
    if hashlib.sha256(EXECUTOR_BYTES).hexdigest() != args.executor_sha256:
        raise ValueError('executor source differs from reviewed frozen source')
    request = json.loads(checked_bytes(args.request, args.request_sha256))
    root = args.source_root
    contract = load_contract(root, request)
    runtime = root / request['sources']['model']['runtime_root']
    protected = (args.request.parent, runtime, (root / request['sources']['parent_protocol']['path']).parent)
    if args.out.exists() or any(args.out.is_relative_to(folder) for folder in protected):
        raise ValueError('fresh output outside frozen request/runtime required')
    source_count = verify_sources(root, request)
    cfg = validate_lineage(root, request, contract)
    batches = plan_batches(request, args.batch_size)
    lengths = {(q['qid'], s['sequence_id']): s['sequence']['active_predictions'] for q in request['queries'] for s in q['sequences']}
    report = {'status': 'ready_unexecuted_sources_verified', 'model_calls': 0,
        'future_model_execution_authorized': False, 'request_sha256': request['request_sha256'],
        'request_file_sha256': args.request_sha256, 'executor_sha256': args.executor_sha256,
        'verified_source_files': source_count, 'generator_config': cfg, 'coverage': request['coverage'],
        'batch_size': args.batch_size, 'method': args.method, 'decode_batches': len(batches),
        'encoder_batches': len(plan_memory_batches(request, args.batch_size)) if args.method == 'factorized_teacher_forced' else 0,
        'padded_decode_positions': sum(len(b) * max(lengths[c['qid'], c['sequence_id']] for c in b) for b in batches),
        'unresolved_runtime': ['native BF16 CUDA availability', 'compiled encode/decode admission', 'GPU memory and timing',
                               'factorized/full-forward and cached numerical equivalence'],
        'authority_scope': 'request and preflight do not authorize model execution; queued_job_id is caller metadata, not scheduler attestation'}
    return request, contract, runtime, cfg, report


def preflight(args):
    if any(n in sys.modules for n in ('torch', 'tensorflow', 'jax')):
        raise ValueError('pure preflight requires a fresh process without neural imports')
    report = preflight_inputs(args)[-1]
    if any(n in sys.modules for n in ('torch', 'tensorflow', 'jax')):
        raise ValueError('pure preflight imported a neural library')
    report['neural_libraries_imported'] = []
    return report


def execute(args):
    if not args.execution_authorized or type(args.queued_job_id) is not int or args.queued_job_id <= 0:
        raise ValueError('separate explicit execution authority and queued job metadata required')
    request, contract, runtime, generator_config, _ = preflight_inputs(args)
    root = args.source_root
    if any(n == 'casmi' or n.startswith('casmi.') for n in sys.modules):
        raise ValueError('run fresh interpreter before importing frozen numerical modules')
    sys.path.insert(0, str(runtime / 'src'))
    import torch

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.sample import constrain_logits

    verify_loaded_modules(runtime, request['sources']['model']['runtime_sources'])
    initialize_cuda()  # Native BF16 CUDA only; no CPU model path exists.
    model, vocab, _ = load_generator(root / request['sources']['model']['checkpoint']['path'],
                                    (root / request['vocabulary']['source']['path']).parent)
    if vars(model.config) != generator_config:
        raise ValueError('loaded checkpoint generator configuration differs from bound production parent')
    if list(vocab.tokens) != request['vocabulary']['tokens'] or vocab.atoms().astype(int).tolist() != request['vocabulary']['atoms']:
        raise ValueError('loaded vocabulary/atom policy differs from frozen request')
    # Fullgraph errors propagate; there is no eager or CPU fallback. Dynamic shapes
    # cover batch/length variation; common/empty remain separate encode branches.
    torch._dynamo.config.suppress_errors = False
    compile_options = {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'}
    if args.method == 'factorized_teacher_forced':
        compiled_encode = torch.compile(model.encode, **compile_options)
        compiled_decode = torch.compile(model.decode, **compile_options)
    else:
        compiled_model = torch.compile(model, **compile_options)
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    queries = {q['qid']: q for q in request['queries']}
    batches = plan_batches(request, args.batch_size)
    def formula_features(formula):
        counts = parse_formula(formula)
        return counts.get('H', 0), formula_mass(counts)
    started = time.monotonic()
    def prepare(cases):
        return assemble_batch(torch, cases, queries, vocab, 'cuda', formula_features)
    memories, encoding = {}, []
    def encode(condition):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return compiled_encode(**condition)
    def forward(inputs, condition, cases):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if args.method == 'factorized_teacher_forced':
                memory, mask = gather_memories(torch, cases, memories)
                remaining = condition['heavy'][:, None] - atoms[inputs].cumsum(1)
                return compiled_decode(inputs, remaining, memory, mask)
            return compiled_model(tokens=inputs, token_atoms=atoms, **condition)
    def score(logits, inputs, targets, heavy, lengths):
        return score_logits(torch, logits, inputs, targets, heavy, atoms, lengths, vocab, constrain_logits)
    with torch.inference_mode():
        if args.method == 'factorized_teacher_forced':
            memories, encoding = encode_memories(plan_memory_batches(request, args.batch_size), prepare, encode)
        scores, timings = score_batches(request, batches, prepare, forward, score)
    verify_sources(root, request)
    verify_loaded_modules(runtime, request['sources']['model']['runtime_sources'])
    checked_bytes(args.request, args.request_sha256)
    if Path(__file__).read_bytes() != EXECUTOR_BYTES:
        raise ValueError('executor changed during execution')
    args.out.mkdir(parents=True, exist_ok=False)
    source_path = args.out / 'score_likelihood_diagnostic.py'
    source_path.write_bytes(EXECUTOR_BYTES)
    receipt = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'checkpoint_sha256': request['sources']['model']['checkpoint']['sha256'],
        'runtime_sources_sha256': request['sources']['model']['runtime_sources_sha256'], 'environment': request['environment'],
        'executor_sources': {'consumer': {'path': source_path.relative_to(root).as_posix(), 'sha256': args.executor_sha256}},
        'queued_job_id': args.queued_job_id, 'scores_sha256': contract.digest(scores), 'batch_size': args.batch_size,
        'precision': 'native CUDA BF16 autocast; constrained FP32 log_softmax; full teacher-forced forward',
        'compilation': {'backend': 'inductor', 'mode': 'default', 'fullgraph': True, 'dynamic': True,
                        'suppress_errors': False, 'fallback': 'forbidden'},
        'scoring_implementation': args.method,
        'arm_evidence': {'U': 'normalized measured embedding',
            'A': 'normalize(measured + offset(measured, formula))',
            'F': 'correction input=formula; output=normalize(measured + offset(formula)); retains measured evidence',
            'source': {'path': str(Path(request['sources']['model']['runtime_root']) / 'src/casmi/denovo/alignment.py'),
                       'sha256': request['sources']['model']['runtime_sources']['src/casmi/denovo/alignment.py']}},
        'prefix_telemetry_scope': 'local teacher-forced prefix ranks/ties and probability gaps among finite formula-allowed tokens; no beam survival, global identity reach or search-failure proof',
        'factorization': 'Generator.forward algebraic decomposition: encode(condition) once per qid/arm/context; decode(tokens,heavy-atoms[tokens].cumsum,memory,mask)',
        'full_forward_numerical_equivalence': 'UNPROVEN', 'encoder_batches': encoding,
        'unique_memories': len(memories), 'batches': timings, 'cached_decode_score_equivalence': 'UNPROVEN',
        'execution_authority': 'separate explicit caller authorization; request itself remains unauthorized',
        'elapsed_seconds': time.monotonic() - started}
    payload = {'status': 'complete_teacher_forced_scores', 'request_sha256': request['request_sha256'],
        'normalization': contract.NORMALIZATION, 'scoring_api': contract.SCORING_API,
        'execution_receipt_sha256': contract.digest(receipt), 'scores': scores}
    result = contract.readout(request, payload, receipt)
    result['prefix_telemetry_scope'] = receipt['prefix_telemetry_scope']
    result['arm_evidence'] = receipt['arm_evidence']
    result['canonical_target_spelling_observed'] = {a: sum(q['canonical_target_spelling_observed'][a] for q in request['queries']) for a in ('U', 'A', 'F')}
    result['canonical_spelling_scope'] = 'canonical target absence is not metric truth absence; alternate truth-equivalent strings were emitted; conditional string-panel diagnosis only'
    # One atomic bundle preserves all completed scores/receipt/readout even if a
    # later convenience-file publication is interrupted. Never repeat model work
    # merely to reconstruct those files from the validated bundle.
    publish(args.out / 'scored_bundle.json', {'payload': payload, 'execution_receipt': receipt, 'readout': result})
    publish(args.out / 'scores.json', payload)
    publish(args.out / 'execution_receipt.json', receipt)
    publish(args.out / 'readout.json', result)
    return {'status': result['status'], 'scored_sequences': len(scores), 'batches': len(batches),
            'cached_decode_score_equivalence': 'UNPROVEN'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--request-sha256', required=True)
    p.add_argument('--executor-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--queued-job-id', type=int)
    p.add_argument('--preflight', action='store_true', help='pure source/config validation; no neural imports or execution')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--method', choices=('factorized_teacher_forced', 'full_teacher_forced'), default='factorized_teacher_forced')
    p.add_argument('--execution-authorized', action='store_true')
    args = p.parse_args()
    args.source_root, args.request, args.out = args.source_root.resolve(), args.request.resolve(), args.out.resolve()
    args.out.relative_to(args.source_root)
    print(json.dumps(preflight(args) if args.preflight else execute(args), indent=2))


if __name__ == '__main__':
    main()
