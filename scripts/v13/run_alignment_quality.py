#!/usr/bin/env python3
"""Complete all436 paired U/A/F development decoding at a declared fast budget.

Prepare freezes the protocol and this runner. Execute only the frozen copy through
mlq, after the source-bound production correctness certificate. Sessions checkpoint
immutable per-arm/query shards; no B1 or population rollout is implicit.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ARMS = ('U', 'A', 'F')
BUDGET = {'draws': 128, 'sample_batch': 128, 'beam_width': 32,
          'retained': 128, 'temperature': 1.0, 'max_len': 162, 'relative_count': 4}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', prefix=path.name + '.partial-', dir=path.parent, delete=False) as f:
        partial = Path(f.name)
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.link(partial, path)
    partial.unlink()


def bind(path, root):
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'sha256': digest(path)}


def verify_bindings(root, bindings):
    for item in bindings.values():
        if bind(root / item['path'], root) != item:
            raise ValueError('changed frozen input: ' + item['path'])


def runtime(args):
    if not sys.dont_write_bytecode:
        raise RuntimeError('invoke frozen runtime with python -B to prevent bytecode writes')
    packet = read(args.packet)
    for name, expected in packet['runtime_sources'].items():
        if digest(args.runtime_root / name) != expected:
            raise ValueError('changed frozen runtime: ' + name)
    # No mutable main CASMI module has been imported before this binding.
    sys.path.insert(0, str(args.runtime_root / 'src'))
    return packet


def production_sources(packet):
    production = packet['_production_contract']
    bindings = list(production['source_roles'].values()) + [production[k] for k in
        ('arrays_manifest', 'generator_checkpoint', 'corpus_vocab')] + list(production['parents'].values())
    return {b['path']: b['sha256'] for b in bindings}


def verify_production_sources(args, packet):
    from casmi.denovo.alignment_selection import verify_sources
    verify_sources(args.source_root, production_sources(packet))


def load_inputs(args):
    from casmi.denovo.alignment_certify import load_production_export
    from casmi.denovo.alignment_context import validate_production_evidence
    from casmi.denovo.alignment_packet import verify_training_packet
    from casmi.denovo.alignment_selection import verify_sources

    packet = verify_training_packet(args.packet, digest(args.packet), args.source_root, args.runtime_root)
    verify_production_sources(args, packet)
    receipt, conditions, context, _ = load_production_export(args.production_receipt,
        expected_sha256=digest(args.production_receipt), packet_sha256=digest(args.packet),
        packet=packet, source_root=args.source_root)
    evidence = read(args.correctness)
    validate_production_evidence(evidence, packet_sha256=digest(args.packet),
        context_sha256=receipt['common_context_sha256'], selection_sha256=packet['_selection_contract'].sha256,
        relative_count=4, max_len=162)
    if (evidence['production_receipt_sha256'] != digest(args.production_receipt) or
            evidence['runtime_sources'] != packet['runtime_sources'] or
            evidence['production_contract'] != packet['production_contract']):
        raise ValueError('correctness source/condition export binding differs')
    for arm, cell in evidence['arms'].items():
        verify_sources(args.correctness.parent / arm,
                       {name + '.parquet': sha for name, sha in cell['outputs'].items()})
    return packet, receipt, conditions, context


def population(args, packet):
    import polars as pl

    contract = packet['_selection_contract']
    validation = pl.read_parquet(args.source_root / packet['data_files']['validation']['path'])
    eval_path = args.source_root / 'data/splits/queries.parquet'
    eval_keys = set(pl.read_parquet(eval_path, columns=['key'])['key'])
    if any(r['metric_key'] in eval_keys for r in contract.gate):
        raise ValueError('development/evaluation identity overlap requires an explicit revised protocol')
    rows = [{**r, 'formula': validation['formula'][r['validation_row']],
             'source_libraries': validation['libs'][r['validation_row']].to_list()} for r in contract.gate]
    if len(rows) != 436 or sum(bool(r['eligible_acquisition_count']) for r in rows) != 428:
        raise ValueError('exact436 gate including8 unsupported required')
    return rows


def prepare(args):
    packet, _, _, _ = load_inputs(args)
    rows = population(args, packet)
    eval_path = args.source_root / 'data/splits/queries.parquet'
    inputs = {name: bind(getattr(args, name), args.source_root)
              for name in ('packet', 'production_receipt', 'correctness')}
    inputs['evaluation_identities'] = bind(eval_path, args.source_root)
    recipe = {'version': 1, 'scope': 'complete development budget128/beam32; no outer or production512 claim',
        'arms': list(ARMS), 'budget': BUDGET, 'inputs': inputs,
        'runner_sha256': digest(__file__), 'runtime_sources': packet['runtime_sources'],
        'production_inputs': production_sources(packet),
        'population': rows, 'population_sha256': canonical(rows),
        'aggregation': 'source-bound first3 normalized adapted acquisition mean; identical frozen U relatives',
        'checkpoint_selection': 'already completed12epochs A/F; calibration EMA minimum; no decoded checkpoint selection',
        'statistics': {'primary': ['A-U truth reach retained128', 'A-F truth reach retained128'],
            'interval': 'paired molecule bootstrap stratified e180-containing/other; central95%;10000replicates',
            'report': ['all436 including unsupported misses', 'supported428 diagnostic',
                       'paired rescues/losses and metric identities', 'e180-containing/other cells',
                       'source-library cells (overlapping)', 'valid unique metric identities and measured cost'],
            'np_pub_cells': 'unavailable: no development identities intersect declared evaluation np/pub/e180 pools'},
        'predictions': {'A_over_U_reach_ratio': [1.5, 2.0], 'A_over_F_reach_ratio': [1.15, 1.4],
            'basis': 'subjective planning expectation from large latent repair; not calibrated interval, linear conversion, historical83 comparison or measured decoding',
            'timing_minutes': [20, 50], 'timing_basis': 'unmeasured extrapolation; shared once-loaded decoder,128vs4096draws'},
        'decision': 'complete all436 arms; assess spectrum-specific A-F and A-U, not a new architecture selection. Positive development evidence motivates separately designed production-budget/outer evaluation; no adoption or B1 continuation.',
        'historical83_comparison': 'prohibited headline: acquisition aggregation, population and decoding budget differ'}
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / 'source' / Path(__file__).name
    source.parent.mkdir(exist_ok=True)
    if source.exists():
        if digest(source) != recipe['runner_sha256']:
            raise ValueError('frozen runner already exists with different bytes')
    else:
        with source.open('xb') as f:
            f.write(Path(__file__).read_bytes())
    atomic_json(args.out / 'protocol.json', recipe)
    return {'status': 'prepared_no_models_executed', 'protocol_sha256': digest(args.out / 'protocol.json'),
            'frozen_runner': str(source), 'population': len(rows), 'budget': BUDGET}


def shard_folder(out, qid, arm):
    return out / 'shards' / f'{qid:06d}' / arm


def verify_shard(folder, binding_sha):
    marker = folder / 'complete.json'
    if not marker.exists():
        if folder.exists():
            raise ValueError('unpublished partial shard preserved: ' + str(folder))
        return None
    manifest = read(marker)
    if manifest['binding_sha256'] != binding_sha:
        raise ValueError('shard belongs to different protocol')
    for name, expected in manifest['outputs'].items():
        if digest(folder / name) != expected:
            raise ValueError('shard output changed')
    return read(folder / 'readout.json')


def publish_shard(folder, binding_sha, readout, raw=None, products=None):
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=folder.name + '.partial-', dir=folder.parent))
    # No exception cleanup: preserve any interrupted scientific outputs for audit.
    (staging / 'readout.json').write_text(json.dumps(readout, sort_keys=True) + '\n')
    if raw is not None:
        raw.write_parquet(staging / 'raw.parquet')
        products.write_parquet(staging / 'products.parquet')
    manifest = {'binding_sha256': binding_sha,
                'outputs': {p.name: digest(p) for p in staging.iterdir()}}
    atomic_json(staging / 'complete.json', manifest)
    if folder.exists():
        raise ValueError('immutable shard destination appeared')
    staging.rename(folder)


def aggregate(recipe, outcomes):
    import numpy as np

    rows = recipe['population']
    for row in rows:
        for arm in ARMS:
            value = outcomes.get((row['qid'], arm))
            if value is None:
                raise ValueError('all fixed identities/arms including unsupported required')
            if (value['qid'] != row['qid'] or value['metric_key'] != row['metric_key'] or value['arm'] != arm or
                    type(value['truth_reach128']) is not bool or value['status'] not in ('ok', 'unsupported') or
                    ((value['status'] == 'unsupported') != (not row['eligible_acquisition_count'])) or
                    (value['status'] == 'unsupported' and value['truth_reach128'])):
                raise ValueError('decoded identity/arm/status differs from fixed population')
    if set(outcomes) != {(r['qid'], a) for r in rows for a in ARMS}:
        raise ValueError('all fixed identities/arms including unsupported required')
    values = np.asarray([[outcomes[r['qid'], a]['truth_reach128'] for a in ARMS] for r in rows], dtype=float)
    deltas = np.column_stack((values[:, 1] - values[:, 0], values[:, 1] - values[:, 2]))
    rng = np.random.default_rng(0)
    samples = np.zeros((10000, 2))
    for stratum in sorted({r['reporting_stratum'] for r in rows}):
        ids = np.asarray([i for i, r in enumerate(rows) if r['reporting_stratum'] == stratum])
        samples += deltas[rng.choice(ids, size=(10000, len(ids)), replace=True)].sum(1)
    samples /= len(rows)
    contrasts = {}
    for j, name in enumerate(('A-U', 'A-F')):
        contrasts[name] = {'mean': float(deltas[:, j].mean()),
            'central95': np.quantile(samples[:, j], [.025, .975]).tolist(),
            'rescues': [r['metric_key'] for i, r in enumerate(rows) if deltas[i, j] > 0],
            'losses': [r['metric_key'] for i, r in enumerate(rows) if deltas[i, j] < 0]}
    cells = {'all' + str(len(rows)): list(range(len(rows))),
             'supported': [i for i, r in enumerate(rows) if r['eligible_acquisition_count']]}
    cells.update({s: [i for i, r in enumerate(rows) if r['reporting_stratum'] == s]
                  for s in {r['reporting_stratum'] for r in rows}})
    cells.update({'library:' + lib: [i for i, r in enumerate(rows) if lib in r['source_libraries']]
                  for lib in sorted({lib for r in rows for lib in r['source_libraries']})})
    return {'denominator': len(rows), 'contrasts': contrasts,
        'cells': {name: {'n': len(ids), 'hits': dict(zip(ARMS, values[ids].sum(0).astype(int).tolist(), strict=True)),
                        'A-U': float(deltas[ids, 0].mean()), 'A-F': float(deltas[ids, 1].mean()),
                        'rescues': {name: int((deltas[ids, j] > 0).sum()) for j, name in enumerate(('A-U', 'A-F'))},
                        'losses': {name: int((deltas[ids, j] < 0).sum()) for j, name in enumerate(('A-U', 'A-F'))}}
                  for name, ids in cells.items() if ids},
        'cost_seconds': {a: sum(outcomes[r['qid'], a]['elapsed_seconds'] for r in rows) for a in ARMS},
        'sum_per_query_valid_metric_identity_counts': {a: sum(outcomes[r['qid'], a].get('valid_metric_keys', 0) for r in rows) for a in ARMS},
        'np_pub_cells': recipe['statistics']['np_pub_cells'], 'quality_scope': recipe['scope'],
        'cost_scope': 'per-arm wall time includes first-use compile/accounting but excludes initial source verification and model loading; sessions/ records measure complete lease execution, no arm-speed causal claim'}


def execute(args, *, ordered_rows=None, reused_outcomes=None):
    from dataclasses import asdict

    import polars as pl
    import torch

    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.alignment_production import generator_condition
    from casmi.denovo.condition_factorial import (
        account,
        certify_caches,
        initialize_cuda,
        proposal_readout,
        selected,
    )
    from casmi.denovo.dev_generation import sampling_seed
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.sample import beam_decode, sample_decode

    started = time.monotonic()
    recipe = read(args.out / 'protocol.json')
    protocol_sha256 = digest(args.out / 'protocol.json')
    binding = canonical(recipe)
    if recipe['runner_sha256'] != digest(__file__) or recipe['budget'] != BUDGET or recipe['arms'] != list(ARMS):
        raise ValueError('frozen runner/budget/arms differ')
    verify_bindings(args.source_root, recipe['inputs'])
    for name in ('packet', 'production_receipt', 'correctness'):
        if bind(getattr(args, name), args.source_root) != recipe['inputs'][name]:
            raise ValueError('CLI source differs from frozen protocol')
    packet, _, conditions, common = load_inputs(args)
    if production_sources(packet) != recipe['production_inputs']:
        raise ValueError('frozen numerical production inputs differ')
    actual_rows = population(args, packet)
    expected_rows = actual_rows if ordered_rows is None else ordered_rows
    actual_by_qid = {r['qid']: r for r in actual_rows}
    if (len({r['qid'] for r in expected_rows}) != len(expected_rows) or
            any(actual_by_qid.get(r['qid']) != r for r in expected_rows) or
            expected_rows != recipe['population'] or canonical(expected_rows) != recipe['population_sha256']):
        raise ValueError('declared fixed population/order differs from source identities')
    reused_outcomes = {} if reused_outcomes is None else reused_outcomes
    if not set(reused_outcomes) <= {(r['qid'], a) for r in expected_rows for a in ARMS}:
        raise ValueError('reused results outside declared population')
    if packet['runtime_sources'] != recipe['runtime_sources']:
        raise ValueError('protocol runtime differs')
    outcomes = {}
    pending = []
    for row in recipe['population']:
        for arm in ARMS:
            result = verify_shard(shard_folder(args.out, row['qid'], arm), binding)
            if result is None:
                result = reused_outcomes.get((row['qid'], arm))
            if result is not None:
                outcomes[row['qid'], arm] = result
            else:
                pending.append((row, arm))
    if not pending:
        return finish(args, recipe, outcomes)
    initialize_cuda()
    production = packet['_production_contract']
    model, vocab, _ = load_generator(args.source_root / production['generator_checkpoint']['path'],
                                    (args.source_root / production['corpus_vocab']['path']).parent)
    if asdict(model.config) != production['generator_config']:
        raise ValueError('source-bound generator configuration differs')
    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    index = {int(q): i for i, q in enumerate(conditions['qid'])}
    contexts = {c['metric_key']: c for c in common['contexts']}
    for row, arm in pending:
        # Stop only at an immutable arm boundary; the objective remains all436.
        if time.monotonic() - started > args.session_minutes * 60:
            verify_bindings(args.source_root, recipe['inputs'])
            verify_production_sources(args, packet)
            if digest(args.out / 'protocol.json') != protocol_sha256:
                raise ValueError('protocol changed during session')
            return {'status': 'session_checkpoint', 'completed_arm_queries': len(outcomes), 'required': len(recipe['population']) * len(ARMS)}
        start = time.monotonic()
        if not row['eligible_acquisition_count']:
            result = {'qid': row['qid'], 'metric_key': row['metric_key'], 'arm': arm,
                      'status': 'unsupported', 'truth_reach128': False, 'elapsed_seconds': 0.0}
            raw = products = None
        else:
            condition = generator_condition(embedding=conditions[arm][index[row['qid']]],
                context=contexts[row['metric_key']], formula=row['formula'])
            rng = torch.Generator(device='cuda').manual_seed(sampling_seed(row['metric_key']))
            sampled = sample_decode(model, vocab, condition, row['formula'], draws=128, batch_size=128,
                                    temperature=1., max_len=162, rng=rng)
            beamed = beam_decode(model, vocab, condition, row['formula'], width=32, max_len=162)
            if len(sampled.sequences) != 128 or any(len(ids) != 162 for d in (sampled, beamed) for ids in d.sequences):
                raise ValueError('complete declared decoding shape required')
            raw = pl.concat([account(sampled, vocab, row['formula']), account(beamed, vocab, row['formula'])])
            for decoded in (sampled, beamed):
                if decoded.select(vocab, row['formula'], 128) != selected(raw, decoded.method, 128):
                    raise ValueError('raw/selected parity failed')
            certify_caches(model)
            products, result = proposal_readout(raw, row['metric_key'], retained=128)
            result.update(qid=row['qid'], metric_key=row['metric_key'], arm=arm, status='ok',
                          truth_reach128=result['truth_union_rank'] is not None,
                          elapsed_seconds=time.monotonic() - start)
        verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
        if digest(args.out / 'protocol.json') != protocol_sha256:
            raise ValueError('protocol changed during inference')
        if recipe['runner_sha256'] != digest(__file__):
            raise ValueError('runner changed during inference')
        publish_shard(shard_folder(args.out, row['qid'], arm), binding, result, raw, products)
        outcomes[row['qid'], arm] = result
        print(json.dumps({'qid': row['qid'], 'arm': arm, 'completed': len(outcomes),
                          'seconds': result['elapsed_seconds']}), flush=True)
    verify_bindings(args.source_root, recipe['inputs'])
    verify_production_sources(args, packet)
    return finish(args, recipe, outcomes)


def finish(args, recipe, outcomes):
    if canonical(read(args.out / 'protocol.json')) != canonical(recipe):
        raise ValueError('completion protocol changed')
    summary = aggregate(recipe, outcomes)
    summary['protocol_sha256'] = digest(args.out / 'protocol.json')
    path = args.out / 'complete.json'
    if path.exists():
        if read(path) != summary:
            raise ValueError('completed readout differs')
    else:
        atomic_json(path, summary)
    return {'status': 'complete', 'receipt': str(path), 'contrasts': summary['contrasts']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'runtime-root', 'packet', 'production-receipt', 'correctness', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--execute', action='store_true')
    p.add_argument('--session-minutes', type=float, default=12)
    args = p.parse_args()
    if not 0 < args.session_minutes <= 20:
        p.error('session must be positive and at most20minutes; queue with a finite larger lease')
    for name in ('source_root', 'runtime_root', 'packet', 'production_receipt', 'correctness', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    args.out.relative_to(args.source_root)
    runtime(args)
    if args.prepare:
        print(json.dumps(prepare(args), indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / '.execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = time.monotonic()
            result = execute(args)
            atomic_json(args.out / 'sessions' / (str(time.time_ns()) + '.json'),
                        {'result': result, 'elapsed_seconds': time.monotonic() - started,
                         'protocol_sha256': digest(args.out / 'protocol.json'), 'runner_sha256': digest(__file__)})
            print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
