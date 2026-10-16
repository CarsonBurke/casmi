#!/usr/bin/env python3
"""Freeze an exploratory stratified alignment panel and reuse verified old shards.

The full436 task and old outputs remain intact. This imports a bound quality core;
there is no duplicate neural decoding implementation or automatic queue submission.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

SALT = 'casmi-fast-alignment-panel-v1\n'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path, root):
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'sha256': digest(path)}


def ordered_population(rows):
    """Nested24/48/96, one-third e180, chosen without outcomes or support filtering."""
    by = {s: [] for s in ('e180-containing', 'other')}
    if len(rows) != 436 or len({r['metric_key'] for r in rows}) != 436:
        raise ValueError('original436 unique identities required')
    for row in rows:
        by[row['reporting_stratum']].append(row)
    for group in by.values():
        group.sort(key=lambda r: (hashlib.sha256((SALT + r['metric_key']).encode()).hexdigest(), r['metric_key']))
    if len(by['e180-containing']) < 32 or len(by['other']) < 64:
        raise ValueError('insufficient fixed strata for nested96')
    result = []
    for i in range(32):
        result.extend([by['other'][2 * i], by['other'][2 * i + 1], by['e180-containing'][i]])
    selected = {r['metric_key'] for r in result}
    return result + [r for r in rows if r['metric_key'] not in selected]


def load_core(path, expected):
    if digest(path) != expected:
        raise ValueError('bound quality core changed')
    spec = importlib.util.spec_from_file_location('_bound_alignment_quality_core', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reused_manifest(parent_root, parent, rows, source_root):
    """Hash bytes without interpreting truth outcomes before the panel is frozen."""
    import hashlib

    parent_core = parent_root / 'source/run_alignment_quality.py'
    if digest(parent_core) != parent['runner_sha256']:
        raise ValueError('original numerical runner source changed')
    parent_sha = hashlib.sha256(json.dumps(parent, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    shards = []
    for row in rows:
        for arm in ('U', 'A', 'F'):
            folder = parent_root / 'shards' / f"{row['qid']:06d}" / arm
            marker = folder / 'complete.json'
            if not marker.exists():
                continue
            meta = read(marker)
            if meta['binding_sha256'] != parent_sha:
                raise ValueError('old shard protocol differs')
            if 'readout.json' not in meta['outputs']:
                raise ValueError('old shard readout missing')
            files = {'complete': bind(marker, source_root)}
            for name, expected in meta['outputs'].items():
                item = bind(folder / name, source_root)
                if item['sha256'] != expected:
                    raise ValueError('old immutable shard changed')
                files[name] = item
            shards.append({'qid': row['qid'], 'arm': arm, 'files': files})
    return {'parent_protocol': bind(parent_root / 'protocol.json', source_root),
            'parent_core': bind(parent_core, source_root), 'shards': shards}


def verify_reuse(core, args, recipe):
    manifest = read(args.source_root / recipe['inputs']['reuse_manifest']['path'])
    core.verify_bindings(args.source_root, {'parent': manifest['parent_protocol'], 'parent_core': manifest['parent_core']})
    parent = read(args.source_root / manifest['parent_protocol']['path'])
    # Statistics/order/source-runner differ intentionally. Numerical inputs,
    # acquisition aggregation, budget, checkpoints and population rows must match.
    for field in ('budget', 'runtime_sources', 'production_inputs', 'aggregation', 'checkpoint_selection'):
        if parent[field] != recipe[field]:
            raise ValueError('reuse changes numerical semantics: ' + field)
    for name in ('packet', 'production_receipt', 'correctness'):
        if parent['inputs'][name] != recipe['inputs'][name]:
            raise ValueError('reuse changes source-bound conditions/checkpoints')
    rows = {r['qid']: r for r in recipe['population']}
    parent_rows = {r['qid']: r for r in parent['population']}
    values = {}
    for shard in manifest['shards']:
        core.verify_bindings(args.source_root, shard['files'])
        qid, arm = shard['qid'], shard['arm']
        if qid not in rows or rows[qid] != parent_rows.get(qid) or arm not in core.ARMS:
            raise ValueError('reused shard identity/arm differs')
        result = read(args.source_root / shard['files']['readout.json']['path'])
        if result['qid'] != qid or result['arm'] != arm or result['metric_key'] != rows[qid]['metric_key']:
            raise ValueError('reused readout identity differs')
        values[qid, arm] = result
    return values


def screen_decision(summary):
    """Prospective compute allocation, never significance/adoption or a full benchmark."""
    c = summary['contrasts']
    net = {name: len(v['rescues']) - len(v['losses']) for name, v in c.items()}
    discordance = sum(len(v['rescues']) + len(v['losses']) for v in c.values())
    n = summary['denominator']
    if n < 48:
        action = 'complete_fixed48_before_scientific_allocation'
    elif min(net.values()) <= -3:
        action = 'stop_this_recipe_negative_transfer'
    elif net['A-U'] >= 3 and net['A-F'] >= 2:
        action = 'promising_advance_mechanism_or_independent_rescoring_contrast'
    elif net['A-U'] <= 0 and net['A-F'] <= 0 and discordance >= 8:
        action = 'stop_this_recipe_no_net_repair'
    elif n < 96 and net['A-U'] > 0 and net['A-F'] > 0:
        action = 'ambiguous_promising_optional_fixed96_if_still_worth_compute'
    else:
        action = 'likelihood_or_condition_swap_diagnostic_before_more_decoding'
    return {'n': n, 'net_rescues': net, 'discordant_contrast_pairs': discordance,
            'action': action, 'scope': 'exploratory compute allocation; no automatic436, significance claim or B1 continuation'}


def prepare(args):
    core = load_core(args.core, digest(args.core))
    parent_root = args.parent_protocol.parent
    parent = read(args.parent_protocol)
    if parent['budget'] != core.BUDGET:
        raise ValueError('same declared numerical budget required')
    ordered = ordered_population(parent['population'])
    rows = ordered[:args.panel_size]
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / 'source'
    source.mkdir(exist_ok=True)
    for path, name in ((Path(__file__), 'run_alignment_panel.py'), (args.core, 'run_alignment_quality.py')):
        target = source / name
        if target.exists():
            if digest(target) != digest(path):
                raise ValueError('existing frozen source differs')
        else:
            with target.open('xb') as stream:
                stream.write(path.read_bytes())
    reuse = reused_manifest(parent_root, parent, rows, args.source_root)
    core.atomic_json(args.out / 'reuse.json', reuse)
    recipe = {**parent, 'scope': f'exploratory fixed{args.panel_size} stratified development panel; parent all436 task retained',
        'runner_sha256': digest(source / 'run_alignment_quality.py'),
        'population': rows, 'population_sha256': core.canonical(rows),
        'inputs': {**parent['inputs'], 'parent_protocol': bind(args.parent_protocol, args.source_root),
            'reuse_manifest': bind(args.out / 'reuse.json', args.source_root),
            'panel_runner': bind(source / 'run_alignment_panel.py', args.source_root),
            'quality_core': bind(source / 'run_alignment_quality.py', args.source_root)},
        'panel_design': {'ordering': SALT, 'stratum_ratio': {'e180-containing': 1, 'other': 2},
            'nested_qids': {str(n): [r['qid'] for r in ordered[:n]] for n in (24, 48, 96)},
            'complete_task_population_sha256': parent['population_sha256'],
            'complete_task_denominator': 436, 'observed_prior_prefix': True,
            'interpretation': 'prospectively ordered now after an observed original prefix; exploratory, not independent confirmatory evidence',
            'selection': 'identity hash within source stratum; no truth outcomes or support filtering',
            'decision': '24 engineering/coverage;48 paired net rescues and costs;96 only for ambiguous promising intervention; no automatic436'},
        'statistics': {**parent['statistics'],
            'report': [f'all{args.panel_size} including unsupported misses',
                       f'supported{sum(bool(r["eligible_acquisition_count"]) for r in rows)} diagnostic',
                       'paired rescues/losses and metric identities', 'source strata and overlapping libraries',
                       'new compute cost separate from reused cached outcomes'],
            'interpretation': 'exploratory panel allocation, not sequential significance or full-task adoption'},
        'decision': f'Complete fixed{args.panel_size};24 engineering/coverage only;48 paired rescue-loss/cost decision;96 only if ambiguous and worth an intervention; no automatic full436 or B1 continuation.',
        'reused_shards': len(reuse['shards'])}
    # This is the first immutable panel protocol; no readout truth fields were
    # interpreted in its construction. Freeze before any panel outcome analysis.
    core.atomic_json(args.out / 'protocol.json', recipe)
    return {'status': 'panel_frozen_no_model_execution', 'protocol': bind(args.out / 'protocol.json', args.source_root),
            'panel_size': len(rows), 'reused_arm_shards': len(reuse['shards'])}


def execute(args):
    recipe = read(args.out / 'protocol.json')
    binding = recipe['inputs']['quality_core']
    core = load_core(args.source_root / binding['path'], binding['sha256'])
    core.verify_bindings(args.source_root, recipe['inputs'])
    if recipe['inputs']['panel_runner']['sha256'] != digest(__file__):
        raise ValueError('panel orchestrator changed')
    core.runtime(args)
    values = verify_reuse(core, args, recipe)
    result = core.execute(args, ordered_rows=recipe['population'], reused_outcomes=values)
    core.verify_bindings(args.source_root, recipe['inputs'])
    verify_reuse(core, args, recipe)
    if result['status'] == 'complete':
        summary = read(args.out / 'complete.json')
        decision = screen_decision(summary)
        path = args.out / 'decision.json'
        if path.exists():
            if read(path) != decision:
                raise ValueError('existing panel decision changed')
        else:
            core.atomic_json(path, decision)
        result['decision'] = decision
        result['reused_arm_shards'] = len(values)
        result['cached_original_decode_seconds'] = sum(v['elapsed_seconds'] for v in values.values())
        result['new_arm_shards'] = sum(1 for _ in args.out.glob('shards/*/*/complete.json'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'runtime-root', 'packet', 'production-receipt', 'correctness', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--parent-protocol', type=Path)
    p.add_argument('--core', type=Path)
    p.add_argument('--panel-size', type=int, choices=(24, 48, 96), default=48)
    p.add_argument('--session-minutes', type=float, default=4)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare', action='store_true')
    g.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not sys.dont_write_bytecode:
        p.error('invoke with python -B')
    if not 0 < args.session_minutes <= 4:
        p.error('panel lease checkpoints within4minutes; queue with finite5minute limit')
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.out.relative_to(args.source_root)
    if args.prepare:
        if args.parent_protocol is None or args.core is None:
            p.error('preparation requires explicit parent protocol and reviewed quality core')
        result = prepare(args)
    else:
        with (args.out / '.execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = time.monotonic()
            result = execute(args)
            recipe = read(args.out / 'protocol.json')
            binding = recipe['inputs']['quality_core']
            core = load_core(args.source_root / binding['path'], binding['sha256'])
            core.atomic_json(args.out / 'sessions' / (str(time.time_ns()) + '.json'),
                {'elapsed_seconds': time.monotonic() - started, 'result': result,
                 'protocol_sha256': digest(args.out / 'protocol.json')})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
