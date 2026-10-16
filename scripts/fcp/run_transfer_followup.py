"""Freeze and execute explicit FCP follow-up stages without submitting any jobs.

A new operational packet reuses the immutable v3 scientific sources/cache. Root
owns scheduling. The full historical matrix remains available; initial contrast
uses one unperturbed deterministic recipe: W1 versus control/query additions.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

CERTIFIER_SHA256 = '372427e1cfb8f1ef030d5e112ca1050cca4c384485af7d0a5cfe368bbac29385'
ARMS = ('v2', 'control', 'query')
SYSTEMS = ('w1', 'ctl_replace', 'query_replace', 'ctl_add', 'query_add')
INITIAL_SYSTEMS = ('w1', 'ctl_add', 'query_add')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_new(path, value):
    """Publish complete JSON exclusively; interruption never exposes a partial target."""
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # link is exclusive: an existing published result is never replaced.
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def binding(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path)}


def verify_certificate(parent, parent_path, certificate_path, cache):
    certificate = read(certificate_path)
    if (certificate.get('status') != 'passed_engineering_only'
            or any(certificate.get(key) is not True for key in
                   ('correctness_passed', 'engineering_passed', 'complete_three_arm_scope'))
            or set(certificate.get('arms', {})) != set(ARMS)):
        raise ValueError('complete successful three-arm engineering certificate required')
    if (certificate.get('manifest_sha256') != digest(parent_path)
            or certificate.get('input_bindings') != parent['inputs']
            or certificate.get('source_hashes') != parent['source_hashes']
            or certificate.get('neural_source_hashes') != parent['fcp_source_hashes']
            or certificate.get('runtime') != parent['runtime_versions']
            or certificate.get('cache_metadata_sha256') != digest(cache / 'transfer_cache.json')):
        raise ValueError('certificate does not cover the exact parent scientific packet/cache/runtime')
    certifier = [expected for path, expected in certificate.get('bound_files', {}).items()
                 if Path(path).name == 'verify_export_envelope.py']
    if certifier != [CERTIFIER_SHA256] or certificate.get('policy', {}).get('version') != 'fcp-export-envelope-v2':
        raise ValueError('certificate does not use the reviewed prospective verifier/policy')
    for path, expected in certificate['bound_files'].items():
        if digest(path) != expected:
            raise ValueError('certificate dependency changed: ' + path)
    for arm in ARMS:
        result = certificate['arms'][arm]
        if result['checkpoint'] != parent['inputs'][arm + '_checkpoint']:
            raise ValueError('checkpoint mismatch: ' + arm)
        if result.get('all_semantics_passed') is not True or result.get('fresh_engineering_passed') is not True:
            raise ValueError('incomplete arm proof: ' + arm)
    return certificate


def child_manifest(parent, parent_path, certificate_path, out):
    manifest = copy.deepcopy(parent)
    manifest['out'] = str(out)
    manifest['status'] = 'engineering_amended_quality_unmeasured'
    manifest['inputs'].update(parent_scientific_manifest=binding(parent_path),
                              engineering_certificate=binding(certificate_path),
                              execution_overlay_source=binding(out / 'run_transfer_followup.py'))
    manifest['evidence'] = {arm: {'directory': str(out / 'evidence' / arm),
                                'scores': str(out / 'evidence' / arm / 'scores.parquet')} for arm in ARMS}
    manifest['deployment_cost_output'] = str(out / 'deployment_cost.json')
    return manifest


def verify_parent(parent):
    coordinator = load(Path(parent['out']) / 'executor/coordinator.py', 'fcp_followup_parent')
    coordinator.verify(parent)


def prepare(parent_path, certificate_path, out):
    parent_path, certificate_path, out = Path(parent_path).resolve(), Path(certificate_path).resolve(), Path(out).resolve()
    parent = read(parent_path)
    verify_parent(parent)
    cache = Path(parent['out']) / 'cache/molstore'
    verify_certificate(parent, parent_path, certificate_path, cache)
    if (cache / 'COMPLETED').read_text().strip() != digest(cache / 'transfer_cache.json'):
        raise ValueError('immutable transfer cache completion mismatch')
    if out.exists():
        raise FileExistsError('preserve existing follow-up packet: ' + str(out))
    out.mkdir(parents=True)
    # Copy only small frozen workers. The full rank source and chemical cache
    # remain at their original immutable paths; never copy multi-GB data.
    (out / 'w1_source').symlink_to(Path(parent['out']) / 'w1_source', target_is_directory=True)
    for relative, expected in parent['source_hashes'].items():
        if relative.startswith('executor/'):
            target = out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(parent['out']) / relative, target)
            if digest(target) != expected:
                raise ValueError('worker copy changed: ' + relative)
    shutil.copyfile(Path(parent['out']) / 'folds.parquet', out / 'folds.parquet')
    shutil.copyfile(Path(__file__), out / 'run_transfer_followup.py')
    manifest = child_manifest(parent, parent_path, certificate_path, out)
    write_new(out / 'manifest.json', manifest)
    execution = {'version': 1, 'parent': binding(parent_path), 'certificate': binding(certificate_path),
                 'manifest': binding(out / 'manifest.json'), 'runner': binding(out / 'run_transfer_followup.py'),
                 'cache': str(cache), 'cache_metadata': binding(cache / 'transfer_cache.json'),
                 'initial_contrast': {'systems': list(INITIAL_SYSTEMS), 'jitter_index': 0,
                    'meaning': 'single deterministic no-jitter nested contrast; not historical eight-jitter uncertainty'},
                 'full_obligation': 'five systems x eight paired numeric-jitter indices x five folds; no extra neural seeds',
                 'scheduling': 'explicit stages only; root queues; no cache preparation or automatic continuation',
                 'old_failure': 'parent export-contract-v2 job13562 retained unchanged; certificate is a prospective amendment'}
    write_new(out / 'execution.json', execution)
    verify(out / 'execution.json')
    return execution


def verify(packet_path):
    packet_path = Path(packet_path).resolve()
    packet = read(packet_path)
    out = packet_path.parent
    for key in ('parent', 'certificate', 'manifest', 'runner', 'cache_metadata'):
        item = packet[key]
        if digest(item['path']) != item['sha256']:
            raise ValueError('follow-up binding changed: ' + key)
    if digest(__file__) != packet['runner']['sha256']:
        raise ValueError('runner differs from frozen overlay')
    parent = read(packet['parent']['path'])
    verify_parent(parent)
    verify_certificate(parent, packet['parent']['path'], packet['certificate']['path'], Path(packet['cache']))
    expected = child_manifest(parent, packet['parent']['path'], packet['certificate']['path'], out)
    manifest = read(packet['manifest']['path'])
    if manifest != expected:
        raise ValueError('child differs from declared operational-only amendment')
    if packet['cache'] != str(Path(parent['out']) / 'cache/molstore'):
        raise ValueError('follow-up must reuse the exact parent cache')
    coordinator = load(out / 'executor/coordinator.py', 'fcp_followup_child')
    coordinator.verify(manifest)
    return packet, manifest


def stage_plan(manifest, cache):
    out = Path(manifest['out'])
    executor = out / 'executor'
    inputs = manifest['inputs']
    stages = {}

    def add(name, arguments, *, source='rank_source', dependencies=(), outputs=(), initial=True, gpu=False):
        stages[name] = {'name': name, 'command': [manifest['python'], *map(str, arguments)],
                        'cwd': manifest[source], 'dependencies': list(dependencies),
                        'outputs': list(map(str, outputs)), 'initial': initial, 'gpu': gpu,
                        'environment': {'PYTHONPATH': str(Path(manifest[source]) / 'src'),
                                        'TORCHINDUCTOR_COMPILE_THREADS': '2', 'OMP_NUM_THREADS': '4',
                                        'POLARS_MAX_THREADS': '8', 'PYTHONUNBUFFERED': '1'},
                        'hard_minutes': 29, 'soft_minutes': 25 if gpu else None}

    exports = []
    for arm in ARMS:
        name = 'export-' + arm
        exports.append(name)
        directory = Path(manifest['evidence'][arm]['directory'])
        add(name, [executor / 'peak_export.py', '--checkpoint', inputs[arm + '_checkpoint']['path'],
                   '--candidates', inputs['shortlist']['path'], '--queries', inputs['queries']['path'],
                   '--spectra', Path(manifest['fcp_source']) / 'data/corpus/spectra_store', '--molstore', cache,
                   '--out', directory, '--manifest', out / 'manifest.json', '--workers', '4', '--session-minutes', '25'],
            source='fcp_source', outputs=[directory / 'complete.json'], gpu=True)
    predictions = []
    exclusions = [(f,) for f in range(5)] + [(f, g) for f in range(5) for g in range(f + 1, 5)]
    for arm in ARMS:
        directory = out / 'readouts' / arm
        common = [executor / 'transfer_readout.py', '--pool', inputs['pool']['path'], '--rerank', inputs['stage1']['path'],
                  '--queries', inputs['queries']['path'], '--scores', manifest['evidence'][arm]['scores'],
                  '--peaks', manifest['evidence'][arm]['directory'], '--folds', out / 'folds.parquet',
                  '--out', directory, '--manifest', out / 'manifest.json']
        fits = []
        for excluded in exclusions:
            name = f'readout-{arm}-exclude-' + '-'.join(map(str, excluded))
            fits.append(name)
            add(name, [*common, '--exclude', *excluded], dependencies=['export-' + arm],
                outputs=[directory / ('exclude_' + '_'.join(map(str, excluded)) + '.pt')], gpu=True)
        name = 'readout-' + arm + '-predict'
        predictions.append(name)
        add(name, [*common, '--predict-only'], dependencies=fits, outputs=[directory / 'complete.json'], gpu=True)
    all_ranks, initial_ranks = [], []
    for system in SYSTEMS:
        for fit in range(8):
            for outer in range(5):
                name = f'rank-{system}-{fit}-{outer}'
                all_ranks.append(name)
                initial = system in INITIAL_SYSTEMS and fit == 0
                if initial:
                    initial_ranks.append(name)
                folder = out / 'fits' / system / f'fit{fit}'
                add(name, [executor / 'transfer_rank.py', '--manifest', out / 'manifest.json', '--system', system,
                           '--fit', fit, '--outer', outer], dependencies=predictions,
                    outputs=[folder / f'outer{outer}.json'], initial=initial)
    add('report', [executor / 'transfer_report.py', '--manifest', out / 'manifest.json'],
        dependencies=all_ranks, outputs=[out / 'report_complete.json'], initial=False)
    add('initial-report', [], dependencies=initial_ranks, outputs=[out / 'initial_report.json'])
    return stages


def verify_receipt(out, stage, packet_digest):
    path = out / 'receipts' / (stage + '.json')
    receipt = read(path)
    if receipt['packet_sha256'] != packet_digest or receipt['stage'] != stage:
        raise ValueError('stage receipt belongs to a different packet')
    for name, expected in receipt['outputs'].items():
        if digest(name) != expected:
            raise ValueError('completed stage output changed: ' + name)
    return receipt


def output_hashes(stage):
    """Bind complete public worker payloads, not merely their completion markers."""
    result = {}
    for name in stage['outputs']:
        path = Path(name)
        result[str(path)] = digest(path)
        if path.suffix == '.json' and stage['name'] != 'initial-report':
            marker = read(path)
            for relative, expected in marker.get('outputs', {}).items():
                payload = path.parent / relative
                if digest(payload) != expected:
                    raise ValueError('worker payload differs from completion marker: ' + str(payload))
                result[str(payload)] = expected
    return result


def initial_report_bindings(out):
    return {str(out / 'receipts' / f'rank-{system}-0-{outer}.json'):
            digest(out / 'receipts' / f'rank-{system}-0-{outer}.json')
            for system in INITIAL_SYSTEMS for outer in range(5)}


def verify_initial_report(out, manifest, packet_digest, expected):
    """Recover a fully published report after interruption before its stage receipt."""
    result = read(out / 'initial_report.json')
    if (result.get('packet_sha256') != packet_digest
            or result.get('manifest_sha256') != digest(out / 'manifest.json')
            or result.get('systems') != list(INITIAL_SYSTEMS) or result.get('jitter_index') != 0
            or result.get('rank_receipts') != initial_report_bindings(out)
            or result.get('weighting_source') != manifest['source_hashes'].get('executor/transfer_report.py')
            or not isinstance(result.get('metrics'), dict)):
        raise ValueError('existing initial report does not match frozen inputs/provenance')
    normalized = json.loads(json.dumps(expected, allow_nan=False))
    if result != normalized:
        raise ValueError('existing initial report differs from deterministic recomputation')
    return result


def initial_report_result(manifest, packet_digest):
    """One unperturbed nested recipe; reserve historical outer IDs for comparison."""
    import numpy as np
    import polars as pl

    import casmi
    from casmi.eval.report import NON_NP_SHARE, query_weights, truth_popularity
    from casmi.queries import read_queries

    if Path(casmi.__file__).resolve().parents[1] != Path(manifest['rank_source']).resolve() / 'src' or NON_NP_SHARE != .22:
        raise ValueError('initial report requires frozen rank source and truth-world mixture')
    out = Path(manifest['out'])
    frozen = load(out / 'executor/transfer_report.py', 'fcp_initial_report')
    # The frozen generic paired-summary function supports the same arithmetic
    # for a declared subset of systems; no new score or weighting recipe.
    frozen.SYSTEMS = INITIAL_SYSTEMS
    frozen.CONTRASTS = (('ctl_add', 'w1'), ('query_add', 'w1'), ('query_add', 'ctl_add'))
    inputs = manifest['inputs']
    queries = read_queries(Path(inputs['queries']['path']))
    truth = (pl.scan_parquet(inputs['pool']['path']).filter(pl.col('is_true'))
             .select('qid', 'is_true', 'pc_literature', 'pc_patents', 'pc_synonyms').collect())
    weights = query_weights(queries, truth_popularity(truth))
    mapping = pl.read_parquet(out / 'folds.parquet')
    population = queries.select('qid', 'pool', 'cls').join(mapping.select('qid', 'metric_key'), on='qid').join(weights, on='qid')
    outer_ids = pl.read_parquet(inputs['outer']['path']).select('qid')
    q = frozen.subset_weights(population, outer_ids)
    values = []
    for system in INITIAL_SYSTEMS:
        parts = []
        for outer in range(5):
            marker_path = out / 'fits' / system / 'fit0' / f'outer{outer}.json'
            marker = read(marker_path)
            if (marker['manifest_sha256'] != digest(out / 'manifest.json') or marker['fit'] != 0
                    or marker['system'] != system or marker['outer'] != outer):
                raise ValueError('initial rank partition provenance mismatch')
            path = marker_path.with_suffix('.rr.parquet')
            frame = pl.read_parquet(path)
            expected = mapping.filter(pl.col('fold') == outer)['qid']
            if frame['qid'].n_unique() != len(frame) or set(frame['qid']) != set(expected):
                raise ValueError('initial rank partition missing/duplicate query IDs')
            mixed = .78 * frame['rr_default'].to_numpy() + .22 * frame['rr_non_np'].to_numpy()
            if not np.allclose(mixed, frame['rr'].to_numpy(), atol=1e-12, rtol=0):
                raise ValueError('initial rank mixture changed')
            parts.append(frame.select('qid', 'rr'))
        values.append(q.select('qid').join(pl.concat(parts), on='qid').sort('qid')['rr'].to_numpy())
    q = q.sort('qid')
    result = {'packet_sha256': packet_digest, 'manifest_sha256': digest(out / 'manifest.json'),
              'rank_receipts': initial_report_bindings(out),
              'weighting_source': manifest['source_hashes']['executor/transfer_report.py'],
              'systems': INITIAL_SYSTEMS, 'jitter_index': 0,
              'scope': 'selected-recipe conditional frozen-list transfer, one deterministic no-jitter rank recipe',
              'limitations': ['inspected development/selected neural checkpoints', 'historical stage1/guided-list dependencies',
                             'no complete jitter sensitivity, historical posterior or deployment cost gate'],
              'metrics': frozen.paired_summary(q, np.stack(values, axis=1)),
              'remaining_obligation': 'original five-system/eight-jitter matrix remains available; no automatic launch'}
    return result


def run_stage(packet_path, name):
    packet_path = Path(packet_path).resolve()
    packet, manifest = verify(packet_path)
    out, packet_digest = packet_path.parent, digest(packet_path)
    stages = stage_plan(manifest, packet['cache'])
    if name not in stages:
        raise ValueError('unknown explicit stage: ' + name)
    stage = stages[name]
    locks = out / 'locks'
    locks.mkdir(exist_ok=True)
    with (locks / name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = out / 'receipts' / (name + '.json')
        if receipt_path.exists():
            verify_receipt(out, name, packet_digest)
            return 0
        for dependency in stage['dependencies']:
            verify_receipt(out, dependency, packet_digest)
        # Root supplies the actual GPU lease/CPU scope. This process launches only
        # the explicitly named scientific worker and never invokes mlq/services.
        started = time.monotonic()
        if name == 'initial-report':
            os.environ.update(stage['environment'])
            import sys
            sys.path.insert(0, stage['environment']['PYTHONPATH'])
            expected = initial_report_result(manifest, packet_digest)
            if (out / 'initial_report.json').exists():
                verify_initial_report(out, manifest, packet_digest, expected)
            else:
                write_new(out / 'initial_report.json', expected)
            code = 0
        else:
            child_env = os.environ.copy()
            child_env.update(stage['environment'])
            code = subprocess.run(stage['command'], cwd=stage['cwd'], env=child_env, check=False).returncode
        if code != 0:
            return code  #75 means exact worker continuation, not a new recipe
        verify(packet_path)
        outputs = output_hashes(stage)
        receipts = out / 'receipts'
        receipts.mkdir(exist_ok=True)
        write_new(receipt_path, {'packet_sha256': packet_digest, 'stage': name,
                                'outputs': outputs, 'wall_seconds': time.monotonic() - started})
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--certificate', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--packet', type=Path)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--stage')
    args = parser.parse_args()
    if args.prepare:
        if not all((args.parent, args.certificate, args.out)) or args.packet or args.stage or args.list:
            parser.error('--prepare requires --parent --certificate --out exclusively')
        execution = prepare(args.parent, args.certificate, args.out)
        print(json.dumps(execution, indent=2))
    elif args.packet and args.list and not args.stage:
        packet, manifest = verify(args.packet)
        print(json.dumps(stage_plan(manifest, packet['cache']), indent=2))
    elif args.packet and args.stage and not args.list:
        raise SystemExit(run_stage(args.packet, args.stage))
    else:
        parser.error('choose --prepare, --packet PATH --list, or --packet PATH --stage NAME')


if __name__ == '__main__':
    main()
