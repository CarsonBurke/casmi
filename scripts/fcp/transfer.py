"""Freeze and journal FCP transfer work. Default prepares only; --launch queues jobs.

GPU launch remains subject to the root team's full-shape correctness/profile review.
The --launch option requires a matching externally reviewed readiness record.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = ('w1', 'ctl_replace', 'query_replace', 'ctl_add', 'query_add')


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            hasher.update(part)
    return hasher.hexdigest()


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def freeze(out):
    import numpy as np
    import polars as pl

    from casmi.chem import metric_key
    from casmi.queries import read_queries
    if (out / 'manifest.json').exists():
        return json.loads((out / 'manifest.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    archived = ROOT / 'data/organization/v13-20261011/omni/source'
    snapshot = out / 'w1_source'
    if snapshot.exists():
        raise ValueError('incomplete transfer snapshot exists; inspect rather than overwrite')
    shutil.copytree(archived / 'src', snapshot / 'src')
    for name in ('data', 'runs'):
        (snapshot / name).symlink_to(ROOT / name, target_is_directory=True)
    scripts = out / 'executor'
    scripts.mkdir()
    execution_sources = {'peak_export.py': ROOT / 'src/casmi/models/forward/transfer.py',
        'coordinator.py': ROOT / 'scripts/fcp/transfer.py', 'queue_api.py': ROOT / 'scripts/run_fragment_pooling.py',
        'transfer_readout.py': ROOT / 'scripts/fcp/transfer_readout.py',
        'transfer_rank.py': ROOT / 'scripts/fcp/transfer_rank.py', 'transfer_report.py': ROOT / 'scripts/fcp/transfer_report.py',
        'transfer_check.py': ROOT / 'scripts/fcp/transfer_check.py',
        'transfer_execute.py': ROOT / 'scripts/fcp/transfer_execute.py',
        'transfer_cache.py': ROOT / 'scripts/fcp/transfer_cache.py'}
    for name, path in execution_sources.items():
        shutil.copy2(path, scripts / name)
    E = ROOT / 'data/eval_v2g'
    paths = {'pool': E / 'pool.parquet', 'shortlist': E / 'shortlist_v3_frag_nosid_f.parquet',
        'stage1': E / 'ranked_v3_frag_hn_nosid.parquet', 'queries': ROOT / 'data/splits/queries.parquet',
        'inverse': E / 'scores/inv_v3_frag.parquet', 'library': ROOT / 'data/eval_v2/scores/library_k.parquet',
        'analogs': E / 'scores/analogs_k.parquet', 'jitter_a': ROOT / 'data/eval_v2/scores/fwd_v2.parquet',
        'jitter_b': ROOT / 'data/eval_v2/scores/fwd_v2_pk.parquet',
        'protocol': ROOT / 'data/tmp/fcp/protocol.json', 'experiment': ROOT / 'data/tmp/fcp/experiment.json',
        'v2_checkpoint': ROOT / 'runs/forward/v2/best.pt',
        'corpus_structures': ROOT / 'data/corpus/structures.parquet',
        'development': ROOT / 'data/tmp/fcp/dev_queries_including_c1.parquet', 'outer': ROOT / 'data/tmp/fcp/outer_queries.parquet'}
    calibration = ROOT / 'data/tmp/fcp_transfer/calibration'
    paths.update(composition_posterior=calibration / 'posterior_14lb.npz',
                 composition_posterior_metadata=calibration / 'posterior_14lb.json',
                 neural_feasibility=ROOT / 'data/tmp/fcp/feasibility.json')
    if (out / 'source_review.json').exists():
        paths['execution_source_review'] = out / 'source_review.json'
    neural = json.loads(paths['experiment'].read_text())
    spec = importlib.util.spec_from_file_location('fcp_data_contract', out / 'executor/queue_api.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    api.verify_data_inputs(Path(neural['snapshot_root']), neural['data_inputs'])
    for arm in neural['arms']:
        name = 'control' if arm['name'] == 'fcp_ctl' else 'query'
        paths[name + '_checkpoint'] = Path(arm['run_dir']) / 'best.pt'
    queries = read_queries(paths['queries'])
    keys = [metric_key(s) for s in queries['smiles']]
    if any(k is None for k in keys):
        raise ValueError('invalid query metric-equivalence identity')
    identities = sorted(set(keys))
    shuffled = np.random.default_rng(0).permutation(len(identities)) % 5
    assignments = dict(zip(identities, shuffled.tolist(), strict=True))
    folds = queries.select('qid').with_columns(pl.Series('metric_key', keys), pl.Series('fold', [assignments[k] for k in keys]))
    folds.write_parquet(out / 'folds.parquet')
    evidence = {'v2': {'directory': str(E / 'peaks/fwd_v2'), 'scores': str(E / 'scores/fwd_v2_pk.parquet')}}
    for name in ('control', 'query'):
        evidence[name] = {'directory': str(out / 'evidence' / name), 'scores': str(out / 'evidence' / name / 'scores.parquet')}
    for path in (E / 'peaks/fwd_v2').iterdir():
        if path.is_file():
            paths['v2_peak_' + path.name] = path
    paths['v2_scores'] = E / 'scores/fwd_v2_pk.parquet'
    manifest = {'version': 1, 'status': 'prepared_requires_gpu_contract_review', 'out': str(out),
        'python': str(ROOT / '.venv/bin/python'), 'archive': str(archived), 'rank_source': str(snapshot),
        'fcp_source': neural['snapshot_root'], 'folds_sha256': digest(out / 'folds.parquet'),
        'inputs': {name: {'path': str(path.resolve()), 'sha256': digest(path)} for name, path in paths.items()},
        'source_hashes': {str(path.relative_to(out)): digest(path) for parent in (snapshot / 'src', scripts) for path in parent.rglob('*.py')},
        'fcp_source_hashes': neural['source_hashes'], 'data_inputs': neural['data_inputs'],
        'runtime_versions': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'polars', 'lightgbm', 'rdkit')},
        'evidence': evidence, 'systems': SYSTEMS, 'fits': 8,
        'deployment_cost_output': str(out / 'deployment_cost.json'),
        'scope': 'selected recipe transfer on frozen W1 lists; readout/ranker nested; historical upstream residual remains',
        'report_selection': 'reserved FCP outer IDs only; development separate; no variant selection',
        'execution_limits': {'hard_minutes': 29, 'session_minutes': 25, 'compile_threads': 2},
        'jitter': 'empirical baseline deltas; source/channel/candidate-key paired; fixed folds/booster seed'}
    write(out / 'manifest.json', manifest)
    return manifest


def verify(manifest):
    out = Path(manifest['out'])
    for name, item in manifest['inputs'].items():
        if digest(item['path']) != item['sha256']:
            raise ValueError('frozen input changed: ' + name)
    for relative, expected in manifest['source_hashes'].items():
        if digest(out / relative) != expected:
            raise ValueError('frozen transfer source changed: ' + relative)
    for relative, expected in manifest['fcp_source_hashes'].items():
        if digest(Path(manifest['fcp_source']) / relative) != expected:
            raise ValueError('frozen neural source changed: ' + relative)
    if digest(out / 'folds.parquet') != manifest['folds_sha256']:
        raise ValueError('frozen fold mapping changed')
    spec = importlib.util.spec_from_file_location('fcp_data_contract', out / 'executor/queue_api.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    api.verify_data_inputs(Path(manifest['fcp_source']), manifest['data_inputs'])
    for name, expected in manifest['runtime_versions'].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError('runtime dependency changed: ' + name)


def verify_worker(manifest_path, source_kind, execution_file):
    import casmi
    manifest = json.loads(manifest_path.read_text())
    verify(manifest)
    source = Path(manifest[source_kind]) / 'src'
    if Path(casmi.__file__).resolve().parent.parent != source.resolve():
        raise ValueError('worker imported different casmi source')
    relative = str(Path(execution_file).resolve().relative_to(Path(manifest['out'])))
    if manifest['source_hashes'].get(relative) != digest(execution_file):
        raise ValueError('worker execution file is not the frozen source')
    return manifest


def stages(manifest):
    out = Path(manifest['out'])
    inputs = manifest['inputs']
    for name in ('control', 'query'):
        yield f'export-{name}', Path(manifest['fcp_source']), [str(out / 'executor/peak_export.py'),
            '--checkpoint', inputs[name + '_checkpoint']['path'], '--candidates', inputs['shortlist']['path'],
            '--queries', inputs['queries']['path'], '--spectra', str(Path(manifest['fcp_source']) / 'data/corpus/spectra_store'),
            '--molstore', str(out / 'cache/molstore'), '--out', manifest['evidence'][name]['directory'], '--manifest', str(out / 'manifest.json')]
    for name in ('v2', 'control', 'query'):
        common = [str(out / 'executor/transfer_readout.py'),
            '--pool', inputs['pool']['path'], '--rerank', inputs['stage1']['path'], '--queries', inputs['queries']['path'],
            '--scores', manifest['evidence'][name]['scores'], '--peaks', manifest['evidence'][name]['directory'],
            '--folds', str(out / 'folds.parquet'), '--out', str(out / 'readouts' / name), '--manifest', str(out / 'manifest.json')]
        for excluded in [(f,) for f in range(5)] + [(f, g) for f in range(5) for g in range(f + 1, 5)]:
            label = '-'.join(map(str, excluded))
            yield f'readout-{name}-exclude-{label}', Path(manifest['rank_source']), [*common, '--exclude', *map(str, excluded)]
        yield f'readout-{name}-predict', Path(manifest['rank_source']), [*common, '--predict-only']
    for system in SYSTEMS:
        for fit in range(8):
            for outer in range(5):
                yield f'rank-{system}-{fit}-{outer}', Path(manifest['rank_source']), [str(out / 'executor/transfer_rank.py'),
                    '--manifest', str(out / 'manifest.json'), '--system', system, '--fit', str(fit), '--outer', str(outer)]
    yield 'report', Path(manifest['rank_source']), [str(out / 'executor/transfer_report.py'), '--manifest', str(out / 'manifest.json')]


def launch(manifest, readiness):
    out = Path(manifest['out'])
    ready = json.loads(readiness.read_text())
    if ready.get('manifest_sha256') != digest(out / 'manifest.json') or ready.get('correctness_passed') is not True or ready.get('full_shape_profile_passed') is not True:
        raise ValueError('matching reviewed GPU correctness/full-shape readiness required')
    verify(manifest)
    spec = importlib.util.spec_from_file_location('fcp_queue_api', out / 'executor/queue_api.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    path = out / 'journal.json'
    journal = json.loads(path.read_text()) if path.exists() else {'jobs': {}}
    for name, cwd, arguments in stages(manifest):
        verify(manifest)  # shared data can change during a multi-session queue chain
        journal.update(status='running', active_stage=name)
        write(path, journal)
        stage = journal['jobs'].setdefault(name, {'sessions': []})
        while True:
            if not stage['sessions'] or stage['sessions'][-1].get('exit_code') == 75:
                verify(manifest)
                session = len(stage['sessions'])
                response = subprocess.run(['mlq', 'submit', '--json', '--memory', declared(manifest, 'the manifest'),
                    '--name', f'fcp-transfer-{name}-{session}',
                    '--idempotency-key', f'{digest(out / "manifest.json")}:{name}:{session}', '--cpus', '4',
                    '--time-limit', '29m', '--cwd', str(cwd), '--env', 'PYTHONPATH=' + str(cwd / 'src'),
                    '--env', 'POLARS_MAX_THREADS=4', '--env', 'OMP_NUM_THREADS=4',
                    '--env', 'TORCHINDUCTOR_COMPILE_THREADS=2', '--env', 'PYTHONUNBUFFERED=1',
                    '--', manifest['python'], *arguments],
                    check=True, capture_output=True, text=True)
                stage['sessions'].append({'job_id': api.job_id(json.loads(response.stdout))})
                write(path, journal)
                print(json.dumps({'stage': name, **stage['sessions'][-1]}), flush=True)
            entry = stage['sessions'][-1]
            if 'exit_code' not in entry:
                entry['exit_code'] = api.follow(entry['job_id'])
                write(path, journal)
            if entry['exit_code'] == 75:
                if not name.startswith('export-') and (not name.startswith('readout-') or '-exclude-' not in name):
                    raise RuntimeError('unexpected continuation exit from ' + name)
                continue
            if entry['exit_code'] != 0:
                raise RuntimeError('transfer stage failed: ' + name)
            break
    journal['status'] = json.loads((out / 'report_complete.json').read_text())['status']
    journal.pop('active_stage', None)
    write(path, journal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/tmp/fcp_transfer')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--readiness', type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = freeze(args.out)
        if args.launch:
            if args.readiness is None:
                raise ValueError('--launch requires --readiness')
            launch(manifest, args.readiness)


if __name__ == '__main__':
    main()
