"""Recover durable chemical cache preparation in a bounded CPU resource scope.

Worker source, chemistry and quality recipes stay frozen. This changes only CPU
session scheduling; cancellation history is retained in the existing journal.
The machine's single mlq lease is reserved for GPU work after operator coordination.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
from pathlib import Path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--resume-cancelled', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    out, root = args.out.resolve(), args.root.resolve()
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    api = load(out / 'executor/coordinator.py', 'fcp_bound_transfer')
    queue = load(out / 'executor/queue_api.py', 'fcp_bound_queue')
    lock = (out / 'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = out / 'execution.json'
    state = json.loads(state_path.read_text())
    state.setdefault('resource_policy_history', []).append(state.get('cpu_recovery_policy', {}))
    state['cpu_recovery_policy'] = {'execution': 'systemd_cpu_scope', 'soft_seconds': 1380,
        'hard_seconds': 1740, 'workers': 4, 'blas_threads': 1, 'cpu_quota': '200%',
        'memory_max': '4G', 'nice': 10, 'executor_sha256': api.digest(Path(__file__))}
    state.pop('error', None)
    helper, cache = out / 'executor/transfer_cache.py', out / 'cache'
    commands = {'cache-prepare': [helper, 'prepare-session', '--candidates', manifest['inputs']['shortlist']['path'],
        '--out', cache, '--sources', root / 'data/molstore/eval_v2_shortlist', root / 'data/molstore/fcp_dev',
        root / 'data/molstore/corpus', root / 'data/molstore/val_isomer', '--corpus-structures',
        manifest['inputs']['corpus_structures']['path'], '--workers', '4', '--shard-size', '512',
        '--session-seconds', '1380'], 'cache-merge': [helper, 'merge-session', '--out', cache, '--session-seconds', '1380']}
    for stage, command in commands.items():
        entries = state['jobs'].setdefault(stage, [])
        while not entries or entries[-1].get('exit_code') != 0:
            api.verify(manifest)
            if entries and entries[-1].get('exit_code') not in (None, 75, 143):
                raise RuntimeError(f'{stage} has an undiagnosed failure; refusing to hide it')
            if entries and entries[-1].get('exit_code') == 143 and not args.resume_cancelled:
                raise RuntimeError('explicit --resume-cancelled required')
            if not entries or 'exit_code' in entries[-1]:
                unit = f'fcp-v3-{stage}-{len(entries)}'
                logs = out / 'cpu_logs'
                logs.mkdir(exist_ok=True)
                entries.append({'execution': 'cpu_scope', 'unit': unit,
                    'stdout': str(logs / f'{unit}.stdout'), 'stderr': str(logs / f'{unit}.stderr')})
            entry = entries[-1]
            state.update(status=stage, active_job=entry.get('job_id'), active_cpu_scope=entry.get('unit'))
            api.write(state_path, state)
            print(json.dumps({'stage': stage, **entry}), flush=True)
            if 'job_id' in entry:
                entry['exit_code'] = queue.follow(entry['job_id'])
            else:
                env = {**os.environ, 'PYTHONPATH': str(Path(manifest['fcp_source']) / 'src'),
                       'POLARS_MAX_THREADS': '8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                       'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': ''}
                with Path(entry['stdout']).open('a') as stdout, Path(entry['stderr']).open('a') as stderr:
                    entry['exit_code'] = subprocess.run(['systemd-run', '--user', '--scope', '-q',
                        '--unit', entry['unit'], '-p', 'CPUQuota=200%', '-p', 'MemoryMax=4G',
                        '-p', 'MemorySwapMax=0', '-p', 'IOWeight=10', '-p', 'RuntimeMaxSec=1740',
                        'nice', '-n', '10', manifest['python'], *map(str, command)],
                        cwd=manifest['fcp_source'], env=env, stdout=stdout, stderr=stderr).returncode
            api.write(state_path, state)
            if entry['exit_code'] not in (0, 75):
                raise RuntimeError(f'{stage} stopped: {entry}, exit {entry["exit_code"]}')
    fcntl.flock(lock, fcntl.LOCK_UN)
    if args.prepare_only:
        return
    subprocess.run([manifest['python'], str(out / 'executor/transfer_execute.py'), '--root', str(root), '--out', str(out),
        '--posterior-job', '13526', '--readout-job', '13533', '--readout-check',
        str(root / 'data/tmp/fcp_transfer/readout_check_v2/transfer_check.py'), '--source-review',
        str(out / 'source_review.json')], check=True)


if __name__ == '__main__':
    main()
