"""Dispatch frozen transfer workers onto GPU queue or bounded CPU scopes.

The packet's scientific worker sources and recipes are unchanged. The operator
requested CPU-only work outside the machine's single GPU queue lease.
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import subprocess
from pathlib import Path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def launch(manifest, readiness):
    out = Path(manifest['out'])
    lock = (out / 'coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    api = module(out / 'executor/coordinator.py', 'fcp_scientific_packet')
    queue = module(out / 'executor/queue_api.py', 'fcp_gpu_queue')
    ready = json.loads(readiness.read_text())
    if (ready.get('manifest_sha256') != api.digest(out / 'manifest.json')
            or ready.get('correctness_passed') is not True or ready.get('full_shape_profile_passed') is not True):
        raise ValueError('reviewed full-shape readiness is required')
    for path, expected in ready['evidence_sha256'].items():
        if api.digest(path) != expected:
            raise ValueError('readiness evidence changed: ' + path)
    journal_path = out / 'journal.json'
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {'jobs': {}}
    journal['dispatch_policy'] = {'executor_sha256': api.digest(Path(__file__)),
        'gpu': 'mlq normal priority, 8 CPUs, controlled admission, hard29m',
        'cpu': 'systemd scope, 4-core quota, 12G memory, no swap, nice10, hard29m'}
    for stage, cwd, arguments in api.stages(manifest):
        api.verify(manifest)
        journal.update(status='running', active_stage=stage)
        entries = journal['jobs'].setdefault(stage, {'sessions': []})['sessions']
        cpu = stage.startswith('rank-') or stage == 'report'
        while True:
            if not entries or entries[-1].get('exit_code') == 75:
                ordinal = len(entries)
                if cpu:
                    logs = out / 'cpu_logs'
                    logs.mkdir(exist_ok=True)
                    unit = f'fcp-v3-{stage}-{ordinal}'
                    entries.append({'execution': 'cpu_scope', 'unit': unit,
                        'stdout': str(logs / f'{unit}.stdout'), 'stderr': str(logs / f'{unit}.stderr')})
                else:
                    response = subprocess.run(['mlq', 'submit', '--json', '--memory', declared(manifest, 'the manifest'),
                        '--name', f'fcp-transfer-{stage}-{ordinal}',
                        '--idempotency-key', f'{api.digest(out / "manifest.json")}:{stage}:{ordinal}',
                        '--cpus', '4', '--time-limit', '29m', '--cwd', str(cwd),
                        '--env', 'PYTHONPATH=' + str(cwd / 'src'), '--env', 'POLARS_MAX_THREADS=4',
                        '--env', 'OMP_NUM_THREADS=4', '--env', 'TORCHINDUCTOR_COMPILE_THREADS=2',
                        '--env', 'PYTHONUNBUFFERED=1', '--', manifest['python'], *arguments],
                        check=True, capture_output=True, text=True)
                    entries.append({'execution': 'mlq_gpu', 'job_id': queue.job_id(json.loads(response.stdout))})
                api.write(journal_path, journal)
            entry = entries[-1]
            print(json.dumps({'stage': stage, **entry}), flush=True)
            if 'exit_code' not in entry:
                if cpu:
                    env = {**os.environ, 'PYTHONPATH': str(cwd / 'src'), 'POLARS_MAX_THREADS': '4',
                        'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'}
                    with Path(entry['stdout']).open('a') as stdout, Path(entry['stderr']).open('a') as stderr:
                        entry['exit_code'] = subprocess.run(['systemd-run', '--user', '--scope', '-q', '--unit', entry['unit'],
                            '-p', 'CPUQuota=400%', '-p', 'MemoryMax=12G', '-p', 'MemorySwapMax=0', '-p', 'IOWeight=10',
                            '-p', 'RuntimeMaxSec=1740', 'nice', '-n', '10', manifest['python'], *arguments],
                            cwd=cwd, env=env, stdout=stdout, stderr=stderr).returncode
                else:
                    entry['exit_code'] = queue.follow(entry['job_id'])
                api.write(journal_path, journal)
            if entry['exit_code'] == 75 and (stage.startswith('export-') or '-exclude-' in stage):
                continue
            if entry['exit_code'] != 0:
                raise RuntimeError(f'{stage} failed: {entry}')
            break
    journal['status'] = json.loads((out / 'report_complete.json').read_text())['status']
    journal.pop('active_stage', None)
    api.write(journal_path, journal)
