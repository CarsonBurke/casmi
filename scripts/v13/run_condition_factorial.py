"""Prepare and launch immutable development interventions in resumable mlq sessions.

Preparation is CPU provenance work. Submission is explicit; this runner never
modifies baseline snapshots or sends external notifications.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from run import Coordinator


def atomic(path: Path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    temp.replace(path)


def command(args, prepare=False):
    cmd = [str(args.python.resolve()), '-m', 'casmi.denovo.condition_factorial']
    for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'embeddings', 'out'):
        cmd += ['--' + name, str(getattr(args, name).resolve())]
    cmd += ['--sample-batch', str(args.sample_batch), '--session-minutes', '25']
    if args.empty_cells:
        cmd += ['--empty-cells']
    if prepare:
        cmd += ['--prepare']
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'embeddings', 'out', 'source'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--python', type=Path, default=Path(sys.executable))
    p.add_argument('--sample-batch', type=int, default=4096)
    p.add_argument('--empty-cells', action='store_true')
    p.add_argument('--submit', action='store_true', help='explicitly submit and follow queued sessions')
    p.add_argument('--after-success', type=int, help='required successful queued CUDA correctness/preparation certificate job')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = ['env', f'PYTHONPATH={args.source.resolve()}/src', 'POLARS_MAX_THREADS=8']
    subprocess.run(env + command(args, prepare=True), cwd=args.source, check=True)
    launch = ['mlq', 'submit', '--json', '--name', 'v13-development-fixed-context',
              '--max-parallel-runs', '1', '--time-limit', '29m', '--cwd', str(args.source.resolve())]
    # A reviewable command is always prepared, even when no submissions authorized.
    atomic(args.out / 'launch.json', {'command': launch + ['--'] + env + command(args),
           'certificate_command': env + command(args) + ['--certify'],
           'correctness_dependency_required': True, 'scope': 'development diagnostic; no outer selection'})
    if not args.submit:
        return
    subprocess.run(env + command(args) + ['--verify-certificate'], cwd=args.source, check=True)
    if args.after_success is None:
        raise ValueError('submission requires --after-success full-budget CUDA correctness/preparation job')
    journal = args.out / 'jobs.json'
    jobs = json.loads(journal.read_text()) if journal.exists() else []
    key = hashlib.sha256(str(args.out.resolve()).encode()).hexdigest()
    index = 0
    while not (args.out / 'complete.json').exists():
        if index < len(jobs):
            job = jobs[index]
        else:
            cmd = launch + ['--idempotency-key', f'v13-condition-{key}-{index}',
                            '--after-success', str(args.after_success)]
            job = Coordinator.queue_json(cmd + ['--'] + env + command(args))['id']
            jobs.append(job)
            atomic(journal, jobs)
        while True:
            # Queue follow yields regularly; scientific errors stop, never auto-retry.
            with suppress(subprocess.TimeoutExpired):
                subprocess.run(['mlq', 'follow', str(job), '--timeout', '50s'], timeout=60, check=False)
            state = Coordinator.queue_json(['mlq', 'show', str(job), '--json'])['state']
            if state == 'succeeded':
                break
            if state in ('failed', 'cancelled', 'skipped'):
                raise RuntimeError(f'condition diagnostic job {job} {state}; inspect before retry')
        index += 1


if __name__ == '__main__':
    main()
