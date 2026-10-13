"""Run a frozen development-generation diagnostic in resumable mlq sessions."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from contextlib import suppress
from pathlib import Path

from run import Coordinator


def atomic(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--execution', type=Path, required=True)
    parser.add_argument('--after', type=int, required=True)
    parser.add_argument('--notify-session', required=True)
    args = parser.parse_args()
    journal = args.out / 'jobs.json'
    jobs = json.loads(journal.read_text()) if journal.exists() else []
    root = args.execution.parents[3]
    session = 0
    try:
        while not (args.out / 'complete.json').exists():
            if session < len(jobs):
                job = jobs[session]
            else:
                key = hashlib.sha256(str(args.out.resolve()).encode()).hexdigest()
                cmd = ['mlq', 'submit', '--json', '--idempotency-key', f'v13-dev-{key}-{session}',
                       '--name', f'v13-dev-generation-{session}', '--max-parallel-runs', '1',
                       '--time-limit', '29m', '--cwd', str(args.source)]
                if session == 0:
                    cmd += ['--after-success', str(args.after)]
                cmd += ['--', 'env', f'PYTHONPATH={args.source}/src', 'POLARS_MAX_THREADS=8',
                        str(root / '.venv/bin/python'), '-m', 'casmi.denovo.dev_generation',
                        '--checkpoint', str(args.out / 'checkpoint.pt'), '--corpus', str(root / 'data/denovo/corpus'),
                        '--conditions', str(args.execution / 'conditions'), '--out', str(args.out),
                        '--session-minutes', '25']
                job = Coordinator.queue_json(cmd)['id']
                jobs.append(job)
                atomic(journal, jobs)
                print('development generation job', job, flush=True)
            while True:
                with suppress(subprocess.TimeoutExpired):
                    subprocess.run(['mlq', 'follow', str(job), '--timeout', '50s'], timeout=60)
                result = Coordinator.queue_json(['mlq', 'show', str(job), '--json'])
                if result['state'] == 'succeeded':
                    break
                if result['state'] in ('failed', 'cancelled', 'skipped'):
                    raise RuntimeError(f'development generation job {job} {result["state"]}')
                time.sleep(1)
            session += 1
        message = f'V13 development generation completed at {args.out}. Read TensorBoard and bound readout parquet; no-relative/known-formula diagnostic only. Training coordinator held; inspect generation and checkpoint curve before deciding continuation.'
    except Exception as error:
        message = f'V13 development generation at {args.out} stopped: {error}. Inspect job logs and resume authorized diagnostic; training coordinator held.'
        raise
    finally:
        subprocess.run(['cagents', 'send', args.notify_session, message], check=False)


if __name__ == '__main__':
    main()
