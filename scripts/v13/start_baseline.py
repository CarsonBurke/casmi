"""Certify successful queued inference proofs, then supervise the authorized baseline."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
from contextlib import suppress
from pathlib import Path

from run import Coordinator, queue_environment
from run_baseline import PHASES, ROOT, digest, require_active, save


def arguments(args):
    return [item for name in ('out', 'checkpoint', 'generator_source', 'certificate', 'bench',
                              'arrays', 'conditions', 'corpus', 'cache_dir', 'sample_batch')
            for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))]


def baseline_arguments(args):
    command = [str(ROOT / '.venv/bin/python'), str(Path(__file__).with_name('run_baseline.py')),
               *arguments(args), '--stop-after', args.stop_after]
    if args.notify_session:
        command += ['--notify-session', args.notify_session]
    for stage in args.retry_stage:
        command += ['--retry-stage', stage]
    return command


def certify(args):
    require_active(args.out)
    from baseline_adapter import verify_certificate

    required = [f'src/casmi/denovo/{name}.py' for name in
                ('model', 'tokens', 'sample', 'fast_decode', 'data', 'chemistry', 'evaluate')]
    required += ['src/casmi/transformer.py', 'src/casmi/chem.py', 'src/casmi/batchbuf.py']
    cert = {'checkpoint_sha256': digest(args.checkpoint),
            'source_files': {name: digest(args.generator_source / name) for name in required},
            'proof_jobs': [args.proof_job, args.preparation_job],
            'proof_artifacts': [{'job': args.preparation_job, 'path': str(args.preparation_report),
                                 'sha256': digest(args.preparation_report)}]}
    temporary = args.certificate.with_suffix('.pending.json')
    save(temporary, cert)
    verified = verify_certificate(temporary, args.checkpoint, args.generator_source)
    save(args.certificate, verified)
    temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'checkpoint', 'generator-source', 'certificate', 'bench', 'arrays',
                 'conditions', 'corpus', 'cache-dir', 'preparation-report'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--proof-job', type=int, required=True)
    parser.add_argument('--preparation-job', type=int, required=True)
    parser.add_argument('--sample-batch', type=int, default=4096)
    parser.add_argument('--notify-session')
    parser.add_argument('--stop-after', choices=PHASES, default='deployment')
    parser.add_argument('--certificate-only', action='store_true')
    parser.add_argument('--retry-certificate', action='store_true')
    parser.add_argument('--retry-stage', action='append', default=[])
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.certificate_only:
        certify(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    require_active(args.out)
    lock = (args.out / 'launcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = args.out / 'launch.json'
    command = [str(ROOT / '.venv/bin/python'), str(Path(__file__).resolve()), *arguments(args),
               '--proof-job', str(args.proof_job), '--preparation-job', str(args.preparation_job),
               '--preparation-report', str(args.preparation_report), '--certificate-only']
    binding = {'command': command, 'proof_jobs': [args.proof_job, args.preparation_job]}
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    if previous and previous['binding'] != binding:
        raise ValueError('baseline launcher already binds other proofs or arguments')
    state = previous or {'binding': binding}
    try:
        if args.retry_certificate and 'certificate_job' in state:
            old = Coordinator.queue_json(['mlq', 'show', str(state['certificate_job']), '--json'])
            if old['state'] not in ('failed', 'cancelled', 'skipped'):
                raise ValueError('certificate retry requires a terminal unsuccessful job')
            state.setdefault('certificate_history', []).append(state.pop('certificate_job'))
            state['certificate_attempt'] = state.get('certificate_attempt', 0) + 1
            save(marker, state)
        if 'certificate_job' not in state:
            key = digest(args.generator_source.parent / 'source.json')
            result = Coordinator.queue_json(['mlq', 'submit', '--json', '--name', 'v13-baseline-certificate',
                '--idempotency-key', f'v13-certificate-{args.proof_job}-{args.preparation_job}-{key}-attempt{state.get("certificate_attempt", 0)}',
                '--after-success', str(args.proof_job), '--after-success', str(args.preparation_job),
                '--cwd', str(ROOT), '--max-parallel-runs', '1', '--time-limit', '10m',
                *queue_environment(), '--', *command])
            state['certificate_job'] = result['id']
        state['status'] = 'waiting_for_inference_certificate'
        state.pop('error', None)
        save(marker, state)
        while True:
            require_active(args.out)
            with suppress(subprocess.TimeoutExpired):
                subprocess.run(['mlq', 'follow', str(state['certificate_job']), '--timeout', '50s'], timeout=60)
            result = Coordinator.queue_json(['mlq', 'show', str(state['certificate_job']), '--json'])
            if result['state'] == 'succeeded':
                break
            if result['state'] in ('failed', 'cancelled', 'skipped'):
                raise RuntimeError(f'inference certificate job {result["id"]} {result["state"]}; inspect its prerequisite proofs')
        state['status'] = 'running_baseline'
        require_active(args.out)
        state['stop_after'] = args.stop_after
        save(marker, state)
        subprocess.run(baseline_arguments(args), check=True)
        journal = json.loads((args.out / 'journal.json').read_text())
        state['status'] = journal['status']
        state['completed_phase'] = journal['completed_phase']
        save(marker, state)
    except Exception as error:
        state.update(status='stopped_error', error=str(error))
        save(marker, state)
        if args.notify_session:
            subprocess.run(['cagents', 'send', args.notify_session,
                            f'V13 baseline launcher {args.out} stopped: {error}. Inspect retained evidence and resume authorized work.'], check=False)
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
