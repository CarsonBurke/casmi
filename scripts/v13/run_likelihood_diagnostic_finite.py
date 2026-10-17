#!/usr/bin/env python3
"""Single-attempt supervisor for the frozen1818-case likelihood panel.

The queue limit of 600 seconds starts termination escalation, not exact cessation.
An independent GNU timeout guard kills the isolated consumer group by 590 seconds
from this supervisor's early clock and survives supervisor death. Parent TERM at
587 seconds and KILL at 590 seconds provide additional containment. The remaining
10 seconds are reserved for interpreter startup and receipts. No jobs, retries,
resumes, recipe changes or model execution occur in the supervisor itself.
"""
# ruff: noqa: E402  # The clock deliberately precedes other imports.
import time

PROCESS_STARTED = time.monotonic()

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

MANIFEST_SHA256 = 'b5ed13966fd4a19a4ddae47c647121af46970f26f2e7a1af3383f39dc3b71671'
REQUEST_SHA256 = 'f84eee470ecd2b69864a57d9926345725b5a61a0a7576eff6de4f2466e4c9641'
CONSUMER_SHA256 = '89b0b6c85fb0429a58e58632f81157b7ee718ca78e95029dcc7b63a0157d1435'
GUARD_PATH = Path('/usr/bin/timeout')
GUARD_SHA256 = '3af64f366c2422870723a787b3912c0546927d16ed07ae2059431178e5ec503f'
SUPERVISOR_BYTES = Path(__file__).read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, value):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=path.name + '.partial-', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def wait_for_job_file(path, *, started, max_wait=5.):
    """Only handoff readiness may wait, inside the single total wall budget."""
    deadline = started + min(max_wait, 5.)
    while True:
        try:
            path.stat()
            return
        except FileNotFoundError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('expected submitter job ID file absent within startup5s') from None
            time.sleep(min(.02, remaining))


def load_command(manifest_path, job_path):
    manifest_bytes = manifest_path.read_bytes()
    if sha(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError('only the reviewed immutable b5ed1818 launch manifest is admitted')
    manifest = json.loads(manifest_bytes)
    if (manifest['request']['sha256'] != REQUEST_SHA256 or manifest['consumer']['sha256'] != CONSUMER_SHA256
            or manifest['future_model_execution_authorized'] is not False):
        raise ValueError('frozen request/consumer binding differs')
    request_bytes = Path(manifest['request']['path']).read_bytes()
    request = json.loads(request_bytes)
    if (sha(request_bytes) != REQUEST_SHA256
            or request['coverage']['scored_sequences_required'] != 1818):
        raise ValueError('complete frozen1818 panel required')
    if sha(Path(manifest['consumer']['path']).read_bytes()) != CONSUMER_SHA256:
        raise ValueError('frozen consumer source differs')
    job_bytes = job_path.read_bytes()  # No environment inspection; readiness wait happens before this read.
    job = json.loads(job_bytes)
    if type(job.get('job_id')) is not int or job['job_id'] <= 0 or job.get('manifest_sha256') != MANIFEST_SHA256:
        raise ValueError('submitter job ID must be positive and bound to the frozen manifest')
    argv = manifest['execution_argv_template']
    if argv.count('{QUEUED_JOB_ID}') != 1:
        raise ValueError('exact single job ID placeholder required')
    argv = [str(job['job_id']) if arg == '{QUEUED_JOB_ID}' else arg for arg in argv]
    return manifest, request, argv, job['job_id'], sha(job_bytes)


def validate_complete(output, request, job_id, root):
    bundle_path = output / 'scored_bundle.json'
    if not bundle_path.exists():
        raise ValueError('no durable complete score bundle; intermediate model progress is unknown')
    bundle_bytes = bundle_path.read_bytes()
    bundle = json.loads(bundle_bytes)
    binding = request['sources']['preparation']['likelihood_diagnostic.py']
    contract_path = root / binding['path']
    contract_bytes = contract_path.read_bytes()
    if sha(contract_bytes) != binding['sha256']:
        raise ValueError('frozen arithmetic validator changed')
    spec = importlib.util.spec_from_file_location('_finite_frozen_likelihood_contract', contract_path)
    contract = importlib.util.module_from_spec(spec)
    exec(compile(contract_bytes, str(contract_path), 'exec'), contract.__dict__)
    payload, receipt = bundle['payload'], bundle['execution_receipt']
    if receipt['queued_job_id'] != job_id or receipt['executor_sources']['consumer']['sha256'] != CONSUMER_SHA256:
        raise ValueError('completed result executor/job metadata differs')
    reproduced = contract.readout(request, payload, receipt)
    if len(payload['scores']) != 1818 or reproduced['status'] != 'complete_conditional_string_diagnostic':
        raise ValueError('full conditional diagnostic not complete')
    return {'status': reproduced['status'], 'completed_case_count': 1818,
            'bundle_sha256': sha(bundle_bytes),
            'scope': 'complete source-bound finite conditional teacher-forced STRING-panel descriptive result only'}


def guard_command(argv, deadline):
    if sha(GUARD_PATH.read_bytes()) != GUARD_SHA256:
        raise ValueError('reviewed GNU timeout executable changed')
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('no remaining independent watchdog budget before spawn')
    # No --foreground: timeout and all observed compiler descendants share the
    # isolated process group, independently killed even if our parent disappears.
    return [str(GUARD_PATH), '--signal=KILL', f'{remaining:.6f}s', *argv]


def signal_group(pid, value):
    try:
        os.killpg(pid, value)
        return True
    except ProcessLookupError:
        return False


def bounded_validation(validator, output, deadline):
    """Bound pure result admission too; leave margin before outer escalation."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('post-child validation budget exhausted')
    def expired(_signal, _frame):
        raise TimeoutError('post-child validation budget exhausted')
    previous_handler = signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        value = validator(output)
        if time.monotonic() >= deadline:
            raise TimeoutError('post-child validation finished after deadline')
        return value
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def supervise(argv, receipts, output, metadata, validator, *, started, budget=590., grace=3., prepared=False):
    """Own only this isolated child group. Small budgets exist solely for CPU fixtures."""
    if budget <= grace or grace <= 0 or budget > 590 or grace > 3:
        raise ValueError('internal budget<=590s with positive grace<=3s required')
    if not prepared:
        receipts.mkdir(parents=True, exist_ok=False)
    metadata = {**metadata, 'numerical_admission': 'INDETERMINATE_UNMEASURED_FULL_FACTORIZED_CACHED_PARITY'}
    publish(receipts / 'started.json', {**metadata, 'status': 'starting_single_attempt',
        'internal_budget_seconds': budget, 'termination_grace_seconds': grace,
        'watchdog_executable': {'path': str(GUARD_PATH), 'sha256': GUARD_SHA256},
        'scheduler_configured_time_limit_seconds': 600,
        'scheduler_limit_scope': 'begins escalation; independent GNU watchdog supplies cessation margin', 'argv': argv})
    child, timed_out, error, validation = None, False, None, None
    try:
        if time.monotonic() >= started + budget - grace:
            raise TimeoutError('startup/admission consumed execution budget before child launch')
        with (receipts / 'stdout.log').open('xb') as stream:
            watchdog_argv = guard_command(argv, started + budget)
            child = subprocess.Popen(watchdog_argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            publish(receipts / 'runtime.json', {'status': 'child_started', 'pid': child.pid, 'process_group': child.pid,
                'elapsed_seconds_at_spawn': time.monotonic() - started, 'watchdog_argv': watchdog_argv,
                'watchdog_executable_sha256': GUARD_SHA256, 'watchdog_target_elapsed_seconds': budget,
                'watchdog_scope': 'isolated group survives supervisor death; SIGKILL before outer scheduler escalation'})
            remaining = max(0., started + budget - grace - time.monotonic())
            try:
                child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
                signal_group(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=max(0., started + budget - time.monotonic()))
                except subprocess.TimeoutExpired:
                    signal_group(child.pid, signal.SIGKILL)
                    child.wait(timeout=1.)
            finally:
                # Also reap compiler descendants left after a normally exiting child.
                signal_group(child.pid, signal.SIGKILL)
            publish(receipts / 'child_exit.json', {'returncode': child.returncode, 'timed_out': timed_out,
                'elapsed_seconds': time.monotonic() - started, 'own_process_group_kill_requested': True})
        if not timed_out and child.returncode == 0:
            if time.monotonic() >= started + budget:
                raise TimeoutError('no remaining internal budget for result admission')
            validation = bounded_validation(validator, output, started + budget - .1)
    except Exception as failure:
        error = type(failure).__name__ + ': ' + str(failure)
        timed_out = timed_out or isinstance(failure, TimeoutError)
        if child is not None:
            signal_group(child.pid, signal.SIGKILL)
            try:
                child.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                error += '; child reap exceeded reserved1s'
        if not (receipts / 'child_exit.json').exists():
            publish(receipts / 'child_exit.json', {'returncode': child.returncode if child else None,
                'timed_out': timed_out, 'elapsed_seconds': time.monotonic() - started})
    if time.monotonic() >= started + budget:
        timed_out = True
        error = error or 'TimeoutError: internal budget exhausted before terminal publication'
    admitted = validation is not None and error is None and not timed_out
    status = ('complete_conditional_string_diagnostic' if admitted else
              'timed_out_indeterminate' if timed_out or (error and error.startswith('TimeoutError:')) else
              'failed_indeterminate')
    terminal = {**metadata, 'status': status, 'elapsed_seconds': time.monotonic() - started,
        'child_returncode': child.returncode if child is not None else None, 'timed_out': timed_out,
        'error': error, 'validation': validation, 'attempts': 1, 'retry_resume_downsize': False,
        'completed_case_count': 1818 if admitted else None,
        'partial_completion_scope': 'complete durable bundle admitted' if admitted else
            'incomplete/indeterminate; unpublished intermediate case count unknown; all partial files/logs retained',
        'output_files_present': [name for name in ('scored_bundle.json', 'scores.json', 'execution_receipt.json',
            'readout.json', 'score_likelihood_diagnostic.py') if (output / name).is_file()],
        'output_listing_scope': 'known frozen consumer outputs only; all other partial files retained without recursive enumeration',
        'factorized_full_forward_numerical_equivalence': 'UNPROVEN', 'cached_decode_score_equivalence': 'UNPROVEN',
        'full_cached_search_conclusion': 'indeterminate', 'conditional_tf_descriptive_admitted': admitted}
    publish(receipts / 'terminal.json', terminal)
    return terminal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--supervisor-sha256', required=True)
    p.add_argument('--job-id-file', type=Path, required=True)
    p.add_argument('--receipt-dir', type=Path, required=True)
    p.add_argument('--execution-authorized', action='store_true')
    args = p.parse_args()
    if not sys.dont_write_bytecode or not args.execution_authorized:
        p.error('python -B and separate explicit execution authority required')
    if sha(SUPERVISOR_BYTES) != args.supervisor_sha256 or Path(__file__).read_bytes() != SUPERVISOR_BYTES:
        p.error('reviewed frozen supervisor source required')
    manifest_bytes = args.manifest.read_bytes()
    if sha(manifest_bytes) != MANIFEST_SHA256:
        p.error('only the reviewed immutable b5ed1818 launch manifest is admitted')
    manifest = json.loads(manifest_bytes)
    output = Path(manifest['fresh_output_path'])
    receipts = args.receipt_dir.resolve()
    protected = (args.manifest.resolve().parent, Path(manifest['request']['path']).parent,
                 Path(manifest['source_root']) / manifest['runtime']['runtime_root'],
                 (Path(manifest['source_root']) / manifest['parent_protocol']['path']).parent)
    if (output.exists() or receipts.exists() or receipts.is_relative_to(output) or output.is_relative_to(receipts)
            or any(receipts.is_relative_to(folder) for folder in protected)):
        p.error('fresh separate receipt/output directories outside frozen packets required')
    receipts.mkdir(parents=True, exist_ok=False)
    publish(receipts / 'admission_started.json', {'manifest_sha256': MANIFEST_SHA256,
        'status': 'validating_single_attempt', 'numerical_admission': 'INDETERMINATE_UNMEASURED_FULL_FACTORIZED_CACHED_PARITY',
        'scheduler_configured_time_limit_seconds': 600,
        'scheduler_limit_scope': 'begins escalation; independent GNU watchdog supplies cessation margin', 'elapsed_seconds': time.monotonic() - PROCESS_STARTED})
    try:
        wait_for_job_file(args.job_id_file.resolve(), started=PROCESS_STARTED)
        manifest, request, argv, job_id, job_sha = load_command(args.manifest.resolve(), args.job_id_file.resolve())
    except Exception as failure:
        terminal = {'status': 'admission_failed_indeterminate', 'error': type(failure).__name__ + ': ' + str(failure),
            'child_started': False, 'attempts': 1, 'retry_resume_downsize': False,
            'numerical_admission': 'INDETERMINATE_UNMEASURED_FULL_FACTORIZED_CACHED_PARITY',
            'elapsed_seconds': time.monotonic() - PROCESS_STARTED, 'conditional_tf_descriptive_admitted': False}
        publish(receipts / 'started.json', terminal)
        publish(receipts / 'child_exit.json', {'child_started': False, 'returncode': None})
        publish(receipts / 'terminal.json', terminal)
        print(json.dumps(terminal, sort_keys=True))
        raise SystemExit(1) from failure
    metadata = {'manifest_sha256': MANIFEST_SHA256, 'request_file_sha256': REQUEST_SHA256,
        'consumer_sha256': CONSUMER_SHA256, 'supervisor_sha256': args.supervisor_sha256,
        'queued_job_id': job_id, 'job_id_file_sha256': job_sha, 'coverage': request['coverage'],
        'model_execution_authorized': True, 'authority_scope': 'separate one-full-panel600s authority; no B1 continuation',
        'model_method': 'native BF16 compiled factorized_teacher_forced; no fallback',
        'resource_forecast_scope': 'CPU operation/static tensor forecast and historical timings; cold completion not guaranteed'}
    terminal = supervise(argv, receipts, output, metadata,
        lambda out: validate_complete(out, request, job_id, Path(manifest['source_root'])), started=PROCESS_STARTED, prepared=True)
    print(json.dumps(terminal, sort_keys=True))
    raise SystemExit(0 if terminal['conditional_tf_descriptive_admitted'] else 1)


if __name__ == '__main__':
    main()
