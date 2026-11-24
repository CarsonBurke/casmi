"""Persistent bounded profiling, then the existing gated full-recipe executor."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from casmi.inverse.acquisition_storage import atomic_json
from casmi.inverse.provenance import checkpoint_storage_gate, file_digest, verify_data_inputs

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {'succeeded', 'failed', 'cancelled', 'canceled', 'skipped', 'held', 'blocked'}


def read(path):
    return json.loads(Path(path).read_text())


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def preparation_progress(path):
    if not path.exists():
        return ''
    value = read(path)
    measurable = {k: value.get(k) for k in ('shape', 'artifacts', 'data_inputs')}
    return hashlib.sha256(json.dumps(measurable, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--memory', help="each queued job's measured peak plus 25%%, e.g. 6G (required to queue)")
    args = ap.parse_args()
    out = args.out.resolve()
    lock = (out/'.bounded_controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = read(out/'source_manifest.json')
    snapshot = Path(source['snapshot'])
    repository = (snapshot/'runs').resolve().parent
    python = str(repository/'.venv/bin/python')
    journal_path = out/'bounded_state.json'
    journal = read(journal_path)
    controller_hash = file_digest(Path(__file__))
    if journal.get('controller_sha256', controller_hash) != controller_hash:
        raise ValueError('preserve prior controller state; controller source changed')
    journal['controller_sha256'] = controller_hash
    operational = out/'execute_operational.py'
    executor_hash = file_digest(operational)
    if journal.get('operational_executor_sha256', executor_hash) != executor_hash:
        raise ValueError('operational executor source changed')
    journal['operational_executor_sha256'] = executor_hash
    bound_paths = [out/'source_manifest.json', out/'protocol.json', out/'capacity_choice.json',
                   Path(source['training_capacity_report']), *(out/f'{arm}.json' for arm in ('control', 'alternatives'))]
    bindings = {str(p): file_digest(p) for p in bound_paths}
    if journal.get('input_bindings', bindings) != bindings:
        raise ValueError('controller inputs changed since launch')
    journal['input_bindings'] = bindings
    signature = hashlib.sha256(json.dumps({'source': source, 'configs': {
        arm: file_digest(out/f'{arm}.json') for arm in ('control', 'alternatives')},
        'protocol': file_digest(out/'protocol.json')}, sort_keys=True).encode()).hexdigest()
    if journal.get('signature', signature) != signature:
        raise ValueError('controller input signature changed')
    journal['signature'] = signature
    def save(status):
        journal['status'] = status
        atomic_json(journal_path, journal)
        print(json.dumps({'status': status, 'jobs': {k: [e['job_id'] for e in v] for k, v in journal['jobs'].items()}}), flush=True)
    def verify_source():
        if any(file_digest(Path(path)) != expected for path, expected in bindings.items()):
            raise ValueError('frozen configuration/protocol/support inputs changed')
        if file_digest(operational) != executor_hash:
            raise ValueError('operational executor changed')
        if file_digest(Path(__file__)) != controller_hash:
            raise ValueError('running controller source changed')
        for name, digest in source['file_sha256'].items():
            if file_digest(snapshot/name) != digest:
                raise ValueError(f'frozen source changed: {name}')
    def submit(name, command, cpu):
        verify_source()
        entries = journal['jobs'].setdefault(name, [])
        argv = ['mlq', 'submit', '--json', '--memory', declared(vars(args), '--memory'),
                '--idempotency-key', f'{signature}-{name}-{len(entries)+1}',
                '--name', f'inverse-fast-v3-{name}', '--cwd', str(snapshot), '--cpus', '2',
                '--priority', '11', '--time-limit', '2m', '--env', f'PYTHONPATH={snapshot}/src',
                '--env', 'OMP_NUM_THREADS=2', '--env', 'POLARS_MAX_THREADS=2',
                '--env', 'TORCHINDUCTOR_COMPILE_THREADS=2', '--env', 'PYTHONDONTWRITEBYTECODE=1',
                '--env', 'TMPDIR=/var/tmp']
        if cpu:
            argv += ['--env', 'CUDA_VISIBLE_DEVICES=']
        intention_key = f'{name}-{len(entries)+1}'
        intents = journal.setdefault('submission_intents', {})
        intent = intents.setdefault(intention_key, {'command': command,
            'before_progress': preparation_progress(out/f'prepared_{name.removeprefix("prepare-")}'/'preparation_state.json')})
        if intent['command'] != command:
            raise ValueError('pending submission command changed')
        save(f'submitting_{name}')
        response = json.loads(subprocess.check_output([*argv, '--', *command], text=True))
        job = response.get('id', response.get('jobId', response.get('job', {}).get('id')))
        entries.append({'job_id': job, 'command': command, 'cwd': str(snapshot),
                        'before_progress': intent['before_progress']})
        save(f'queued_{name}')
    def stage(name, command, cpu=False, preparation=False):
        while True:
            entries = journal['jobs'].get(name, [])
            if not entries:
                submit(name, command, cpu)
                entries = journal['jobs'][name]
            entry = entries[-1]
            if entry['command'] != command or Path(entry['cwd']) != snapshot:
                raise ValueError(f'queued command differs from frozen stage: {name}')
            while True:
                record = json.loads(subprocess.check_output(['mlq', 'show', str(entry['job_id']), '--json'], text=True))
                if record['state'] in TERMINAL:
                    break
                subprocess.run(['mlq', 'follow', str(entry['job_id']), '--timeout', '45s', '--no-hooks', '--no-checks'], check=False)
            entry['terminal'] = record
            save(f'finished_{name}_{record["state"]}')
            if record['state'] == 'succeeded':
                return record
            if record['state'] in ('cancelled', 'canceled', 'skipped', 'held', 'blocked'):
                raise RuntimeError(f'{name} stopped: {record["state"]}')
            last = record.get('attempts', [{}])[-1]
            timed = last.get('exitCode') == 3 or last.get('termSignal') in (9, 15)
            progress = preparation_progress(out/f'prepared_{name.removeprefix("prepare-")}'/'preparation_state.json')
            retry = timed and ((preparation and len(entries) < 6 and progress != entry.get('before_progress', ''))
                               or (not cpu and len(entries) < 2))
            if not retry:
                raise RuntimeError(f'{name} failed without another bounded useful retry')
            submit(name, command, cpu)
    save('validating_frozen_inputs')
    try:
        verify_source()
        sys.path.insert(0, str(snapshot/'scripts/inverse_architecture'))
        import benchmark_bounded as profiler
        import run as original
        capacity_report = read(source['training_capacity_report'])
        protocol = read(out/'protocol.json')
        original.verify_support_bindings(capacity_report, protocol, snapshot)
        if capacity_report['upstream_protocol_sha256'] != file_digest(out/'protocol.json'):
            raise ValueError('capacity audit binds a different development/exclusion protocol')
        capacity = original.capacity_choice(capacity_report, protocol)
        if capacity['status'] != 'selected' or capacity != read(out/'capacity_choice.json'):
            raise ValueError('capacity choice differs from complete frozen audits')
        proof = json.loads(subprocess.check_output(['mlq', 'show', str(source['correctness_job']), '--json'], text=True))
        if proof['state'] != 'succeeded':
            raise ValueError('numerical source correctness job did not succeed')
        old = Path(source['numerical_source'])
        for folder in ('src', 'scripts', 'tests'):
            for path in (old/folder).rglob('*'):
                if (path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'
                        and file_digest(path) != file_digest(snapshot/path.relative_to(old))):
                    raise ValueError('inherited correctness source differs from tested source')
        for arm in ('control', 'alternatives'):
            def phase_command(phase, result, arm=arm):
                return [python, 'scripts/inverse_architecture/benchmark_bounded.py', '--phase', phase,
                        '--config', str(out/f'{arm}.json'), '--prepared', str(out/f'prepared_{arm}'), '--out', str(result)]
            stage(f'prepare-{arm}', phase_command('prepare', out/f'preparation_{arm}.json'),
                  cpu=True, preparation=True)
            if read(out/f'prepared_{arm}'/'manifest.json')['status'] != 'complete':
                raise ValueError('CPU preparation did not complete')
            for phase in ('train', 'ranking'):
                stage(f'profile-{phase}-{arm}', phase_command(phase, out/f'{phase}_{arm}.json'))
            profiler.join(argparse.Namespace(prepared=out/f'prepared_{arm}', train_result=out/f'train_{arm}.json',
                                            ranking_result=out/f'ranking_{arm}.json', out=out/f'profile_{arm}.json'))
        ctl, alt = (read(out/f'profile_{arm}.json') for arm in ('control', 'alternatives'))
        for profile in (ctl, alt):
            verify_data_inputs(snapshot, profile['data_inputs'])
        previous = read(old.parent/'profile_control.json')
        if ctl['runtime_versions'] != previous['runtime_versions']:
            raise ValueError('runtime changed since numerical correctness evidence; fresh correctness required')
        verify_source()
        gate = original.feasibility(ctl, alt, capacity['capacity'])
        tested_correctness = {str(p.relative_to(old)): file_digest(p) for folder in ('src', 'scripts', 'tests')
                              for p in (old/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
        gate.update({'protocol_sha256': file_digest(out/'protocol.json'), 'source_hashes': ctl['source_hashes'],
                     'data_inputs': alt['data_inputs'], 'runtime_versions': ctl['runtime_versions'],
                     'tested_snapshot': str(snapshot), 'correctness_job': source['correctness_job'],
                     'correctness_source_hashes': tested_correctness,
                     'capacity_choice_sha256': file_digest(out/'capacity_choice.json'),
                     'profile_inputs': {arm: {'path': str(out/f'profile_{arm}.json'), 'sha256': file_digest(out/f'profile_{arm}.json')}
                                        for arm in ('control', 'alternatives')}})
        atomic_json(out/'feasibility.json', gate)
        if not gate['passes']:
            save('redesign_required_cost_or_coverage')
            return
        storage = checkpoint_storage_gate(repository, [Path(read(out/f'{arm}.json')['run_dir'])
                    for arm in ('control', 'alternatives')], initializing=not (out/'common_init.pt').exists())
        journal['storage_gate'] = storage
        if not storage['passes']:
            save('awaiting_checkpoint_storage')
            return
        verify_source()
        if not (out/'experiment.json').exists():
            stage('freeze-full-recipe', [python, 'scripts/inverse_architecture/freeze.py', '--out', str(out),
                                       '--tested-snapshot', str(snapshot)], cpu=True)
        save('executing_full_recipes')
        # The reviewed executor owns the 25-minute resumable sessions, disk checks,
        # matched initialization and complete seven-epoch exposure.
        subprocess.run([python, str(operational), str(out/'experiment.json')], check=True)
        save('full_recipe_execution_returned')
    except Exception as error:
        journal['error'] = str(error)
        save('blocked_with_evidence')
        raise


if __name__ == '__main__':
    main()
