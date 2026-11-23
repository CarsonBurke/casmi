#!/usr/bin/env python3
"""Journaled acquisition contrast coordinator. Mark reviewed source ready, then run.

No ML executes in this process. Every substantial CPU/GPU stage uses a serial mlq lease.
Each extraction/training session retains the full recipe and releases its lease after 25m.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def workflow(root=ROOT):
    path = root / 'scripts/inverse_architecture/acquisitions.py'
    spec = importlib.util.spec_from_file_location('acquisition_pipeline_workflow', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def command_json(command):
    return json.loads(subprocess.run(command, check=True, text=True, capture_output=True).stdout)


def await_job(job):
    while True:
        status = command_json(['mlq', 'show', str(job), '--json'])
        if status['state'] == 'succeeded':
            return status
        if status['state'] in {'failed', 'canceled', 'cancelled', 'held', 'skipped', 'blocked'}:
            raise RuntimeError(f"mlq job {job} cannot continue: {status['state']}")
        print(json.dumps({'waiting_job': job, 'state': status['state']}), flush=True)
        time.sleep(30)


def freeze_snapshot(snapshot, files, api):
    """Copy reviewed source immediately; later work uses this immutable execution tree."""
    if snapshot.exists():
        if workflow(snapshot).source_binding() != files:
            raise ValueError('existing execution snapshot differs from reviewed source')
        return
    staging = snapshot.with_name(snapshot.name + '.staging')
    if staging.exists():
        shutil.rmtree(staging)  # only this coordinator's uncommitted snapshot
    staging.mkdir(parents=True)
    shutil.copytree(ROOT / 'src', staging / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'scripts/inverse_architecture', staging / 'scripts/inverse_architecture',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'configs/inverse_architecture', staging / 'configs/inverse_architecture')
    (staging / 'tests').mkdir()
    shutil.copyfile(ROOT / 'tests/test_inverse_acquisitions.py', staging / 'tests/test_inverse_acquisitions.py')
    shutil.copyfile(ROOT / 'tests/test_inverse_acquisition_storage.py', staging / 'tests/test_inverse_acquisition_storage.py')
    shutil.copyfile(ROOT / 'tests/test_inverse_scoring_context.py', staging / 'tests/test_inverse_scoring_context.py')
    shutil.copyfile(ROOT / 'tests/conftest.py', staging / 'tests/conftest.py')
    os.symlink(ROOT / 'data', staging / 'data', target_is_directory=True)
    os.symlink(ROOT / 'runs', staging / 'runs', target_is_directory=True)
    if files != api.source_binding() or files != workflow(staging).source_binding():
        raise ValueError('source changed while freezing; staging preserved')
    staging.rename(snapshot)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mark-ready', action='store_true', help='bind reviewed source; does not launch any work')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--priority', type=int, help='operational mlq priority for every submitted stage; persisted in the journal')
    parser.add_argument('--journal', type=Path, default=ROOT / 'data/inverse_architecture/acquisition_pipeline.json')
    parser.add_argument('--population-job', type=int, default=12586)
    parser.add_argument('--correctness-job', type=int, default=12589)
    parser.add_argument('--context-correctness-job', type=int, help='successful independent CUDA context parity prerequisite')
    parser.add_argument('--context-source-manifest', type=Path, help='source manifest from the independent context proof snapshot')
    parser.add_argument('--prepared-score-cache', type=Path, help='reuse population row mappings with verified immutable cache provenance')
    parser.add_argument('--resume-evidence', type=Path, help='existing evidence; requires explicit numerical execution migration')
    parser.add_argument('--migration-from-snapshot', type=Path, help='immutable old scoring source for independent preflight oracle')
    parser.add_argument('--population', type=Path, default=ROOT / 'data/inverse_architecture/acquisition_population')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/inverse/v3_frag/best.pt')
    parser.add_argument('--baseline-config', type=Path, default=ROOT / 'runs/inverse/v3_frag/config.json')
    parser.add_argument('--recipe', type=Path, default=ROOT / 'configs/inverse_architecture/acquisitions.json')
    parser.add_argument('--disk-budget-bytes', type=int)
    parser.add_argument('--disk-reserve-bytes', type=int)
    parser.add_argument('--fit-artifact-bytes', type=int)
    parser.add_argument('--memory', help="each stage's measured peak plus 25%%, e.g. 6G (required to queue)")
    args = parser.parse_args()
    if args.mark_ready == args.run:
        parser.error('choose --mark-ready or --run')
    if args.run:
        journal = json.loads(args.journal.read_text())
        frozen_script = Path(journal['snapshot']) / 'scripts/inverse_architecture/acquisition_pipeline.py'
        if Path(__file__).resolve() != frozen_script.resolve():
            os.execv(sys.executable, [sys.executable, str(frozen_script), *sys.argv[1:],
                                     '--journal', str(args.journal.resolve())])
        ROOT = Path(journal['repository'])
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    journal_lock = args.journal.with_suffix('.json.lock').open('a')
    try:
        fcntl.flock(journal_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('this acquisition journal already has an active coordinator') from error
    api = workflow(Path(journal['snapshot'])) if args.run else workflow()
    if args.mark_ready:
        if args.journal.exists():
            parser.error('journal already exists; preserve it and use a new journal for a changed snapshot')
        if args.resume_evidence and (args.context_correctness_job is None or args.context_source_manifest is None):
            parser.error('migration requires --context-correctness-job and --context-source-manifest')
        if bool(args.resume_evidence) != bool(args.migration_from_snapshot):
            parser.error('--resume-evidence and --migration-from-snapshot must be supplied together')
        resources = api.policy(**{key: value for key, value in {
            'budget_bytes': args.disk_budget_bytes, 'reserve_bytes': args.disk_reserve_bytes,
            'fit_artifact_bytes': args.fit_artifact_bytes}.items() if value is not None})
        files = api.source_binding()
        identity = {'source_files': files, 'checkpoint': api.sha256(args.checkpoint),
                    'baseline_config': api.sha256(args.baseline_config), 'recipe': api.sha256(args.recipe),
                    'journal': str(args.journal.resolve()), 'resource_policy': resources,
                    'resume_evidence': str(args.resume_evidence.resolve()) if args.resume_evidence else None}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        snapshot = args.journal.parent / ('acquisition_snapshot_' + signature[:12])
        freeze_snapshot(snapshot, files, api)
        checkpoint = snapshot / 'baseline.pt'
        shutil.copyfile(args.checkpoint, checkpoint)
        if api.sha256(checkpoint) != api.sha256(args.checkpoint):
            raise ValueError('selected checkpoint changed while freezing')
        baseline_config = snapshot / 'baseline_config.json'
        shutil.copyfile(args.baseline_config, baseline_config)
        if api.sha256(baseline_config) != api.sha256(args.baseline_config):
            raise ValueError('baseline configuration changed while freezing')
        write_json(args.journal, {'state': 'source_ready', 'source_files': files, 'signature': signature,
                                 'snapshot': str(snapshot.resolve()), 'resource_policy': resources,
                                 'priority': args.priority if args.priority is not None else 0,
                                 'repository': str(ROOT),
                                 'recipe_sha256': api.sha256(args.recipe), 'checkpoint_sha256': api.sha256(args.checkpoint),
                                 'population_job': args.population_job, 'correctness_job': args.correctness_job,
                                 'context_correctness_job': args.context_correctness_job,
                                 'context_source_manifest': str(args.context_source_manifest.resolve()) if args.context_source_manifest else None,
                                 'context_source_manifest_sha256': api.sha256(args.context_source_manifest) if args.context_source_manifest else None,
                                 'prepared_score_cache': str(args.prepared_score_cache.resolve()) if args.prepared_score_cache else None,
                                 'population': str(args.population.resolve()),
                                 'resume_evidence': str(args.resume_evidence.resolve()) if args.resume_evidence else None,
                                 'migration_from_snapshot': str(args.migration_from_snapshot.resolve()) if args.migration_from_snapshot else None,
                                 'baseline_config': str(baseline_config),
                                 'baseline_config_sha256': api.sha256(baseline_config),
                                 'recipe': str(snapshot / args.recipe.resolve().relative_to(ROOT)),
                                 'checkpoint': str(checkpoint), 'events': []})
        print(f'Reviewed source ready: {args.journal}')
        return
    journal = json.loads(args.journal.read_text())
    if args.priority is not None:
        journal['priority'] = args.priority
        write_json(args.journal, journal)
    resources = api.resolve_policy(journal['resource_policy'], {
        'budget_bytes': args.disk_budget_bytes, 'reserve_bytes': args.disk_reserve_bytes,
        'fit_artifact_bytes': args.fit_artifact_bytes})
    args.recipe, args.checkpoint = Path(journal['recipe']), Path(journal['checkpoint'])
    args.baseline_config = Path(journal['baseline_config'])
    snapshot = Path(journal['snapshot'])
    api = workflow(snapshot)
    if journal['source_files'] != api.source_binding():
        raise ValueError('frozen reviewed execution snapshot changed')
    for key, path in (('recipe_sha256', args.recipe), ('checkpoint_sha256', args.checkpoint),
                      ('baseline_config_sha256', args.baseline_config)):
        if journal[key] != api.sha256(path):
            raise ValueError(f'reviewed {key} changed')
    if journal['state'] == 'complete':
        print(json.dumps({'state': 'complete', 'report': journal['report']}))
        return
    script = snapshot / 'scripts/inverse_architecture/acquisitions.py'
    python = ROOT / '.venv/bin/python'
    environment = f'PYTHONPATH={snapshot / "src"}'
    def stage(name, command, limit='29m'):
        if 'storage_plan' in journal:
            journal['storage_gate'] = api.check_space(journal['storage_plan'], Path(journal['evidence_directory']),
                                                       Path(journal['fit_directory']), resources)
            write_json(args.journal, journal)
        existing = next((e for e in journal['events'] if e['stage'] == name), None)
        if existing is None:
            key = f"inverse-acquisition-{journal['signature'][:12]}-{name}"
            result = command_json(['mlq', 'submit', '--json', '--memory', declared(vars(args), '--memory'),
                                   '--idempotency-key', key,
                                   '--name', 'acquisition-' + name, '--cwd', str(ROOT),
                                   '--priority', str(journal.get('priority', 0)), '--time-limit', limit,
                                   '--env', environment, '--', *map(str, command)])
            job = result.get('id', result.get('jobId', result.get('job', {}).get('id')))
            if job is None:
                raise ValueError(f'cannot identify submitted mlq job: {result}')
            existing = {'stage': name, 'job': job, 'submitted': time.time()}
            journal['events'].append(existing)
            journal['state'] = name
            write_json(args.journal, journal)
        status = await_job(existing['job'])
        existing['outcome'] = status['state']
        write_json(args.journal, journal)
    try:
        await_job(journal['population_job'])
        await_job(journal['correctness_job'])
        if journal.get('resume_evidence'):
            await_job(journal['context_correctness_job'])
            context_source_path = Path(journal['context_source_manifest'])
            if api.sha256(context_source_path) != journal['context_source_manifest_sha256']:
                raise ValueError('independent context proof manifest changed')
            context_source = json.loads(context_source_path.read_text())
            for name, digest in journal['source_files'].items():
                if (name.startswith('src/') or name == 'tests/test_inverse_scoring_context.py') and context_source.get(name) != digest:
                    raise ValueError(f'independent context CUDA proof differs from frozen execution source: {name}')
        proof_path = ROOT / 'data/inverse_architecture/acquisition_cuda_tests.json'
        proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
        if proof.get('source_files') != journal['source_files']:
            test_paths = [snapshot / 'tests/test_inverse_acquisitions.py', snapshot / 'tests/test_inverse_acquisition_storage.py']
            if not journal.get('resume_evidence'):
                test_paths.append(snapshot / 'tests/test_inverse_scoring_context.py')
            stage('frozen-correctness', [python, '-m', 'pytest', *test_paths, '-q'], '2m')
            proof = json.loads(proof_path.read_text())
        expected_checks = {f'{phase}-{arm}' for phase in ('gradient', 'capture')
                           for arm in ('set', 'independent', 'scalar')} | {'spectrum-tail'}
        if proof.get('source_files') != journal['source_files'] or set(proof.get('passed_cuda_checks', [])) != expected_checks:
            raise ValueError('CUDA correctness proof does not bind reviewed frozen source')
        population = Path(journal['population'])
        population_manifest = json.loads((population / 'population.json').read_text())
        migrating = bool(journal.get('resume_evidence'))
        if population_manifest.get('source_files') != journal['source_files'] and not migrating:
            population = args.journal.parent / ('acquisition_population_' + journal['signature'][:12])
            stage('frozen-population', [python, script, '--prepare', '--evidence', population,
                                        '--manifest', population / 'population.json', '--baseline-config', args.baseline_config, '--workers', '8'], '30m')
            population_manifest = json.loads((population / 'population.json').read_text())
        if population_manifest['source_files'] != journal['source_files'] and not migrating:
            raise ValueError('population eligibility snapshot does not match reviewed source')
        evidence = (Path(journal['resume_evidence']) if migrating else
                    args.journal.parent / ('acquisition_evidence_' + journal['signature'][:12]))
        if migrating:
            original = json.loads((evidence / 'extraction-binding.json').read_text())['binding']
            expected_inputs = {'checkpoint': api.sha256(args.checkpoint),
                               'queries': api.sha256(population / 'queries.parquet'),
                               'candidates': api.sha256(population / 'candidates.parquet'),
                               'manifest': api.sha256(population / 'population.json'),
                               'resource_policy': resources}
            if any(original.get(k) != value for k, value in expected_inputs.items()):
                raise ValueError('execution migration changes frozen population/checkpoint/resource identity')
        out = ROOT / 'runs/inverse' / ('acquisition_' + journal['signature'][:12])
        plan = population_manifest['storage_plan']
        journal['evidence_directory'], journal['fit_directory'] = str(evidence), str(out)
        journal['storage_plan'] = plan
        journal['storage_gate'] = api.check_space(plan, evidence, out, resources)
        write_json(args.journal, journal)
        resource_args = ['--disk-budget-bytes', str(resources['budget_bytes']),
                         '--disk-reserve-bytes', str(resources['reserve_bytes']),
                         '--fit-artifact-bytes', str(resources['fit_artifact_bytes'])]
        extraction = [python, script, '--extract', '--evidence', evidence, '--manifest', population / 'population.json',
                      '--queries', population / 'queries.parquet', '--candidates', population / 'candidates.parquet',
                      '--ckpt', args.checkpoint, '--workers', '8', '--session-minutes', '25',
                      '--out', out, *resource_args]
        cache = (Path(journal['prepared_score_cache']) if journal.get('prepared_score_cache') else
                 args.journal.parent / ('acquisition_score_cache_' + journal['signature'][:12]))
        if migrating:
            preflight = snapshot / 'scripts/inverse_architecture/extraction_preflight.py'
            benchmark = args.journal.parent / ('acquisition_preflight_' + journal['signature'][:12] + '.json')
            preflight_command = [python, preflight, '--cache', cache, '--evidence', evidence,
                                 '--queries', population / 'queries.parquet', '--candidates', population / 'candidates.parquet',
                                 '--checkpoint', args.checkpoint, '--old-snapshot', journal['migration_from_snapshot'],
                                 '--output', benchmark, '--seconds', '90']
            cache_session = journal.get('cache_session', 0)
            previous_rows = None
            while not (cache / 'progress.json').exists() or not json.loads((cache / 'progress.json').read_text()).get('complete'):
                stage(f'cache-prepare-{cache_session}', [*preflight_command, '--prepare-cache'], '2m')
                cache_progress = json.loads((cache / 'progress.json').read_text())
                prepared_rows = (cache_progress['rows'], len(cache_progress.get('completed_mapping_tables', [])),
                                 len(cache_progress.get('cache_inputs', {})))
                if previous_rows is not None and prepared_rows <= previous_rows:
                    raise ValueError('bounded full-population cache preparation made no progress')
                previous_rows = prepared_rows
                cache_session += 1
                journal['cache_session'] = cache_session
                write_json(args.journal, journal)
            extraction += ['--score-cache', cache]
            stage('execution-preflight-reference', [*preflight_command, '--phase', 'old'], '2m')
            stage('execution-preflight-optimized', [*preflight_command, '--phase', 'new'], '2m')
            performance = json.loads(benchmark.read_text())
            if not performance.get('passed') or not performance.get('performance_passed'):
                raise ValueError('independent fullshape extraction parity/performance gate failed; evidence remains old-bound')
            stage('execution-migration-validation', [*extraction, '--profile', '--validate-migration',
                                                    '--scorer-proof', benchmark, '--session-minutes', '1.5'], '2m')
            migration_proof = evidence / 'execution-migration-proof.json'
            proof = json.loads(migration_proof.read_text())
            if not proof.get('passed'):
                raise ValueError('durable evidence migration comparison failed; no resume')
            extraction += ['--migration-proof', migration_proof]
        existing_profile = evidence / 'extraction-profile.json'
        if not existing_profile.exists() or json.loads(existing_profile.read_text()).get('binding', {}).get('source') != journal['source_files']:
            stage('extraction-profile', [*extraction, '--profile', '--session-minutes', '1.5'], '2m')
        profile = json.loads((evidence / 'extraction-profile.json').read_text())
        if not profile.get('chunks'):
            raise ValueError('largest-chunk extraction profile did not complete')
        previous = journal.get('extraction_progress', -1)
        session = journal.get('extraction_session', 0)
        while not (evidence / 'manifest.json').exists():
            stage(f'extract-{session}', extraction)
            import numpy as np
            written = np.load(evidence / 'written.npy', mmap_mode='r')
            progress = int(written.sum())
            if progress <= previous:
                raise ValueError('extraction session made no new evidence progress; inspect preserved artifacts')
            previous = progress
            session += 1
            journal['extraction_progress'], journal['extraction_session'] = progress, session
            write_json(args.journal, journal)
        fit = [python, script, '--evidence', evidence, '--manifest', evidence / 'manifest.json', '--recipe', args.recipe,
               '--out', out, '--allow-upstream-contamination', '--session-minutes', '25', *resource_args]
        if not (out / 'profile.json').exists():
            stage('readout-profile', [*fit, '--profile'])
        cost = json.loads((out / 'profile.json').read_text())
        if any(value > 1.5 for value in cost['set_vs_independent_time_ratio'].values()):
            raise ValueError('readout cost gate failed; no neural fitting launched')
        previous = tuple(journal['fit_progress']) if 'fit_progress' in journal else None
        session = journal.get('fit_session', 0)
        while not (out / 'report.json').exists():
            stage(f'fit-{session}', fit)
            import torch
            checkpoint = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
            predictions = [(path.name, json.loads(path.read_text())['completed_queries'])
                           for path in sorted((out / 'prediction_progress').glob('*.json'))]
            progress = (checkpoint['arm_index'], checkpoint['epoch'], checkpoint['batch_start'],
                        json.dumps(predictions, sort_keys=True))
            if progress == previous:
                raise ValueError('readout session made no optimizer/exposure progress')
            previous = progress
            session += 1
            journal['fit_progress'], journal['fit_session'] = list(progress), session
            write_json(args.journal, journal)
        journal['state'] = 'complete'
        journal['report'] = str(out / 'report.json')
        journal['adoption'] = 'inconclusive; historical W1 chain, corrected nested system evaluation required'
        write_json(args.journal, journal)
        print(json.dumps({'state': 'complete', 'report': journal['report']}))
    except Exception as error:
        journal['state'] = 'failed'
        journal['error'] = str(error)
        write_json(args.journal, journal)
        raise


if __name__ == '__main__':
    main()
