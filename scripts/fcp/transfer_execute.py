"""Resume preparation, GPU contracts, and the frozen FCP stage-2 transfer chain.

This coordinator owns no compute lease. Every expensive operation uses mlq.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--posterior-job', type=int, required=True)
    parser.add_argument('--readout-job', type=int, required=True)
    parser.add_argument('--readout-check', type=Path, required=True)
    parser.add_argument('--source-review', type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    out = (args.out or ROOT / 'data/tmp/fcp_transfer_v3').resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    already_frozen = (out / 'manifest.json').exists()
    api = module(out / 'executor/coordinator.py' if already_frozen else ROOT / 'scripts/fcp/transfer.py', 'fcp_prepare')
    queue = module(out / 'executor/queue_api.py' if already_frozen else ROOT / 'scripts/run_fragment_pooling.py', 'fcp_queue')
    state_path = out / 'execution.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'jobs': {}}

    def phase(status, **values):
        state.update(status=status, **values)
        api.write(state_path, state)
        print(json.dumps({'status': status, **values}), flush=True)

    try:
        phase('waiting_for_preparation_contracts')
        for job in (args.posterior_job, args.readout_job):
            if queue.follow(job) != 0:
                raise RuntimeError(f'preparation job {job} did not succeed')
        review_path = out / 'source_review.json' if already_frozen else args.source_review
        review = json.loads(review_path.read_text())
        if review.get('passed') is not True or not review.get('independent_review'):
            raise ValueError('completed source review required before freezing')
        if not already_frozen:
            for path, expected in review['source_hashes'].items():
                if api.digest(path) != expected:
                    raise ValueError('reviewed source changed: ' + path)
            shutil.copy2(review_path, out / 'source_review.json')
        if not already_frozen:
            api = module(ROOT / 'scripts/fcp/transfer.py', 'fcp_prepare_final')
        manifest = api.freeze(out)
        api.verify(manifest)
        readout_path = ROOT / 'data/tmp/fcp_transfer/readout_gpu_check.json'
        readout = json.loads(readout_path.read_text())
        original_path = ROOT / 'data/tmp/fcp_transfer/manifest.json'
        original = json.loads(original_path.read_text())
        original_check = args.readout_check.resolve()
        def rank_tree(m):
            return {k: v for k, v in m['source_hashes'].items() if k.startswith('w1_source/src/')}
        if (readout.get('kind') != 'readout'
                or readout.get('manifest_sha256') != api.digest(original_path)
                or readout.get('tested_check_sha256') != api.digest(original_check)
                or original['runtime_versions'] != manifest['runtime_versions']
                or original['folds_sha256'] != manifest['folds_sha256']
                or rank_tree(original) != rank_tree(manifest)
                or any(item != manifest['inputs'].get(key) for key, item in original['inputs'].items())):
            raise ValueError('readout proof input/checker/runtime lineage changed')
        api.verify(original)
        if (readout['tested_worker_sha256'] != manifest['source_hashes']['executor/transfer_readout.py']
                or readout.get('correctness_passed') is not True
                or readout.get('full_shape_profile_passed') is not True
                or readout['profile']['wall_seconds'] > 120):
            raise ValueError('readout proof does not cover the frozen worker')

        def queued(stage, arguments, *, source='fcp_source', resume=False):
            cwd = Path(manifest[source])
            entries = state['jobs'].setdefault(stage, [])
            while True:
                api.verify(manifest)
                if not entries or entries[-1].get('exit_code') == 75:
                    response = subprocess.run(['mlq', 'submit', '--json', '--memory', declared(manifest, 'the manifest'),
                        '--name', f'fcp-transfer-{stage}-{len(entries)}',
                        '--idempotency-key', f'{api.digest(out / "manifest.json")}:{stage}:{len(entries)}',
                        '--cpus', '4', '--time-limit', '29m', '--cwd', str(cwd),
                        '--env', 'PYTHONPATH=' + str(cwd / 'src'), '--env', 'POLARS_MAX_THREADS=4',
                        '--env', 'OMP_NUM_THREADS=4', '--env', 'TORCHINDUCTOR_COMPILE_THREADS=2',
                        '--env', 'PYTHONUNBUFFERED=1', '--', manifest['python'], *map(str, arguments)],
                        check=True, capture_output=True, text=True)
                    entries.append({'job_id': queue.job_id(json.loads(response.stdout))})
                    phase(stage, active_job=entries[-1]['job_id'])
                entry = entries[-1]
                if 'exit_code' not in entry:
                    entry['exit_code'] = queue.follow(entry['job_id'])
                    api.write(state_path, state)
                if entry['exit_code'] == 75 and resume:
                    continue
                if entry['exit_code'] != 0:
                    raise RuntimeError(f'{stage} failed: job {entry["job_id"]}, exit {entry["exit_code"]}')
                return

        cache = out / 'cache'
        completed = cache / 'molstore/COMPLETED'
        cache_manifest = cache / 'molstore/transfer_cache.json'
        if not completed.exists() or not cache_manifest.exists() or completed.read_text().strip() != api.digest(cache_manifest):
            raise ValueError('complete reviewed CPU cache required; use resume_transfer_cache.py outside the GPU queue')
        for stage in ('cache-prepare', 'cache-merge'):
            if not state['jobs'].get(stage) or state['jobs'][stage][-1].get('exit_code') != 0:
                raise ValueError('completed CPU stage journal required: ' + stage)
        profiles = {}
        for arm in ('v2', 'control', 'query'):
            path = out / f'gpu_profiles/export_{arm}.json'
            queued(f'export-contract-{arm}', [out / 'executor/transfer_check.py', '--manifest', out / 'manifest.json',
                '--kind', 'export', '--arm', arm, '--molstore', cache / 'molstore', '--out', path, '--iterations', '30'])
            profile = json.loads(path.read_text())
            api.verify(manifest)
            if (profile.get('manifest_sha256') != api.digest(out / 'manifest.json')
                    or profile.get('kind') != 'export' or profile.get('arm') != arm
                    or profile.get('tested_worker_sha256') != manifest['source_hashes']['executor/peak_export.py']
                    or profile.get('tested_check_sha256') != manifest['source_hashes']['executor/transfer_check.py']
                    or profile.get('checkpoint_sha256') != manifest['inputs'][arm + '_checkpoint']['sha256']
                    or profile.get('full_list_sha256') != manifest['inputs']['shortlist']['sha256']
                    or profile.get('cache_sha256') != api.digest(cache / 'molstore/transfer_cache.json')
                    or profile.get('runtime', {}).get('torch') != manifest['runtime_versions']['torch']
                    or profile.get('correctness_passed') is not True
                    or profile.get('full_shape_profile_passed') is not True
                    or profile['profile']['wall_seconds'] > 120):
                raise ValueError(f'incomplete GPU contract: {arm}')
            profiles[arm] = profile
        # Cost is an output of reviewed, frozen computation, not a mutable input assumption.
        training = json.loads(Path(manifest['inputs']['neural_feasibility']['path']).read_text())
        train_ratio = training['costs']['resident_copy_and_replay_ms_median']['ratio']
        costs = {'manifest_sha256': api.digest(out / 'manifest.json'), 'systems': {}}
        evidence = {str(out / f'gpu_profiles/export_{arm}.json'): api.digest(out / f'gpu_profiles/export_{arm}.json')
                    for arm in profiles}
        evidence[manifest['inputs']['neural_feasibility']['path']] = manifest['inputs']['neural_feasibility']['sha256']
        populations = [{key: p[key] for key in ('population_candidates', 'population_acquisitions', 'population_peaks')}
                       for p in profiles.values()]
        if any(p != populations[0] for p in populations[1:]):
            raise ValueError('cost profiles have different acquisition exposure')
        if profiles['control']['profiled_batch_exposures'] != profiles['query']['profiled_batch_exposures']:
            raise ValueError('treatment/control profiles have different packed batches')
        base = profiles['v2']['estimated_full_export_gpu_seconds']
        control = profiles['control']['estimated_full_export_gpu_seconds']
        for arm, source, addition in [('ctl_replace', 'control', False), ('query_replace', 'query', False),
                                     ('ctl_add', 'control', True), ('query_add', 'query', True)]:
            costs['systems'][arm] = {'complete': True,
                'scoring_ratio_vs_matched_control':
                    (profiles[source]['estimated_full_export_gpu_seconds'] + (base if addition else 0)) /
                    (control + (base if addition else 0)),
                'spectral_inference_ratio_vs_v2':
                    (profiles[source]['estimated_full_export_gpu_seconds'] + (base if addition else 0)) / base,
                'training_step_ratio_query_vs_control': train_ratio, 'evidence_sha256': evidence,
                'scope': 'steady spectral model inference; addition sums both sources; cold compile and CPU rank costs separate'}
        api.write(out / 'deployment_cost.json', costs)
        readiness = {'manifest_sha256': api.digest(out / 'manifest.json'), 'correctness_passed': True,
            'full_shape_profile_passed': True, 'evidence_sha256': {**evidence, str(readout_path): api.digest(readout_path)},
            'scope': 'reviewed source contracts and measured full-shape GPU checks; no quality conclusion'}
        api.write(out / 'readiness.json', readiness)
        api.verify(manifest)
        phase('stage2_transfer')
        dispatcher = module(ROOT / 'scripts/fcp/dispatch_transfer.py', 'fcp_resource_dispatch')
        phase('stage2_transfer', resource_dispatch_sha256=api.digest(ROOT / 'scripts/fcp/dispatch_transfer.py'))
        dispatcher.launch(manifest, out / 'readiness.json')
        phase('complete', report=str(out / 'transfer_report.md'))
    except Exception as error:
        phase('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
