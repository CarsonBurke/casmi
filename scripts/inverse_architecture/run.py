"""Persistently execute the first inverse-architecture contrast after audited gates.

This coordinator holds no compute lease. GPU execution, heavy preparation and
training happen only in serialized mlq jobs. Restart with identical arguments
and output directory to resume existing submissions. It never replaces production.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.config import apply_overrides
from casmi.inverse.job_names import experiment_name
from casmi.inverse.provenance import checkpoint_storage_gate, file_digest, verify_data_inputs
from casmi.inverse.train import InverseTrainConfig

ROOT = Path(__file__).resolve().parents[2]
CELLS = ('npC2', 'npC3', 'pubC2', 'pubC3')


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def declared(spec: dict, where: str) -> str:
    """The job's --memory from `spec` (its measured peak plus 25%, e.g. "6G"); refused if absent: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission."""
    if not spec.get("memory"):
        raise SystemExit(f"declare 'memory' (the measured peak plus 25%, e.g. \"6G\") in {where}: mlq caps and charges a job given no --memory at its 24G default, which holds the host's admission")
    return str(spec["memory"])


def write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def immutable_json(path: Path, value: dict) -> None:
    if path.exists():
        if read(path) != value:
            raise ValueError(f'existing frozen artifact differs: {path}')
    else:
        write(path, value)


def mark_source_ready(root: Path, out: Path) -> dict:
    """Atomically pin reviewed source now, independent of later live edits."""
    marker = out / 'source_ready.json'
    if marker.exists():
        result = read(marker)
        for relative, expected in result['source_hashes'].items():
            if file_digest(Path(result['snapshot']) / relative) != expected:
                raise ValueError(f'reviewed ready snapshot changed: {relative}')
        return result
    destination = out / 'ready_snapshot'
    temporary = out / '.ready_snapshot.creating'
    if destination.exists() or temporary.exists():
        raise ValueError('incomplete reviewed snapshot exists; preserve and inspect before retry')
    source = {str(p.relative_to(root)): file_digest(p)
              for folder in ('src', 'scripts', 'tests') for p in sorted((root / folder).rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    source['pyproject.toml'] = file_digest(root / 'pyproject.toml')
    temporary.mkdir()
    for folder in ('src', 'scripts', 'tests'):
        shutil.copytree(root / folder, temporary / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(root / 'pyproject.toml', temporary / 'pyproject.toml')
    for folder in ('data', 'runs', '.venv'):
        (temporary / folder).symlink_to((root / folder).resolve(), target_is_directory=True)
    for relative, expected in source.items():
        if file_digest(temporary / relative) != expected or file_digest(root / relative) != expected:
            raise ValueError(f'live source changed during reviewed snapshot creation: {relative}')
    temporary.replace(destination)
    result = {'status': 'ready', 'snapshot': str(destination), 'source_hashes': source}
    immutable_json(marker, result)
    return result


SUPPORT_PATHS = ('src/casmi/fragments.py', 'src/casmi/inverse/fragments.py',
                 'src/casmi/inverse/data.py', 'src/casmi/inverse/annotate.py',
                 'src/casmi/chem.py', 'src/casmi/molgraph.py')


class SupportChanged(ValueError):
    pass


def verify_support_bindings(training: dict, protocol: dict, reviewed: Path) -> None:
    for relative in SUPPORT_PATHS:
        actual = file_digest(reviewed / relative)
        for label, hashes in (('training capacity', training['source_sha256']),
                              ('development support', protocol['executing_source_hashes'])):
            if hashes.get(relative) != actual:
                raise SupportChanged(f'new capacity audit required: {label} support differs in {relative}')


def capacity_choice(training: dict, protocol: dict) -> dict:
    if training.get('status') != 'ready' or training.get('plans', 0) < 256:
        raise ValueError('need complete successful 256-plan training capacity audit')
    reports = {'training_256_plans': training['all'], 'sampled_development': protocol['fragment_audit']['capacity']}
    evidence = {}
    for capacity in (128, 256, 512):
        evidence[str(capacity)] = {}
        for name, report in reports.items():
            if report['pairs'] <= 0 or report['alternatives'] <= 0:
                raise ValueError(f'empty capacity population: {name}')
            value = report['capacities'][str(capacity)]
            retained = value['retained_explanation_fraction']
            represented = 1 - value['overflow_fraction']
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (retained, represented)):
                raise ValueError('invalid capacity coverage')
            evidence[str(capacity)][name] = {'pairs': report['pairs'], 'explanations': report['alternatives'],
                'overflow_pairs': value['overflow_pairs'], 'retained_explanation_fraction': retained,
                'fully_represented_pair_fraction': represented,
                'passes': retained >= .995 and represented >= .99}
        if all(v['passes'] for v in evidence[str(capacity)].values()):
            return {'status': 'selected', 'capacity': capacity, 'evidence': evidence,
                    'scope': 'full first256 planned training batches and sampled development; later tails unmeasured'}
    return {'status': 'redesign_required', 'capacity': None, 'evidence': evidence,
            'reason': 'no supported capacity meets .995 explanation and .99 full-pair coverage in both populations'}


def normalized_config(values: dict) -> dict:
    value = json.loads(json.dumps(values))
    for name in ('run_dir', 'init_common'):
        value.pop(name, None)
    value['model'].pop('fragment_alternatives')
    return value


def feasibility(control: dict, treatment: dict, capacity: int) -> dict:
    for name, profile in (('control', control), ('alternatives', treatment)):
        for key in ('finite_parameters', 'finite_gradients', 'finite_train_statistics', 'useful_gradients'):
            if profile.get(key) is not True:
                raise ValueError(f'{name} failed {key}')
        if profile['config']['model']['fragment_alternatives'] != (0 if name == 'control' else capacity):
            raise ValueError('profile uses wrong mechanism/capacity')
    for key in ('source_hashes', 'benchmark_sha256', 'protocol_sha256', 'runtime_versions', 'gpu_name',
                'training_total_steps', 'training_steps_per_epoch', 'ranking_evaluations'):
        if control[key] != treatment[key]:
            raise ValueError(f'unmatched feasibility inputs: {key}')
    shapes = [dict(p['shape']) for p in (control, treatment)]
    for shape in shapes:
        shape.pop('fragment_alternatives')
    if shapes[0] != shapes[1] or normalized_config(control['config']) != normalized_config(treatment['config']):
        raise ValueError('unmatched production shapes or complete recipes')
    # Append-only caches may gain rows between serialized profiles. Verify each
    # frozen prefix independently rather than mistaking valid append for mutation.
    immutable = [{k: v for k, v in p['data_inputs'].items() if not v.get('append_only_prefix', False)}
                 for p in (control, treatment)]
    # Additional cache-index parts may be introduced by append; original parts
    # must agree where shared. Actual split/table files must agree exactly.
    if set(immutable[0]) - set(immutable[1]):
        raise ValueError('missing immutable training inputs from later profile')
    added = set(immutable[1]) - set(immutable[0])
    if any(not immutable[1][key].get('append_only_collection_part', False)
           or '/data/cache/' not in ('/' + key) or '/index/' not in key for key in added):
        raise ValueError('unmatched immutable training inputs beyond declared added cache-index parts')
    shared = set(immutable[0]) & set(immutable[1])
    for relative in shared:
        if immutable[0][relative] != immutable[1][relative]:
            raise ValueError(f'unmatched immutable data input: {relative}')
    coverage = treatment['alternatives_coverage']
    if coverage['full_explanations'] <= 0:
        raise ValueError('production collator coverage evidence is empty')
    coverage_passes = coverage['explanation_coverage'] >= .995 and coverage['full_pair_coverage'] >= .99
    costs = {}
    for key in ('resident_wall_ms_per_step', 'production_wall_ms_per_step', 'ranking_steady_seconds', 'full_recipe_estimated_seconds'):
        before, after = control[key], treatment[key]
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (before, after)):
            raise ValueError(f'invalid measured cost: {key}')
        costs[key] = {'control': before, 'alternatives': after, 'ratio': after / before,
                      'passes': after / before <= 1.5}
    return {'passes': coverage_passes and all(c['passes'] for c in costs.values()), 'costs': costs,
            'coverage_passes': coverage_passes, 'production_collator_coverage': coverage,
            'cost_ratio_max': 1.5, 'scope': 'full shape resident compute feasibility; no quality evidence'}


def development_summary(control_dir: Path, treatment_dir: Path, queries_path: Path,
                        ambiguity_path: Path | None = None) -> dict:
    ctl_meta, alt_meta = read(control_dir / 'best_metrics.json'), read(treatment_dir / 'best_metrics.json')
    ctl = pl.read_parquet(control_dir / 'best_ranks.parquet').rename({'rr25': 'control_rr25', 'rank': 'control_rank'})
    alt = pl.read_parquet(treatment_dir / 'best_ranks.parquet').rename({'rr25': 'alternatives_rr25', 'rank': 'alternatives_rank'})
    queries = pl.read_parquet(queries_path).select('qid', 'metric_key', 'formula')
    paired = ctl.select('qid', 'cell', 'control_rr25', 'control_rank').join(
        alt.select('qid', 'cell', 'alternatives_rr25', 'alternatives_rank'), on=['qid', 'cell'], validate='1:1')
    if paired.height != ctl.height or paired.height != alt.height or paired.height != queries.height:
        raise ValueError('selected checkpoints have unmatched query populations')
    paired = paired.join(queries, on='qid', validate='1:1').with_columns(
        (pl.col('alternatives_rr25') - pl.col('control_rr25')).alias('delta'),
        (pl.col('control_rank') == 1).fill_null(False).cast(pl.Float64).alias('control_top1'),
        (pl.col('alternatives_rank') == 1).fill_null(False).cast(pl.Float64).alias('alternatives_top1'))
    paired = paired.with_columns((pl.col('alternatives_top1') - pl.col('control_top1')).alias('top1_delta'))
    metrics = {}
    rng = np.random.default_rng(0)  # resampling only; not a neural training replication
    sampled, top1_sampled = [], []
    for cell in CELLS:
        rows = paired.filter(pl.col('cell') == cell)
        if rows.is_empty():
            raise ValueError(f'empty development cell: {cell}')
        metrics[cell] = {'queries': rows.height, 'control_mrr25': float(rows['control_rr25'].mean()),
                         'alternatives_mrr25': float(rows['alternatives_rr25'].mean()), 'delta': float(rows['delta'].mean()),
                         'control_top1': float(rows['control_top1'].mean()),
                         'alternatives_top1': float(rows['alternatives_top1'].mean()),
                         'top1_delta': float(rows['top1_delta'].mean())}
        # Resample molecule identities within each declared cell, carrying all
        # their query rows. Missing identities keep separate query clusters.
        rows = rows.with_columns(pl.col('metric_key').fill_null(pl.col('qid').cast(pl.String)))
        grouped = rows.group_by('metric_key', maintain_order=True).agg(pl.col('delta').sum().alias('sum'),
            pl.col('top1_delta').sum().alias('top1_sum'), pl.len().alias('n'))
        index = rng.integers(0, grouped.height, size=(2000, grouped.height))
        sums, counts = grouped['sum'].to_numpy(), grouped['n'].to_numpy()
        sampled.append(sums[index].sum(1) / counts[index].sum(1))
        top1_sampled.append(grouped['top1_sum'].to_numpy()[index].sum(1) / counts[index].sum(1))
        metrics[cell]['paired_molecule_cluster_90pct_interval'] = np.quantile(sampled[-1], [.05, .95]).tolist()
        metrics[cell]['paired_top1_90pct_interval'] = np.quantile(top1_sampled[-1], [.05, .95]).tolist()
    delta = float(np.mean([v['delta'] for v in metrics.values()]))
    pool_deltas = {pool: float(np.mean([metrics[pool + cls]['delta'] for cls in ('C2', 'C3')]))
                   for pool in ('np', 'pub')}
    interval = np.quantile(np.mean(sampled, axis=0), [.05, .95]).tolist()
    margins = []
    truth_map = {row['qid']: row for row in queries.iter_rows(named=True)}
    for name, folder in (('control', control_dir), ('alternatives', treatment_dir)):
        frame = pl.read_parquet(folder / 'best_scores.parquet')
        for key, rows in frame.partition_by('qid', as_dict=True, maintain_order=True).items():
            qid = key[0]
            truth = truth_map[qid]
            rows = rows.filter((pl.col('formula') == truth['formula']) & pl.col('joint_mean').is_finite())
            correct = rows.filter(pl.col('metric_key') == truth['metric_key'])
            wrong = rows.filter(pl.col('metric_key') != truth['metric_key'])
            margin = float(correct['joint_mean'].max() - wrong['joint_mean'].max()) if correct.height and wrong.height else None
            margins.append({'qid': qid, 'arm': name, 'margin': margin, 'truth_supported': bool(correct.height)})
    strata = {}
    if ambiguity_path is not None:
        ambiguity = pl.read_parquet(ambiguity_path).filter(pl.col('truth')).group_by('qid').agg(
            pl.col('ambiguous_peaks').sum(), pl.col('matched_peaks').sum())
        ambiguity = ambiguity.with_columns(
            (pl.col('ambiguous_peaks') / pl.col('matched_peaks')).fill_nan(0.).alias('ambiguous_share'))
        measured = paired.join(ambiguity, on='qid', how='left').with_columns(
            pl.when(pl.col('ambiguous_share').is_null()).then(pl.lit('unmeasured'))
            .when(pl.col('matched_peaks') == 0).then(pl.lit('unmatched'))
            .when(pl.col('ambiguous_share') == 0).then(pl.lit('zero'))
            .when(pl.col('ambiguous_share') <= .1).then(pl.lit('(0,.1]'))
            .otherwise(pl.lit('>.1')).alias('ambiguity_stratum'))
        strata = {'definition': 'truth matched selected-peak ambiguity fraction; diagnostic labels, no training exposure',
                  'cells': measured.group_by('ambiguity_stratum', 'cell', maintain_order=True).agg(
                      pl.len().alias('queries'), pl.col('control_rr25').mean().alias('control_mrr25'),
                      pl.col('alternatives_rr25').mean().alias('alternatives_mrr25'), pl.col('delta').mean(),
                      pl.col('top1_delta').mean()).to_dicts()}
    return {'status': 'development_complete' , 'selected': {'control': ctl_meta, 'alternatives': alt_meta},
            'cells': metrics, 'macro_delta_mrr25': delta, 'pool_deltas': pool_deltas,
            'paired_molecule_cluster_90pct_interval': interval,
            'macro_delta_top1': float(np.mean([v['top1_delta'] for v in metrics.values()])),
            'paired_top1_90pct_interval': np.quantile(np.mean(top1_sampled, axis=0), [.05, .95]).tolist(),
            'same_formula_margins': margins, 'ambiguity_strata': strata,
            'continuation_passes': delta >= .01 and min(pool_deltas.values()) >= -.01,
            'rescues': paired.filter((pl.col('control_rr25') == 0) & (pl.col('alternatives_rr25') > 0)).height,
            'losses': paired.filter((pl.col('alternatives_rr25') == 0) & (pl.col('control_rr25') > 0)).height,
            'paired_records': paired.to_dicts(), 'interpretation': 'fixed historical upstream lists; no clean outer or production adoption claim'}


def realized_training_cost(journal: dict, states: dict) -> dict:
    """Lease wall time includes startup, verification, evaluation and checkpointing."""
    seconds = {arm: 0. for arm in ('control', 'alternatives')}
    for entry in journal['jobs']:
        attempts = entry['terminal']['attempts']
        if not attempts:
            raise ValueError('training cost has no recorded execution attempt')
        for attempt in attempts:
            elapsed = (attempt['finishedAt'] - attempt['createdAt']) / 1000
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError('invalid training attempt duration')
            seconds[entry['arm']] += elapsed
    steps = {arm: states[arm]['step'] for arm in seconds}
    if any(seconds[arm] <= 0 or steps[arm] <= 0 for arm in seconds):
        raise ValueError('empty realized training exposure or cost')
    matched = steps['control'] == steps['alternatives']
    ratio = seconds['alternatives'] / seconds['control']
    return {'scope': 'all recorded execution attempts; queue wait excluded; startup and verification included',
            'wall_seconds': seconds, 'training_steps': steps, 'matched_exposure': matched,
            'total_wall_ratio': ratio, 'cost_passes': ratio <= 1.5 if matched else None,
            'unequal_exposure_interpretation': None if matched else 'realized total cost cannot establish equal-exposure gate'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/tmp/inverse_architecture')
    parser.add_argument('--experiment-name', type=experiment_name, default='inverse-alternatives',
                        help='readable queue label, e.g. inverse-packed; pinned in this experiment journal')
    parser.add_argument('--audit-job', type=int, default=12594)
    parser.add_argument('--capacity-job', type=int, default=12595)
    parser.add_argument('--correctness-job', type=int, default=12585)
    parser.add_argument('--captured-step-job', type=int, default=12593)
    parser.add_argument('--mark-source-ready', action='store_true', help='mark reviewed source after acquisition fixes are final')
    parser.add_argument('--summarize-experiment', type=Path, help='queued CPU report stage')
    parser.add_argument('--memory', help='each queued job\'s measured peak plus 25%%, e.g. 6G (required to queue)')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.mark_source_ready:
        mark_source_ready(ROOT, out)
        return
    if args.summarize_experiment:
        experiment = read(args.summarize_experiment)
        protocol = read(out / 'protocol.json')
        directories = {arm['name']: Path(arm['run_dir']) for arm in experiment['arms']}
        summary = development_summary(directories['control'], directories['alternatives'],
            ROOT / protocol['inputs']['dev_queries']['path'], out / 'fragment_pair_audit.parquet')
        summary['realized_training_cost'] = realized_training_cost(read(out / 'training_jobs.json'),
            {arm: read(directory / 'run_state.json') for arm, directory in directories.items()})
        summary['ranking_continuation_passes'] = summary['continuation_passes']
        summary['continuation_passes'] &= summary['realized_training_cost']['cost_passes'] is True
        summary['artifacts'] = {name: {'best_checkpoint': str(folder / 'best.pt'),
            'scores': str(folder / 'best_scores.parquet'), 'ranks': str(folder / 'best_ranks.parquet'),
            'metrics': str(folder / 'best_metrics.json'), 'checkpoint_sha256': file_digest(folder / 'best.pt')}
                               for name, folder in directories.items()}
        immutable_json(out / 'development_report.json', summary)
        return
    lock = (out / 'run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('this experiment already has an active coordinator') from None
    state_path = out / 'run_state.json'
    state = read(state_path) if state_path.exists() else {'jobs': {}, 'version': 1}
    if state.get('experiment_name', args.experiment_name) != args.experiment_name:
        raise ValueError('restart experiment name differs from journal')
    state['experiment_name'] = args.experiment_name
    memory = declared(vars(args), '--memory')  # refused here, before any wait on a prerequisite, not at the first submit
    prerequisites = {'audit': args.audit_job, 'capacity': args.capacity_job,
                     'correctness': args.correctness_job, 'captured_step': args.captured_step_job}
    if state.get('prerequisites', prerequisites) != prerequisites:
        raise ValueError('restart prerequisite job IDs differ from journal')
    state['prerequisites'] = prerequisites
    identity = hashlib.sha256(str(out).encode()).hexdigest()[:16]
    python = ROOT / '.venv/bin/python'

    def phase(name, **values):
        state.update(status=name, **values)
        write(state_path, state)
        print(json.dumps({'status': name, **values}), flush=True)

    def wait_success(job):
        while True:
            result = json.loads(subprocess.check_output(['mlq', 'show', str(job), '--json'], text=True))
            if result['state'] in {'succeeded', 'failed', 'cancelled', 'canceled', 'blocked', 'skipped'}:
                if result['state'] != 'succeeded':
                    raise RuntimeError(f'prerequisite/session job {job} terminal state {result["state"]}')
                if not result.get('attempts') or result['attempts'][-1].get('exitCode') != 0:
                    raise RuntimeError(f'job {job} lacks successful terminal attempt')
                return result
            subprocess.run(['mlq', 'follow', str(job), '--timeout', '45s', '--no-hooks', '--no-checks'], check=False)

    def queued(name, command, snapshot):
        if name not in state['jobs']:
            submission = subprocess.run(['mlq', 'submit', '--json', '--memory', memory,
                '--name', f'casmi-{args.experiment_name}-{name}',
                '--idempotency-key', f'inverse-architecture:{identity}:{name}', '--cpus', '4',
                '--time-limit', '2m' if name.startswith('profile-') else '29m',
                '--cwd', str(snapshot), '--env', f'PYTHONPATH={snapshot / "src"}',
                '--env', 'POLARS_MAX_THREADS=4', '--env', 'OMP_NUM_THREADS=4', '--env', 'PYTHONDONTWRITEBYTECODE=1',
                '--', str(python), *command], check=True, text=True, capture_output=True)
            response = json.loads(submission.stdout)
            job = response.get('id', response.get('jobId', response.get('job', {}).get('id')))
            if job is None:
                raise ValueError('unrecognized mlq submission response')
            state['jobs'][name] = {'job_id': int(job), 'command': command, 'cwd': str(snapshot)}
            write(state_path, state)
        entry = state['jobs'][name]
        if entry['command'] != command or entry['cwd'] != str(snapshot):
            raise ValueError(f'restart changed queued command: {name}')
        result = wait_success(entry['job_id'])
        entry['terminal'] = result
        write(state_path, state)
        return entry['job_id']

    try:
        phase('waiting_for_audit_and_correctness')
        for name, job in prerequisites.items():
            state.setdefault('prerequisite_results', {})[name] = wait_success(job)
            write(state_path, state)
        protocol_path = out / 'protocol.json'
        protocol = read(protocol_path)
        if protocol['status'] != 'ready':
            raise ValueError('completed audit has no ready protocol')
        training = read(out / 'training_capacity/report.json')
        if training['upstream_protocol_sha256'] != file_digest(protocol_path):
            raise ValueError('capacity audit used a different protocol')
        ready_path = out / 'source_ready.json'
        if not ready_path.exists():
            phase('awaiting_source_readiness', reason='acquisition fixes and source review must finish before snapshot')
            return
        ready = read(ready_path)
        if ready.get('status') != 'ready' or not {'src/casmi/inverse/score.py', 'scripts/inverse_architecture/acquisitions.py'} <= set(ready['source_hashes']):
            raise ValueError('source readiness marker does not bind final acquisition source')
        verify_support_bindings(training, protocol, Path(ready['snapshot']))
        decision = capacity_choice(training, protocol)
        immutable_json(out / 'capacity_choice.json', decision)
        if decision['status'] != 'selected':
            phase('redesign_required', reason=decision['reason'])
            return
        capacity = decision['capacity']
        phase('preparing_matched_configs', capacity=capacity)
        cfg = InverseTrainConfig()
        baseline_path = ROOT / 'runs/inverse/v3_frag/config.json'
        bound_baseline = protocol['inputs']['runs/inverse/v3_frag/config.json']
        if file_digest(baseline_path) != bound_baseline['sha256']:
            raise ValueError('historical baseline recipe differs from frozen audit input')
        baseline = read(baseline_path)
        baseline.pop('shape', None)
        apply_overrides(cfg, baseline)
        cfg.splits = str(out / 'corrected_splits')
        cfg.negative_exclusions = str(out / 'negative_identity_audit.json')
        cfg.ranking_manifest = str(protocol_path)
        cfg.select = 'ranking_macro_mrr25'
        cfg.session_minutes = 25.
        for arm in ('control', 'alternatives'):
            cfg.model.fragment_alternatives = capacity if arm == 'alternatives' else 0
            cfg.run_dir = str(ROOT / f'runs/inverse/architecture_{arm}_{identity}')
            immutable_json(out / f'{arm}.json', asdict(cfg))
        snapshot = out / 'feasibility_snapshot'
        manifest_path = out / 'feasibility_source.json'
        if not manifest_path.exists():
            if snapshot.exists():
                raise ValueError('incomplete feasibility snapshot exists; inspect it before restarting')
            reviewed = Path(ready['snapshot'])
            for relative, expected in ready['source_hashes'].items():
                if file_digest(reviewed / relative) != expected:
                    raise ValueError(f'reviewed ready source changed: {relative}')
            snapshot.mkdir()
            for folder in ('src', 'scripts', 'tests'):
                shutil.copytree(reviewed / folder, snapshot / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for folder in ('data', 'runs', '.venv'):
                (snapshot / folder).symlink_to((reviewed / folder).resolve(), target_is_directory=True)
            for file in ('pyproject.toml',):
                shutil.copy2(reviewed / file, snapshot / file)
            source = {str(p.relative_to(snapshot)): file_digest(p)
                      for folder in ('src', 'scripts', 'tests') for p in sorted((snapshot / folder).rglob('*')) if p.is_file()}
            source['pyproject.toml'] = file_digest(snapshot / 'pyproject.toml')
            if source != ready['source_hashes']:
                raise ValueError('feasibility snapshot differs from reviewed source')
            immutable_json(manifest_path, {'snapshot': str(snapshot), 'file_sha256': source})
        source = read(manifest_path)
        for relative, expected in source['file_sha256'].items():
            if file_digest(snapshot / relative) != expected:
                raise ValueError(f'frozen feasibility source changed: {relative}')
        phase('validating_frozen_source')
        frozen_correctness = queued('frozen-correctness', ['-m', 'pytest', '-q',
            'tests/test_inverse_alternatives.py', 'tests/test_inverse_sessions.py', 'tests/test_inverse_loader.py',
            'tests/test_inverse_ranking.py',
            'tests/test_inverse_provenance.py', 'tests/test_cuda_graph.py', 'tests/test_inverse.py', '-k',
            'not dropout_masks'], snapshot)
        phase('profiling_full_shapes')
        for arm in ('control', 'alternatives'):
            queued(f'profile-{arm}', ['scripts/inverse_architecture/benchmark.py', '--config', str(out / f'{arm}.json'),
                                      '--out', str(out / f'profile_{arm}.json')], snapshot)
        ctl, alt = (read(out / f'profile_{arm}.json') for arm in ('control', 'alternatives'))
        for profile in (ctl, alt):
            verify_data_inputs(snapshot, profile['data_inputs'])
        gate = feasibility(ctl, alt, capacity)
        gate.update({'protocol_sha256': file_digest(protocol_path), 'source_hashes': ctl['source_hashes'],
                     'data_inputs': alt['data_inputs'], 'runtime_versions': ctl['runtime_versions'],
                     'tested_snapshot': str(snapshot), 'correctness_job': frozen_correctness,
                     'correctness_source_hashes': source['file_sha256'],
                     'capacity_choice_sha256': file_digest(out / 'capacity_choice.json'),
                     'profile_inputs': {arm: {'path': str(out / f'profile_{arm}.json'),
                                              'sha256': file_digest(out / f'profile_{arm}.json')}
                                        for arm in ('control', 'alternatives')}})
        immutable_json(out / 'feasibility.json', gate)
        if not gate['passes']:
            phase('redesign_required', reason='real full-shape cost or collator coverage gate fails', gate=gate)
            return
        storage = checkpoint_storage_gate(ROOT, [ROOT / read(out / f'{arm}.json')['run_dir']
                                                 for arm in ('control', 'alternatives')], out / 'common_init.pt')
        if not storage['passes']:
            phase('awaiting_checkpoint_storage', storage_gate=storage)
            return
        phase('freezing_feasible_training_recipe', storage_gate=storage)
        env = os.environ | {'PYTHONPATH': str(snapshot / 'src'), 'POLARS_MAX_THREADS': '4', 'OMP_NUM_THREADS': '4'}
        if not (out / 'experiment.json').exists():
            queued("freeze", ["scripts/inverse_architecture/freeze.py", "--out", str(out),
                              "--tested-snapshot", str(snapshot), "--experiment-name", args.experiment_name], snapshot)
        experiment = read(out / 'experiment.json')
        if experiment['feasibility_sha256'] != file_digest(out / 'feasibility.json'):
            raise ValueError('training experiment bound to different feasibility')
        phase('training_full_matched_recipes', experiment_id=experiment['id'])
        subprocess.run([str(python), str(snapshot / 'scripts/inverse_architecture/execute.py'),
                        str(out / 'experiment.json')], env=env, cwd=ROOT, check=True)
        training_jobs = read(out / 'training_jobs.json')
        if training_jobs.get('status') == 'awaiting_checkpoint_storage':
            phase('awaiting_checkpoint_storage', storage_gate=training_jobs.get('storage_gate'))
            return
        arm_dirs = {arm['name']: Path(arm['run_dir']) for arm in experiment['arms']}
        for name, directory in arm_dirs.items():
            if read(directory / 'run_state.json')['status'] not in {'completed', 'culled'}:
                raise ValueError(f'{name} training lacks terminal safe state')
        phase('reporting_development')
        queued('development-report', ['scripts/inverse_architecture/run.py', '--out', str(out),
                                      '--summarize-experiment', str(out / 'experiment.json')], snapshot)
        summary = read(out / 'development_report.json')
        phase('development_complete', report=str(out / 'development_report.json'),
              continuation_passes=summary['continuation_passes'], macro_delta_mrr25=summary['macro_delta_mrr25'])
    except SupportChanged as exc:
        phase('new_capacity_audit_required', error=str(exc))
        return
    except BaseException as exc:
        phase('failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
