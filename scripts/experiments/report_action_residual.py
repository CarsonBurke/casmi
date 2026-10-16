"""Source-bound exploratory residual comparison on the already inspected128 queries."""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import uuid
from pathlib import Path

import numpy as np
import polars as pl

from casmi.action_evidence.baseline import BaselineScores
from casmi.action_evidence.data import sha256, write_json
from casmi.action_evidence.runtime import cell_metrics, ranking_metrics

spec = importlib.util.spec_from_file_location('mechanism_report_helpers',
    Path(__file__).with_name('report_action_mechanism.py'))
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
ARMS = ('baseline', 'residual-full', 'residual-summary-only')


def validate_baseline(cache, queries, rows):
    """FP64 audit mean versus the published FP32 four-occurrence window reducer."""
    maximum, largest_bound, compared = 0., 0., 0
    eps = np.finfo(np.float32).eps
    gamma8 = 8 * eps / (1 - 8 * eps)  # <=4 products,3 sums,1 reciprocal per window.
    for query in queries:
        candidates = rows.filter(pl.col('query_id') == query['query_id']).to_dicts()
        likelihood, valid = cache.lookup(query['query_id'], candidates, query['spectra'], 0)
        for i, row in enumerate(candidates):
            values = likelihood[i, valid[i]].astype(np.float64)
            if bool(len(values)) != row['supported'] or len(values) != row['eligible_acquisitions']:
                raise ValueError('baseline occurrence support differs from cache')
            if not len(values):
                if row['action_score'] != -float('inf'):
                    raise ValueError('unsupported baseline is rankable')
                continue
            windows = (len(query['spectra']) + 3) // 4
            error64 = (2 * windows + 1) * np.finfo(np.float64).eps
            bound = (gamma8 + error64 / (1 - error64)) * np.abs(values).mean()
            difference = abs(row['action_score'] - values.mean())
            if not np.isfinite(difference) or difference > bound:
                raise ValueError('baseline score exceeds declared FP32 operation error bound')
            maximum, largest_bound = max(maximum, difference), max(largest_bound, bound)
            compared += 1
    return {'supported_candidates_compared': compared, 'maximum_absolute_difference': maximum,
            'maximum_operation_error_bound': largest_bound,
            'bound': 'gamma8(FP32 epsilon) plus gamma(2*windows+1,FP64 epsilon), times mean absolute LL; '
                     'FP64 audit only, no altered ranking/scientific acceptance threshold'}


def report(packet: Path, baseline_score: Path, runs: dict[str, tuple[Path, Path]], out: Path,
           source_manifest: Path):
    packet, baseline_score, out = (p.resolve() for p in (packet, baseline_score, out))
    if set(runs) != set(ARMS[1:]) or out.exists() or out.is_relative_to(packet):
        raise ValueError('both residual arms and new external report required')
    sources = {}

    def bind(path):
        path = Path(path).resolve()
        sources[str(path)] = sha256(path)
        return sources[str(path)]

    def read(path):
        before = bind(path)
        value = json.loads(Path(path).read_text())
        if sha256(Path(path)) != before:
            raise ValueError('input changed while loading')
        return value

    manifest = read(packet / 'manifest.json')
    for name, expected in manifest['outputs'].items():
        if bind(packet / name) != expected:
            raise ValueError('population payload differs')
    queries = pl.read_parquet(packet / 'queries.parquet')
    evaluation = queries.filter(pl.col('split') != 'train')
    if (evaluation.height != 128 or evaluation['query_id'].n_unique() != 128
            or evaluation.group_by('evaluation_role').len().sort('evaluation_role').to_dicts()
            != [{'evaluation_role': 'dev', 'len': 64}, {'evaluation_role': 'test', 'len': 64}]):
        raise ValueError('complete inspected dev64/test64 task required')
    expected = pl.read_parquet(packet / 'candidates.parquet').join(evaluation.select('query_id'),
        on='query_id', how='semi', maintain_order='left').filter(pl.col('metric_key').is_not_null())
    expected_pool = set(expected.unique(subset=['query_id', 'metric_key'], keep='first',
        maintain_order=True).select('query_id', 'metric_key', 'smiles').iter_rows())
    fits, values, pools, baseline_bindings = {}, {}, {}, {}
    for arm in ARMS:
        score_dir = baseline_score if arm == 'baseline' else runs[arm][1].resolve()
        if out.is_relative_to(score_dir):
            raise ValueError('report cannot replace score artifacts')
        scored = read(score_dir / 'receipt.json')
        if scored['variant'] != arm or scored['packet_sha256'] != sources[str(packet / 'manifest.json')]:
            raise ValueError('score variant/population differs')
        binding = scored['baseline']
        cache_path = Path(binding['path']).resolve()
        if out.is_relative_to(cache_path) or bind(cache_path / 'complete.json') != binding['complete_sha256']:
            raise ValueError('baseline cache binding differs')
        baseline_bindings[arm] = (str(cache_path), binding['complete_sha256'])
        if arm == 'baseline':
            if scored['checkpoint_sha256'] is not None:
                raise ValueError('baseline must have no fitted checkpoint')
            cache = BaselineScores(cache_path, packet)
            if cache.manifest_sha256 != binding['complete_sha256']:
                raise ValueError('loaded baseline marker differs')
            complete = read(cache.manifest_path)
            for path, expected_hash in complete['bindings'].items():
                if bind(path) != expected_hash:
                    raise ValueError('baseline source differs')
            for name, expected_hash in complete['outputs'].items():
                if bind(cache_path / name) != expected_hash:
                    raise ValueError('baseline scalar payload differs')
        else:
            fit_dir = runs[arm][0].resolve()
            if out.is_relative_to(fit_dir):
                raise ValueError('report cannot replace fit artifacts')
            fit, plan, completion = [read(fit_dir / n) for n in ('receipt.json', 'plan.json', 'checkpoint.json')]
            if (fit['variant'] != arm or fit['selection'] != 'fixed-exposure-final'
                    or fit['recipe']['epochs'] != 8 or not fit['model']['residual']
                    or fit['model']['peak_messages'] != (arm == 'residual-full')
                    or not fit['model']['relations'] or fit['model']['structure_only']
                    or fit['population_sha256'] != scored['packet_sha256']
                    or completion['receipt_sha256'] != sources[str(fit_dir / 'receipt.json')]
                    or completion['checkpoint_sha256'] != bind(fit_dir / 'final.pt')
                    or completion['checkpoint_sha256'] != scored['checkpoint_sha256']
                    or any(fit.get(k) != v for k, v in plan.items() if k != 'resume_contract')
                    or [e['epoch'] for e in fit['epochs']] != list(range(1, 9))
                    or (fit['baseline']['path'], fit['baseline']['complete_sha256']) != baseline_bindings[arm]
                    or fit['baseline']['coefficient'] != 1.):
                raise ValueError('fit/checkpoint/baseline/exposure differs')
            for key, path in (('frozen_sha256', packet / 'frozen/manifest.json'),
                              ('observations_sha256', packet / 'observations/manifest.json')):
                if bind(path) != fit[key]:
                    raise ValueError('fit representation differs')
            for path, expected_hash in fit['code'].items():
                if bind(path) != expected_hash:
                    raise ValueError('fit source differs')
            fits[arm] = fit
        if bind(score_dir / 'scores.parquet') != scored['scores_sha256']:
            raise ValueError('score payload differs')
        rows = pl.read_parquet(score_dir / 'scores.parquet')
        if (rows.height != len(expected_pool)
                or set(rows.select('query_id', 'metric_key', 'smiles').iter_rows()) != expected_pool
                or not rows.filter(pl.col('supported'))['action_score'].is_finite().all()):
            raise ValueError('candidate payload differs or supported score nonfinite')
        pools[arm] = rows.select('query_id', 'metric_key', 'smiles', 'supported',
                                 'eligible_acquisitions').sort(['query_id', 'metric_key'])
        if arm == 'baseline':
            baseline_numeric = validate_baseline(cache, evaluation.to_dicts(), rows)
        metrics = ranking_metrics(queries.to_dicts(), rows.to_dicts())
        bind(score_dir / 'per_query.parquet')
        if pl.read_parquet(score_dir / 'per_query.parquet').sort('query_id').to_dicts() != sorted(
                metrics, key=lambda r: r['query_id']):
            raise ValueError('per-query metrics differ from bound scores')
        values[arm] = {r['query_id']: r for r in metrics}
    full, summary = (fits[a] for a in ARMS[1:])
    def exposure(receipt):
        return [{k: e[k] for k in ('query_windows', 'optimizer_steps', 'cumulative_optimizer_steps')}
                for e in receipt['epochs']]
    if (len(set(baseline_bindings.values())) != 1
            or any(not pools[a].equals(pools['baseline']) for a in ARMS[1:])
            or any(full[k] != summary[k] for k in (*helpers.MATCHED, 'baseline'))
            or {k: v for k, v in full['model'].items() if k != 'peak_messages'}
            != {k: v for k, v in summary['model'].items() if k != 'peak_messages'}
            or exposure(full) != exposure(summary)):
        raise ValueError('arms differ in baseline, source, support, config or training exposure')
    for function in (ranking_metrics, cell_metrics):
        path = Path(function.__code__.co_filename).resolve()
        if full['code'].get(str(path)) != bind(path):
            raise ValueError('executing metric helper is unbound')
    source_manifest = source_manifest.resolve()
    attestation = read(source_manifest)
    for path, expected_hash in full['code'].items():
        path = Path(path)
        if path.parent.name != 'action_evidence' or path.parent.parent.name != 'casmi':
            raise ValueError('unexpected fit module source location')
        relative = 'src/casmi/action_evidence/' + path.name
        if attestation.get(relative) != expected_hash:
            raise ValueError('external execution source attestation differs from fit source')
    result = {'schema': 'action-residual-report-v1', 'scope': 'exploratory inspected128-query fixed8-epoch '
        'full-fragment FCP scalar plus learned residual; not fresh confirmation, W1 uplift or leaderboard evidence',
        'baseline_trained': False, 'roles': {}, 'learning_curves': {a: r['epochs'] for a, r in fits.items()},
        'baseline_numeric_validation': baseline_numeric,
        'external_execution_source_manifest': str(source_manifest),
        'training_compute_seconds': {a: sum(e['epoch_compute_seconds'] for e in r['epochs']) for a, r in fits.items()},
        'training_exposure': {k: full[k] for k in ('recipe', 'episodes_per_epoch',
            'training_metric_identities', 'skipped_training', 'weighting')}}
    for role in ('test', 'dev'):
        ids = evaluation.filter(pl.col('evaluation_role') == role)['query_id'].to_list()
        selected = {a: [values[a][qid] for qid in ids] for a in ARMS}
        result['roles'][role] = {'arms': {a: helpers.summarize(r) for a, r in selected.items()},
            'contrasts': {a + '-minus-' + b: helpers.paired(selected[a], values[b]) for a, b in
                (('residual-full', 'baseline'), ('residual-summary-only', 'baseline'),
                 ('residual-full', 'residual-summary-only'))}}
    for path in (Path(__file__), Path(helpers.__file__), Path(inspect.getfile(BaselineScores))):
        bind(path)
    result['sources'] = sources
    if any(sha256(Path(p)) != expected_hash for p, expected_hash in sources.items()):
        raise ValueError('report source changed before publication')
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.pending')
    try:
        write_json(pending, result)
        os.link(pending, out)
    finally:
        pending.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'baseline-score', 'full-fit', 'full-score', 'summary-fit', 'summary-score', 'out',
                 'source-manifest'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.packet, args.baseline_score, {'residual-full': (args.full_fit, args.full_score),
        'residual-summary-only': (args.summary_fit, args.summary_score)}, args.out, args.source_manifest)


if __name__ == '__main__':
    main()
