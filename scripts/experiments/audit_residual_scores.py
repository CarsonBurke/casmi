"""Descriptive saved-score arithmetic only; no model, fitting or score adjustment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
import polars as pl

ARMS = ('baseline', 'residual-full', 'residual-summary-only')
KEYS = ['query_id', 'metric_key', 'smiles']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def correlation(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def ranking(query, rows):
    ordered = sorted(rows, key=lambda r: (-r['action_score'], r['metric_key']))
    keys = [r['metric_key'] for r in ordered]
    truth = next((r for r in ordered if r['metric_key'] == query['truth_key']), None)
    rank = keys.index(query['truth_key']) + 1 if truth and truth['supported'] else None
    return {'query_id': query['query_id'], 'cell': query['cell'],
            'rr25': 1 / rank if rank and rank <= 25 else 0., 'top1': rank == 1,
            'pool_recall': truth is not None, 'supported_truth': bool(truth and truth['supported'])}


def describe(query, baseline_rows, residual_rows):
    """Differences and paired margins, retaining the full query denominator."""
    baseline = {r['metric_key']: r for r in baseline_rows}
    residual = {r['metric_key']: r for r in residual_rows}
    if set(baseline) != set(residual) or len(baseline) != len(baseline_rows) or len(residual) != len(residual_rows):
        raise ValueError('candidate identities differ or duplicate')
    for key, a in baseline.items():
        b = residual[key]
        if any(a[k] != b[k] for k in ('smiles', 'supported', 'eligible_acquisitions', 'total_acquisitions')):
            raise ValueError('candidate spelling/support differs')
        for row in (a, b):
            if (row['total_acquisitions'] != len(query['spectra'])
                    or not 0 <= row['eligible_acquisitions'] <= row['total_acquisitions']
                    or row['supported'] != (row['eligible_acquisitions'] > 0)):
                raise ValueError('candidate support/acquisition metadata differs')
            if (row['supported'] and (not np.isfinite(row['action_score']) or row['eligible_acquisitions'] <= 0)
                    or not row['supported'] and row['action_score'] != -float('inf')):
                raise ValueError('score finite/support contract differs')
    keys = sorted(k for k, r in baseline.items() if r['supported'])
    base = np.array([baseline[k]['action_score'] for k in keys])
    delta = np.array([residual[k]['action_score'] - baseline[k]['action_score'] for k in keys])
    centered = delta - delta.mean() if len(delta) else delta
    base_std = float(base.std()) if len(base) else 0.
    delta_std = float(centered.std()) if len(delta) else 0.
    before, after = ranking(query, baseline_rows), ranking(query, residual_rows)
    out = {'query_id': query['query_id'], 'role': query['evaluation_role'], 'cell': query['cell'],
        'pool': query['cell'].split('/')[0], 'queries': 1, 'candidate_count': len(baseline),
        'supported_candidates': len(keys), 'acquisition_count': len(query['spectra']),
        'baseline': before, 'residual': after, 'rr25_delta': after['rr25'] - before['rr25'],
        'top1_delta': int(after['top1']) - int(before['top1']),
        'baseline_correct_overturned': before['top1'] and not after['top1'],
        'common_query_offset': float(delta.mean()) if len(delta) else None,
        'baseline_population_std': base_std, 'centered_residual_population_std': delta_std,
        'centered_residual_to_baseline_std_ratio': delta_std / base_std if base_std else None,
        'centered_residual_mean_absolute': float(np.abs(centered).mean()) if len(delta) else None,
        'centered_residual_positive_candidates': int((centered > 0).sum()),
        'centered_residual_negative_candidates': int((centered < 0).sum()),
        'correlation_centered_delta_baseline_score': correlation(centered, base),
        'correlation_centered_delta_smiles_character_length': correlation(centered,
            [len(baseline[k]['smiles']) for k in keys]),
        'correlation_centered_delta_eligible_acquisitions': correlation(centered,
            [baseline[k]['eligible_acquisitions'] for k in keys]),
        'baseline_hardest_rival_pair': None, 'residual_hardest_rival_pair': None}
    truth = query['truth_key']
    rivals = [k for k in keys if k != truth]
    if truth in keys and rivals:
        for name, scored in (('baseline', baseline), ('residual', residual)):
            rival = min(rivals, key=lambda k: (-scored[k]['action_score'], k))
            base_margin = baseline[truth]['action_score'] - baseline[rival]['action_score']
            delta_margin = (residual[truth]['action_score'] - baseline[truth]['action_score']
                            - residual[rival]['action_score'] + baseline[rival]['action_score'])
            final_margin = residual[truth]['action_score'] - residual[rival]['action_score']
            out[name + '_hardest_rival_pair'] = {'rival_metric_key': rival,
                'baseline_true_minus_rival': base_margin, 'residual_true_minus_rival_change': delta_margin,
                'final_true_minus_rival': final_margin,
                'baseline_nonnegative_to_final_negative': base_margin >= 0 and final_margin < 0}
    return out


def aggregate(rows):
    optional = ('centered_residual_to_baseline_std_ratio', 'baseline_population_std',
                'centered_residual_population_std', 'common_query_offset',
                'correlation_centered_delta_baseline_score',
                'correlation_centered_delta_smiles_character_length',
                'correlation_centered_delta_eligible_acquisitions')
    summaries = {}
    for key in optional:
        values = [r[key] for r in rows if r[key] is not None]
        summaries[key] = {'available_queries': len(values),
            'median': float(np.median(values)) if values else None,
            'p10': float(np.quantile(values, .1)) if values else None,
            'p90': float(np.quantile(values, .9)) if values else None}
    pairs = [r['baseline_hardest_rival_pair'] for r in rows if r['baseline_hardest_rival_pair'] is not None]
    return {'queries': len(rows), 'baseline_mrr25': sum(r['baseline']['rr25'] for r in rows) / len(rows),
        'residual_mrr25': sum(r['residual']['rr25'] for r in rows) / len(rows),
        'baseline_top1': sum(r['baseline']['top1'] for r in rows) / len(rows),
        'residual_top1': sum(r['residual']['top1'] for r in rows) / len(rows),
        'baseline_correct_overturned_queries': [r['query_id'] for r in rows if r['baseline_correct_overturned']],
        'missing_or_unsupported_truth_queries': [r['query_id'] for r in rows if not r['baseline']['supported_truth']],
        'true_vs_baseline_hardest_rival_delta_negative': sum(p['residual_true_minus_rival_change'] < 0 for p in pairs),
        'true_vs_baseline_hardest_rival_delta_positive': sum(p['residual_true_minus_rival_change'] > 0 for p in pairs),
        'paired_margin_queries': len(pairs), 'distribution_summaries': summaries,
        'correlation_residual_spread_acquisition_count': correlation(
            [r['centered_residual_population_std'] for r in rows], [r['acquisition_count'] for r in rows]),
        'correlation_residual_spread_candidate_count': correlation(
            [r['centered_residual_population_std'] for r in rows], [r['candidate_count'] for r in rows])}


def audit(report_path: Path, packet: Path, out: Path):
    report_path, packet, out = (p.resolve() for p in (report_path, packet, out))
    if out.exists() or out.is_relative_to(packet) or out.is_relative_to(report_path.parent / 'scores'):
        raise ValueError('new external audit output required')
    sources = {}

    def read(path):
        path = Path(path).resolve()
        sources[str(path)] = sha(path)
        return path

    upstream = json.loads(read(report_path).read_text())
    manifest_path = read(packet / 'manifest.json')
    if sources[str(manifest_path)] != upstream['sources'][str(manifest_path)]:
        raise ValueError('upstream population manifest binding differs')
    manifest = json.loads(manifest_path.read_text())
    for name in ('queries.parquet', 'candidates.parquet'):
        path = read(packet / name)
        if sources[str(path)] != manifest['outputs'][name] or sources[str(path)] != upstream['sources'][str(path)]:
            raise ValueError('population source binding differs')
    queries = pl.read_parquet(packet / 'queries.parquet').filter(pl.col('split') != 'train').to_dicts()
    roles = {role: sum(q['evaluation_role'] == role for q in queries) for role in ('dev', 'test')}
    if len(queries) != 128 or roles != {'dev': 64, 'test': 64} or len({q['query_id'] for q in queries}) != 128:
        raise ValueError('exact inspected128-query role denominator required')
    expected = pl.read_parquet(packet / 'candidates.parquet').filter(
        pl.col('query_id').is_in([q['query_id'] for q in queries])).filter(pl.col('metric_key').is_not_null())
    expected = set(expected.unique(subset=['query_id', 'metric_key'], keep='first', maintain_order=True).select(KEYS).iter_rows())
    tables, grouped = {}, {}
    for arm in ARMS:
        folder = report_path.parent / 'scores' / arm
        path = read(folder / 'scores.parquet')
        metrics_path = read(folder / 'per_query.parquet')
        if any(sources[str(p)] != upstream['sources'][str(p)] for p in (path, metrics_path)):
            raise ValueError('published score source binding differs')
        tables[arm] = pl.read_parquet(path)
        if tables[arm].height != len(expected) or set(tables[arm].select(KEYS).iter_rows()) != expected:
            raise ValueError('candidate triple preservation differs')
        grouped[arm] = {q['query_id']: [] for q in queries}
        for row in tables[arm].to_dicts():
            grouped[arm][row['query_id']].append(row)
        saved = {r['query_id']: r for r in pl.read_parquet(metrics_path).to_dicts()}
        if set(saved) != set(grouped[arm]):
            raise ValueError('per-query metric denominator differs')
        for q in queries:
            measured = ranking(q, grouped[arm][q['query_id']])
            if any(saved[q['query_id']][key] != value for key, value in measured.items()):
                raise ValueError('deterministic ranking metrics differ')
    arms = {}
    for arm in ARMS[1:]:
        rows = [describe(q, grouped['baseline'][q['query_id']], grouped[arm][q['query_id']]) for q in queries]
        arms[arm] = {'per_query': rows, 'all': aggregate(rows),
            **{axis: {label: aggregate([r for r in rows if r[axis] == label])
                      for label in sorted({r[axis] for r in rows})} for axis in ('role', 'cell', 'pool')}}
    result = {'schema': 'residual-saved-score-audit-v1', 'arms': arms,
        'arithmetic_runtime': {'numpy': np.__version__, 'polars': pl.__version__},
        'scope': 'descriptive CPU arithmetic on inspected exploratory128 queries; no fit, sweep or score adjustment',
        'upstream_baseline_numeric_validation': upstream['baseline_numeric_validation'],
        'interpretation_limits': ['Finite initial parity validates implementation, not learned generalization.',
            'Centered deltas remove query-common offsets; spread ratios are undefined for constant baseline scores.',
            'Character length and correlations are descriptive proxies, not causal calibration or chemistry explanations.',
            'Margins compare the same fixed truth/rival pair; no optimized temperature or fusion is selected.']}
    read(Path(__file__))
    result['sources'] = sources
    if any(sha(p) != expected_hash for p, expected_hash in sources.items()):
        raise ValueError('audit source changed before publication')
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.pending')
    try:
        with pending.open('x') as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, out)
    finally:
        pending.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('report', 'packet', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    audit(args.report, args.packet, args.out)


if __name__ == '__main__':
    main()
