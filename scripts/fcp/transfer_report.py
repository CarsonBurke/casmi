"""Paired transfer readouts with TensorBoard metrics and a compact evidence report.

This reports fixed headline, historical joint composition/obscurity and cost
gates when a bound cost record is supplied. Query RR averages across jitter fits rather than
averaging candidate scores and silently turning the contrast into an ensemble.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

SYSTEMS = ('w1', 'ctl_replace', 'query_replace', 'ctl_add', 'query_add')
CONTRASTS = (('ctl_replace', 'w1'), ('query_replace', 'w1'), ('ctl_add', 'w1'),
             ('query_add', 'w1'), ('query_replace', 'ctl_replace'), ('query_add', 'ctl_add'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def subset_weights(population: pl.DataFrame, subset: pl.DataFrame) -> pl.DataFrame:
    """Retain frozen within-cell weight ratios and original pool/class masses."""
    if population['qid'].n_unique() != len(population) or subset['qid'].n_unique() != len(subset):
        raise ValueError('query populations must contain unique IDs')
    if not set(subset['qid']) <= set(population['qid']):
        raise ValueError('subset contains queries outside the frozen population')
    masses = population.group_by('pool', 'cls').agg(pl.col('w').sum().alias('mass'))
    q = population.join(subset.select('qid'), on='qid', how='inner')
    if set(q.select('pool', 'cls').iter_rows()) != set(masses.select('pool', 'cls').iter_rows()):
        raise ValueError('subset lacks a required headline cell; do not extrapolate silently')
    q = q.join(masses, on=['pool', 'cls']).with_columns(
        (pl.col('w') / pl.col('w').sum().over('pool', 'cls') * pl.col('mass')).alias('w'))
    return q.drop('mass').sort('qid')


def paired_summary(q: pl.DataFrame, values: np.ndarray, replicates: int = 10000) -> dict:
    """Molecule/query paired resampling, fixed cells, uncertainty separate from jitter."""
    if values.shape != (len(q), len(SYSTEMS)) or not np.isfinite(values).all():
        raise ValueError('finite query x system reciprocal ranks required')
    if q['metric_key'].n_unique() != len(q):
        raise ValueError('repeated metric identities require a clustered protocol before resampling')
    if replicates < 1:
        raise ValueError('positive bootstrap replicates required')
    weights = q['w'].to_numpy()
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('positive finite frozen query weights required')
    point = weights @ values
    rng = np.random.default_rng(20261012)
    totals = np.zeros((replicates, len(SYSTEMS)))
    for cell in q.partition_by('pool', 'cls', maintain_order=True):
        positions = np.flatnonzero(np.isin(q['qid'].to_numpy(), cell['qid'].to_numpy()))
        w, rr = weights[positions], values[positions]
        for start in range(0, replicates, 256):
            count = min(256, replicates - start)
            indices = rng.integers(len(w), size=(count, len(w)))
            ws = w[indices]
            totals[start:start + count] += w.sum() * np.einsum('bq,bqs->bs', ws, rr[indices]) / ws.sum(1)[:, None]
    result = {f'{system}/headline': float(point[i]) for i, system in enumerate(SYSTEMS)}
    for arm, control in CONTRASTS:
        i, j = SYSTEMS.index(arm), SYSTEMS.index(control)
        delta = totals[:, i] - totals[:, j]
        low, high = np.quantile(delta, [.05, .95])
        prefix = f'{arm}_minus_{control}'
        result.update({prefix + '/delta': float(point[i] - point[j]), prefix + '/ci90_low': float(low),
                       prefix + '/ci90_high': float(high), prefix + '/p_better': float((delta > 0).mean()),
                       prefix + '/jitter_mean_rr_rescued_queries': float(((values[:, i] > 0) & (values[:, j] == 0)).sum()),
                       prefix + '/jitter_mean_rr_lost_queries': float(((values[:, i] == 0) & (values[:, j] > 0)).sum())})
    return result


def posterior_summary(q: pl.DataFrame, worlds: np.ndarray, posterior: dict,
                      weights_at: np.ndarray, replicates: int = 10000) -> dict:
    """Historical joint composition/obscurity integration with paired query noise.

    NP/PUB are reserved outer IDs; U uses separately declared e180/C2 diagnostics.
    Zero Z is inherited from the historical calibration, not new reach evidence.
    Worlds are default and cleared reciprocal ranks, before the fixed .22 mixture.
    """
    components = tuple(str(c) for c in posterior['components'])
    if components != ('C1', 'C1n', 'C2', 'C2n', 'U', 'C3', 'Z'):
        raise ValueError('historical posterior components differ')
    if worlds.shape != (len(q), len(SYSTEMS), 2) or not np.isfinite(worlds).all():
        raise ValueError('finite raw and cleared query worlds required')
    if q['metric_key'].n_unique() != len(q):
        raise ValueError('repeated identities require clustered resampling')
    grid = posterior['grid_counts'].astype(float) / int(posterior['denominator'])
    probabilities = posterior['weights']
    if probabilities.shape != (len(weights_at), len(grid)) or weights_at.shape[1] != len(q):
        raise ValueError('posterior weight dimensions differ')
    if not np.isclose(probabilities.sum(), 1) or not np.isfinite(weights_at).all():
        raise ValueError('invalid posterior/query weights')
    selections = []
    for cls, world in (('C1', 0), ('C1', 1), ('C2', 0), ('C2', 1), ('U', 0), ('C3', 0)):
        mask = ((q['pool'].to_numpy() == 'e180') & (q['cls'].to_numpy() == 'C2')) if cls == 'U' else (
            np.isin(q['pool'].to_numpy(), ['np', 'pub']) & (q['cls'].to_numpy() == cls))
        rows = np.flatnonzero(mask)
        if not len(rows):
            raise ValueError(f'posterior component {cls} has no observed queries')
        selections.append((rows, world, cls == 'U'))
    means = np.zeros((len(weights_at), 7, len(SYSTEMS)))
    for a in range(len(weights_at)):
        for c, (rows, world, uniform) in enumerate(selections):
            weights = np.ones(len(rows)) if uniform else weights_at[a, rows]
            if weights.sum() <= 0:
                raise ValueError('posterior component has zero weight')
            means[a, c] = (weights / weights.sum()) @ worlds[rows, :, world]
    mass = probabilities @ grid
    point = np.einsum('ac,acs->s', mass, means)
    rng = np.random.default_rng(20261014)
    counts = np.zeros((replicates, len(q)), dtype=np.uint16)
    for cell in q.partition_by('pool', 'cls', maintain_order=True):
        rows = np.flatnonzero(np.isin(q['qid'].to_numpy(), cell['qid'].to_numpy()))
        counts[:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), replicates)
    states = rng.choice(probabilities.size, replicates, p=probabilities.ravel())
    obscurity = states // len(grid)
    composition = grid[states % len(grid)]
    totals = np.zeros((replicates, len(SYSTEMS)))
    for a in range(len(weights_at)):
        draws = np.flatnonzero(obscurity == a)
        if not len(draws):
            continue
        for c, (rows, world, uniform) in enumerate(selections):
            weights = np.ones(len(rows)) if uniform else weights_at[a, rows]
            sample = counts[np.ix_(draws, rows)] * weights
            totals[draws] += composition[draws, c, None] * (
                sample @ worlds[rows, :, world] / sample.sum(1)[:, None])
    result = {f'{system}/predicted_score': float(point[i]) for i, system in enumerate(SYSTEMS)}
    for arm, control in CONTRASTS:
        i, j = SYSTEMS.index(arm), SYSTEMS.index(control)
        delta = totals[:, i] - totals[:, j]
        low, high = np.quantile(delta, [.05, .95])
        prefix = f'{arm}_minus_{control}'
        result.update({prefix + '/delta': float(point[i] - point[j]), prefix + '/ci90_low': float(low),
                       prefix + '/ci90_high': float(high), prefix + '/p_better': float((delta > 0).mean())})
    return result


def deployment_gates(posterior_metrics, pub_metrics, cost_record):
    """Prespecified checks; incomplete cost evidence never silently passes."""
    result = {}
    for arm in SYSTEMS[1:]:
        prefix = f'{arm}_minus_w1'
        cost = None if cost_record is None else cost_record.get('systems', {}).get(arm)
        ratios = [] if cost is None else [cost.get('scoring_ratio_vs_matched_control', float('nan')),
                                         cost.get('training_step_ratio_query_vs_control', float('nan'))]
        measured = bool(ratios) and bool(np.isfinite(ratios).all()) and bool((np.asarray(ratios) > 0).all())
        evidence = {} if cost is None else cost.get('evidence_sha256', {})
        bound = bool(evidence) and all(isinstance(v, str) and len(v) == 64
                                      and all(c in '0123456789abcdef' for c in v) for v in evidence.values())
        complete = cost is not None and cost.get('complete') is True and measured and bound
        checks = {'posterior_gain_at_least_0.008': posterior_metrics[prefix + '/delta'] >= .008,
                  'pub_delta_no_worse_than_minus_0.005': pub_metrics[prefix + '/delta'] >= -.005,
                  'paired90_lower_bound_positive': posterior_metrics[prefix + '/ci90_low'] > 0,
                  'cost_evidence_complete': complete,
                  'original_matched_training_step_budget_met': complete and ratios[1] <= 1.5,
                  'original_matched_scoring_budget_met': complete and ratios[0] <= 1.5}
        result[arm] = {'checks': checks, 'passes': all(checks.values()),
                       'scope': 'original matched forward scoring/training cost gate; not total W1 latency; conditional transfer with historical upstream/selection residual'}
    return result

def report(args):
    from torch.utils.tensorboard import SummaryWriter

    from casmi.eval.report import NON_NP_SHARE, query_weights, truth_popularity
    from casmi.queries import read_queries

    manifest = json.loads(args.manifest.read_text())
    import casmi
    if Path(casmi.__file__).resolve().parents[1] != Path(manifest['rank_source']).resolve() / 'src':
        raise ValueError('report must use the frozen archived rank/weight implementation')
    out = Path(manifest['out'])
    inputs = manifest['inputs']
    # Frozen source/dependency verification is shared with the coordinator.
    import importlib.util
    coordinator_path = Path(__file__).with_name('coordinator.py')
    if not coordinator_path.exists():
        coordinator_path = Path(__file__).with_name('transfer.py')
    spec = importlib.util.spec_from_file_location('fcp_transfer_coordinator', coordinator_path)
    coordinator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(coordinator)
    coordinator.verify(manifest)
    if NON_NP_SHARE != .22:
        raise ValueError('frozen cleared-world mixture changed')
    queries = read_queries(Path(inputs['queries']['path']))
    truth = (pl.scan_parquet(inputs['pool']['path']).filter(pl.col('is_true'))
             .select('qid', 'is_true', 'pc_literature', 'pc_patents', 'pc_synonyms').collect())
    weight = query_weights(queries, truth_popularity(truth))
    keys = pl.read_parquet(out / 'folds.parquet').select('qid', 'metric_key')
    population = queries.select('qid', 'pool', 'cls').join(keys, on='qid').join(weight, on='qid')
    parts, payloads = [], {}
    for system in SYSTEMS:
        for fit in range(8):
            for outer in range(5):
                path = out / 'fits' / system / f'fit{fit}' / f'outer{outer}.rr.parquet'
                marker_path = path.parent / f'outer{outer}.json'
                marker = json.loads(marker_path.read_text())
                if (marker['manifest_sha256'] != digest(args.manifest) or marker['system'] != system
                        or marker['fit'] != fit or marker['outer'] != outer):
                    raise ValueError('RR partition marker does not bind this fit')
                if marker['outputs'].get(path.name) != digest(path):
                    raise ValueError('RR partition changed after publication')
                frame = pl.read_parquet(path)
                expected = pl.read_parquet(out / 'folds.parquet').filter(pl.col('fold') == outer)['qid']
                if frame['qid'].n_unique() != len(frame) or set(frame['qid']) != set(expected):
                    raise ValueError('RR partition lost or duplicated frozen query IDs')
                if not np.isfinite(frame.select('rr', 'rr_default', 'rr_non_np', 'top1_default', 'top1_non_np').to_numpy()).all():
                    raise ValueError('nonfinite reciprocal rank')
                mixed = .78 * frame['rr_default'].to_numpy() + .22 * frame['rr_non_np'].to_numpy()
                if not np.allclose(mixed, frame['rr'].to_numpy(), atol=1e-12, rtol=0):
                    raise ValueError('RR partition does not match frozen truth-world mixture')
                parts.append(frame.with_columns(pl.lit(system).alias('system'), pl.lit(fit).alias('fit'),
                    (.78 * pl.col('top1_default') + .22 * pl.col('top1_non_np')).alias('top1'),
                    pl.col('missing_truth_default').alias('missing_truth'),
                    pl.col('all_scores_negative_inf_default').alias('all_scores_negative_inf')))
                payloads[str(path)] = digest(path)
    observations = pl.concat(parts)
    observations.write_parquet(out / 'query_rr_by_fit.parquet')
    means = observations.group_by('qid', 'system').agg(pl.col('rr').mean(), pl.col('rr_default').mean(),
        pl.col('rr_non_np').mean(), pl.col('top1').mean(), pl.col('missing_truth').mean(), pl.col('all_scores_negative_inf').mean())
    writer = SummaryWriter(str(out / 'tb'))
    visible = {}
    try:
        for split in ('development', 'outer'):
            subset = pl.read_parquet(inputs[split]['path']).select('qid')
            q = subset_weights(population, subset)
            wide = means.pivot(on='system', index='qid', values='rr')
            q = q.join(wide, on='qid', how='left').sort('qid')
            values = q.select(SYSTEMS).to_numpy()
            summary = paired_summary(q, values, args.bootstrap)
            visible[split] = summary
            for name, value in summary.items():
                writer.add_scalar(f'{split}/{name}', value, 0)
            for cell in q.partition_by('pool', 'cls', maintain_order=True):
                label = f'{cell["pool"][0]}/{cell["cls"][0]}'
                w = cell['w'].to_numpy()
                writer.add_scalar(f'{split}/{label}/n', len(cell), 0)
                writer.add_scalar(f'{split}/{label}/n_eff', w.sum() ** 2 / (w @ w), 0)
                for system in SYSTEMS:
                    rr = cell[system].to_numpy()
                    writer.add_scalar(f'{split}/{label}/{system}/mrr', rr.mean(), 0)
                    writer.add_scalar(f'{split}/{label}/{system}/weighted_mrr', w @ rr / w.sum(), 0)
                    diagnostics = cell.select('qid', 'w').join(means.filter(pl.col('system') == system), on='qid').sort('qid')
                    writer.add_scalar(f'{split}/{label}/{system}/weighted_top1',
                                      diagnostics['w'].to_numpy() @ diagnostics['top1'].to_numpy() / w.sum(), 0)
                    writer.add_scalar(f'{split}/{label}/{system}/missing_truth_queries', diagnostics['missing_truth'].sum(), 0)
                    writer.add_scalar(f'{split}/{label}/{system}/all_scores_negative_inf_queries',
                                      diagnostics['all_scores_negative_inf'].sum(), 0)
            fits_by_system = {}
            for system in SYSTEMS:
                fitted = []
                for fit in range(8):
                    rr = observations.filter((pl.col('system') == system) & (pl.col('fit') == fit)).select('qid', 'rr')
                    aligned = q.select('qid', 'w').join(rr, on='qid').sort('qid')
                    fitted.append(float(aligned['w'].to_numpy() @ aligned['rr'].to_numpy()))
                writer.add_scalar(f'{split}/{system}/jitter_fit_sd', np.std(fitted, ddof=1), 0)
                fits_by_system[system] = np.asarray(fitted)
            for arm, control in CONTRASTS:
                delta = fits_by_system[arm] - fits_by_system[control]
                prefix = f'{split}/{arm}_minus_{control}'
                writer.add_scalar(prefix + '/paired_jitter_delta_sd', np.std(delta, ddof=1), 0)
                writer.add_scalar(prefix + '/paired_jitter_delta_min', delta.min(), 0)
                writer.add_scalar(prefix + '/paired_jitter_delta_max', delta.max(), 0)
            for c3 in (.1, .2, .39):
                mix = {'C1': (1 - c3) * .16 / .61, 'C2': (1 - c3) * .45 / .61, 'C3': c3}
                adjusted = q['w'].to_numpy() * np.asarray([mix[c] / {'C1': .16, 'C2': .45, 'C3': .39}[c] for c in q['cls']])
                for i, system in enumerate(SYSTEMS):
                    writer.add_scalar(f'{split}/c3_share_{c3}/{system}/headline', adjusted @ values[:, i], 0)
        posterior_path = Path(inputs['composition_posterior']['path'])
        posterior = dict(np.load(posterior_path, allow_pickle=False))
        outer_ids = pl.read_parquet(inputs['outer']['path']).select('qid')
        target = queries.filter(pl.col('pool') == 'e180').select('qid').vstack(outer_ids)
        qtarget = queries.join(target, on='qid').join(keys, on='qid').sort('qid')
        world_arrays = []
        for channel in ('rr_default', 'rr_non_np'):
            wide = means.pivot(on='system', index='qid', values=channel)
            world_arrays.append(qtarget.select('qid').join(wide, on='qid').sort('qid').select(SYSTEMS).to_numpy())
        worlds = np.stack(world_arrays, axis=-1)
        weights_at = []
        full_truth_popularity = truth_popularity(truth)
        for a in posterior['obscurity']:
            weights = query_weights(queries, full_truth_popularity, obscurity=float(a))
            full_population = queries.select('qid', 'pool', 'cls').join(weights, on='qid')
            restricted = subset_weights(full_population, outer_ids)
            weights_at.append(qtarget.select('qid').join(restricted.select('qid', 'w'), on='qid', how='left')
                              .with_columns(pl.col('w').fill_null(1.)).sort('qid')['w'].to_numpy())
        posterior_metrics = posterior_summary(qtarget, worlds, posterior, np.array(weights_at), args.bootstrap)
        for name, value in posterior_metrics.items():
            writer.add_scalar('outer_posterior/' + name, value, 0)
        pub = subset_weights(population, outer_ids).filter(pl.col('pool') == 'pub')
        pub = pub.with_columns(pl.col('w') / pl.col('w').sum())
        pub_wide = means.pivot(on='system', index='qid', values='rr')
        pub = pub.join(pub_wide, on='qid').sort('qid')
        pub_metrics = paired_summary(pub, pub.select(SYSTEMS).to_numpy(), args.bootstrap)
        cost_path = Path(inputs['deployment_cost']['path']) if 'deployment_cost' in inputs else (
            Path(manifest['deployment_cost_output']) if 'deployment_cost_output' in manifest else None)
        cost_record = json.loads(cost_path.read_text()) if cost_path is not None and cost_path.exists() else None
        if cost_record is not None:
            if cost_record.get('manifest_sha256') != digest(args.manifest):
                raise ValueError('cost record does not bind the current transfer manifest')
            for cost in cost_record.get('systems', {}).values():
                for path, expected in cost.get('evidence_sha256', {}).items():
                    if digest(path) != expected:
                        raise ValueError('cost measurement evidence changed: ' + path)
        gates = deployment_gates(posterior_metrics, pub_metrics, cost_record)
        visible['outer_posterior'] = posterior_metrics
        visible['deployment_gates'] = gates
        writer.flush()
    finally:
        writer.close()
    population.write_parquet(out / 'frozen_query_weights.parquet')
    meta = {'manifest_sha256': digest(args.manifest), 'fit_payloads': payloads,
            'reporter_sha256': digest(Path(__file__)), 'coordinator_sha256': digest(coordinator_path),
            'bootstrap_replicates': args.bootstrap,
            'bootstrap_rng': {'fixed_headline_query_bootstrap': 20261012, 'historical_posterior_and_query_draws': 20261014},
            'outputs': {name: digest(out / name) for name in ('query_rr_by_fit.parquet', 'frozen_query_weights.parquet')},
            'status': 'transfer_report_complete' if all(g['checks']['cost_evidence_complete'] for g in gates.values())
                      else 'transfer_quality_complete_cost_gate_pending',
            'scope': 'practical selected-recipe transfer, unequal exposure/selection opportunities; not isolated causal effect; paired jitter-mean query RR; no variant selection',
            'uncertainty': 'fixed headline: paired stratified query bootstrap; posterior: joint historical composition/obscurity draw plus paired stratified query bootstrap; both conditional on selected checkpoints/readout fits; jitter variability separate',
            'p_better': 'fraction of paired bootstrap differences above zero, not posterior probability',
            'rescues': 'positive mean RR across paired jitter fits versus zero; not a single deployed-fit rescue count',
            'weights': 'frozen full-population within-cell ratios, original cell masses restored within each split',
            'deployment_gate': gates, 'composition_posterior_sha256': digest(posterior_path),
            'posterior_U_scope': 'all e180/C2 queries: separate diagnostic, not reserved FCP outer identities',
            'posterior_Z_scope': 'all methods zero by historical calibration convention; no new reach evidence',
            'headline_metric_scope': 'fixed historical weights with calibration-concordant expected tie RR; may differ from legacy reciprocal-midrank headline at ties',
            'ranking_metric': 'exact random-tie expected RR truncated at25, concordant with historical studies.query_rr.per_query; midrank diagnostics only; missingtruthzero, allnegativeinfinity ties flagged but historicalexpectation retained',
            'deployment_cost_sha256': digest(cost_path) if cost_record is not None else None,
            'readout_recipe_scope': 'shared 20-epoch static B8 full-query recipe versus archived B32: more optimizer updates; freshly nested W1 is a matched new readout control, not historical reproduction'}
    lines = ['# FCP: conditional stage-2 transfer', '',
             'Five fixed systems, eight paired numerical jitter fits each. Query reciprocal ranks are averaged',
             'over fits; this is not a candidate-score ensemble or neural-training replication.',
             'RR uses exact random-tie expectation truncated at 25, matching historical calibration;',
             'top-1 uses tie probabilities. Midranks are diagnostic only. Missing truths count zero.',
             'Fixed headline retains historical weights; its expected-tie RR can differ from the legacy',
             'reciprocal-midrank headline when candidates tie.',
             'All-negative-infinity lists are flagged and retain the historical random-tie convention.', '',
             'Reserved NP/PUB outer identities are paired. The historical fourteen-observation composition/',
             'obscurity posterior additionally uses all e180/C2 queries as a separate U diagnostic.',
             'Historical upstream W1 dependencies and inspected/unequally trained selected recipes remain.',
             'All sources use the planned 20-epoch static full-query readout recipe (B8 at C500/P768).',
             'Historical B32 used fewer optimizer updates; freshly nested W1 is a matched new readout',
             'control, not an exact reproduction of the historical W1 readout.', '',
             '| Contrast versus freshly nested W1 | Fixed headline delta | Posterior delta [paired 90%] | Gate |',
             '|---|---:|---|---|']
    for arm in SYSTEMS[1:]:
        prefix = arm + '_minus_w1'
        post = visible['outer_posterior']
        lines.append(f"| {arm} | {visible['outer'][prefix + '/delta']:+.4f} | "
                     f"{post[prefix + '/delta']:+.4f} [{post[prefix + '/ci90_low']:+.4f}, "
                     f"{post[prefix + '/ci90_high']:+.4f}] | " + ('passes' if gates[arm]['passes'] else 'does not pass') + ' |')
    lines.extend(['', 'The gate requires posterior gain ≥ +0.008, PUB fixed-headline regression ≥ −0.005,',
                  'a positive paired 90% lower bound and measured matched forward scoring/training ratios ≤1.5.',
                  'This cost gate concerns the original neural budget, not total W1 latency.',
                  'Passing this conditional gate does not remove upstream dependence or authorize deployment.', '',
                  f"Manifest SHA256: `{digest(args.manifest)}`.",
                  f"Composition posterior SHA256: `{digest(posterior_path)}`.",
                  'Per-cell metrics, jitter sensitivity and composition sensitivity are retained in TensorBoard.',
                  'Output partitions and source hashes are bound by report_complete.json.'])
    (out / 'transfer_report.md').write_text('\n'.join(lines) + '\n')
    meta['outputs']['transfer_report.md'] = digest(out / 'transfer_report.md')
    temporary = out / 'report_complete.tmp.json'
    temporary.write_text(json.dumps(meta, indent=2) + '\n')
    temporary.replace(out / 'report_complete.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=10000)
    report(parser.parse_args())


if __name__ == '__main__':
    main()
