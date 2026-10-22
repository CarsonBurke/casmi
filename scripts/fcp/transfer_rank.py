"""One paired jitter index/outer fold on frozen W1 dependencies (CPU through mlq)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import polars as pl


def paired_jitter(deltas, keys, source, channel, fit):
    """Keyed draws: adding a feature cannot change any existing perturbation."""
    if fit == 0:
        return np.zeros(len(keys))
    if not len(deltas) or not np.isfinite(deltas).all():
        raise ValueError('invalid empirical rescoring deltas')
    indices = [int.from_bytes(hashlib.sha256(f'{fit}:{source}:{channel}:{q}:{k}'.encode()).digest()[:8], 'little') % len(deltas)
               for q, k in keys]
    return deltas[indices]


def fit_outer(rank, candidates, queries, fixed_folds, outer, popularity, *, rounds=600,
              max_neg=2000, non_np_share=.22, hard_neg=500, hard_by='joint_mean', params=None):
    """Single-fold port of archived fit_oof; same features, weights, samples and tree recipe.

    One booster learns both original and cleared training copies. It predicts both
    worlds; those are not separate boosters or independently trained models.
    """
    from casmi.eval.report import query_weights
    params = {**rank.PARAMS, **(params or {}), 'seed': 0}
    names = rank.features(candidates.head(0))[1]
    cleared_names = [n for n in rank.np_features(candidates) if n in names]
    qids = candidates['qid'].to_numpy()
    uq, qi = np.unique(qids, return_inverse=True)
    if len(fixed_folds) != len(uq):
        raise ValueError('fold universe differs from candidate queries')
    fold = fixed_folds[qi]
    label = candidates['is_true'].cast(pl.Int32).to_numpy()
    weights = dict(query_weights(queries, popularity, pools={'np': 1., 'pub': 1.}).iter_rows())
    weight = np.array([weights.get(q, 0.) for q in uq.tolist()])
    trained = np.isin(uq, list(weights)) & (np.bincount(qi, label == 1, len(uq)) > 0)
    member = np.isin(uq, rank.member_truth_queries(candidates))
    copied = member & trained & (non_np_share > 0)
    weight_copy = non_np_share * weight
    weight[copied] *= 1 - non_np_share
    keep = trained[qi] & (fold != outer)
    if max_neg is not None:
        random = np.random.default_rng(0).random(len(qids))
        ordinal = pl.DataFrame({'q': qids, 'r': random}).select(pl.col('r').rank('ordinal').over('q'))['r'].to_numpy()
        sampled = ordinal <= max_neg
        if hard_neg:
            hard = candidates.select(pl.col(hard_by).rank('ordinal', descending=True).over('qid'))[hard_by].to_numpy()
            sampled |= hard <= hard_neg
        keep &= (label == 1) | sampled
    train_rows, aug_rows = np.flatnonzero(keep), np.flatnonzero(keep & copied[qi])
    x = np.empty((len(train_rows), len(names)), np.float32)
    augmented = np.empty((len(aug_rows), len(names)), np.float32)
    n = n_aug = 0
    for rows, block, matrix in rank.feature_blocks(candidates, names, trained[qi] & (fold != outer)):
        selected = matrix[keep[rows]]
        x[n:n + len(selected)] = selected
        n += len(selected)
        copy = copied[qi[rows]]
        if copy.any():
            rank.clear_np(block, matrix, copy, names, cleared_names)
            selected = matrix[keep[rows] & copy]
            augmented[n_aug:n_aug + len(selected)] = selected
            n_aug += len(selected)
    if n != len(train_rows) or n_aug != len(aug_rows):
        raise ValueError('feature preparation lost training rows')
    fold_params = {**params, 'num_threads': max(1, params['num_threads'] // 5)}
    dataset = rank._dataset(np.concatenate([x, augmented]), names,
        np.concatenate([label[train_rows], label[aug_rows]]),
        np.concatenate([qids[train_rows].astype(np.int64), qids[aug_rows].astype(np.int64) + rank.NON_NP_QID]),
        np.concatenate([weight[qi[train_rows]], weight_copy[qi[aug_rows]]]), fold_params)
    booster = rank.lgb.train(fold_params, dataset, num_boost_round=rounds)
    del dataset, x, augmented
    oof = np.full(len(candidates), -np.inf)
    non_np = oof.copy()
    for rows, block, matrix in rank.feature_blocks(candidates, names, fold == outer):
        oof[rows] = booster.predict(matrix, num_threads=params['num_threads'])
        non_np[rows] = oof[rows]
        changed = rank.clear_np(block, matrix, member[qi[rows]], names, cleared_names)
        if len(changed):
            non_np[rows[changed]] = booster.predict(matrix[changed], num_threads=params['num_threads'])
    return oof, non_np, booster


def merge_outer(rank, full, short, oof, cleared, qids):
    """Exclude non-outer sentinels before computing the finite shortlist lift."""
    selected_full = full['qid'].is_in(pl.Series(qids).implode()).to_numpy()
    selected_short = full.filter(pl.Series(short))['qid'].is_in(pl.Series(qids).implode()).to_numpy()
    if not np.isfinite(oof[selected_short]).all() or not np.isfinite(cleared[selected_short]).all():
        raise ValueError('nonfinite selected outer ranker outputs')
    return rank.above_stage1(full.filter(pl.Series(selected_full)), short[selected_full],
                            oof[selected_short], cleared[selected_short])


def exact_query_metrics(candidates: pl.DataFrame, score: str, suffix: str) -> pl.DataFrame:
    """Historical calibration's random-tie expected RR, truncated at rank 25.

    Other metric-equivalent truth rows never displace the best truth. Missing
    truths score zero. All-negative-infinity lists retain the historical random
    tie convention and are flagged explicitly rather than silently called useful.
    Midrank is diagnostic only; reciprocal midrank is not expected reciprocal rank.
    """
    if not candidates['qid'].is_sorted():
        raise ValueError('query metric input must be sorted by qid')
    qids = candidates['qid'].to_numpy()
    if not len(qids):
        raise ValueError('query metric input is empty')
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    truth = candidates['is_true'].fill_null(False).to_numpy()
    values = candidates[score].cast(pl.Float64).to_numpy()
    values = np.where(np.isnan(values), -np.inf, values)
    best_truth = np.maximum.reduceat(np.where(truth, values, -np.inf), starts)
    present = np.logical_or.reduceat(truth, starts)
    truth_per_row = np.repeat(best_truth, np.diff(np.r_[starts, len(values)]))
    better = np.add.reduceat((~truth & (values > truth_per_row)).astype(np.int64), starts)
    tied = np.add.reduceat((~truth & (values == truth_per_row)).astype(np.int64), starts)
    harmonic = np.r_[0., np.cumsum(1 / np.arange(1, 26))]
    expected = (harmonic[np.minimum(better + tied + 1, 25)] - harmonic[np.minimum(better, 25)]) / (tied + 1)
    top1 = np.where(present & (better == 0), 1 / (tied + 1), 0.)
    return pl.DataFrame({'qid': qids[starts], f'better_{suffix}': better, f'tied_{suffix}': tied,
                        f'rr_{suffix}': np.where(present, expected, 0.), f'top1_{suffix}': top1,
                        f'missing_truth_{suffix}': ~present,
                        f'all_scores_negative_inf_{suffix}': np.logical_and.reduceat(np.isneginf(values), starts),
                        f'truth_score_nonfinite_{suffix}': present & ~np.isfinite(best_truth),
                        f'rank_{suffix}': np.where(present, 1 + better + .5 * tied, np.nan)}).with_columns(
        pl.col(f'rank_{suffix}').fill_nan(None))

def run(args):
    spec = importlib.util.spec_from_file_location('fcp_frozen_coordinator', Path(__file__).with_name('coordinator.py'))
    coordinator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(coordinator)
    coordinator.verify_worker(args.manifest, 'rank_source', Path(__file__))
    from casmi.studies.s2_sensitivity import rescoring_deltas

    from casmi import rank
    from casmi.eval.report import truth_popularity
    from casmi.queries import read_queries
    manifest = json.loads(args.manifest.read_text())
    out = Path(manifest['out'])
    full, short = rank.stage2_shortlist(Path(manifest['inputs']['pool']['path']), Path(manifest['inputs']['stage1']['path']), 500)
    rows = np.flatnonzero(short)
    candidates = rank.read_pool(Path(manifest['inputs']['pool']['path']), rows=rows)
    frozen = pl.read_parquet(Path(manifest['inputs']['shortlist']['path']), columns=rank.KEYS).sort(rank.KEYS)
    if not candidates.select(rank.KEYS).equals(frozen):
        raise ValueError('production stage-2 shortlist differs from frozen scoring rows')
    for name in ('inverse', 'library', 'analogs'):
        candidates = rank.aligned(candidates, rank.load_scores(manifest['inputs'][name]['path'], full.select(rank.KEYS), rows))
    sources = {'w1': ['v2'], 'ctl_replace': ['control'], 'query_replace': ['query'],
               'ctl_add': ['v2', 'control'], 'query_add': ['v2', 'query']}[args.system]
    deltas = rescoring_deltas(*(Path(manifest['inputs'][name]['path']) for name in ('jitter_a', 'jitter_b')))
    for source in sources:
        score_path = Path(manifest['evidence'][source]['scores'])
        score = pl.read_parquet(score_path)
        readout = pl.read_parquet(out / 'readouts' / source / f'outer{args.outer}.parquet')
        score = score.join(readout, on=rank.KEYS, how='left')
        for channel in ('fwd_ll', 'fwd_readout'):
            draw = paired_jitter(deltas, list(score.select(rank.KEYS).iter_rows()), source, channel, args.fit)
            score = score.with_columns((pl.col(channel) + pl.Series(draw)).alias(channel))
        # For addition the original source preserves its feature names; new evidence has a namespace.
        prefix = source if len(sources) > 1 and source != 'v2' else None
        candidates = rank.aligned(candidates, rank.named_scores(score, prefix))
    mapping = pl.read_parquet(out / 'folds.parquet')
    lookup = dict(mapping.select('qid', 'fold').iter_rows())
    uq = candidates['qid'].unique().sort().to_numpy()
    fixed = np.array([lookup[int(q)] for q in uq])
    def frozen_folds(n, folds, seed=0):
        if n != len(uq) or folds != 5:
            raise ValueError('ranker requested unmatched fold universe')
        return fixed.copy()
    rank.query_folds = frozen_folds
    with contextlib.redirect_stdout(io.StringIO()):
        oof, cleared, booster = fit_outer(rank, candidates,
            read_queries(Path(manifest['inputs']['queries']['path'])), fixed, args.outer, truth_popularity(full))
    qids = mapping.filter(pl.col('fold') == args.outer)['qid']
    ranked = merge_outer(rank, full, short, oof, cleared, qids.to_list())
    folder = out / 'fits' / args.system / f'fit{args.fit}'
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f'outer{args.outer}.partial'
    ranked.select('qid', 'ik14', 'is_true', 'rank_score', 'rank_score_non_np').write_parquet(temporary)
    temporary.replace(folder / f'outer{args.outer}.parquet')
    default = exact_query_metrics(ranked, 'rank_score', 'default')
    non_np = exact_query_metrics(ranked, 'rank_score_non_np', 'non_np')
    rr = mapping.filter(pl.col('fold') == args.outer).join(default, on='qid', how='left').join(non_np, on='qid', how='left')
    rr = rr.with_columns(pl.col('rr_default', 'rr_non_np', 'top1_default', 'top1_non_np').fill_null(0.),
                        pl.col('missing_truth_default', 'missing_truth_non_np').fill_null(True),
                        pl.col('all_scores_negative_inf_default', 'all_scores_negative_inf_non_np',
                               'truth_score_nonfinite_default', 'truth_score_nonfinite_non_np').fill_null(False))
    rr = rr.with_columns((.78 * pl.col('rr_default') + .22 * pl.col('rr_non_np')).alias('rr'),
                         (.78 * pl.col('top1_default') + .22 * pl.col('top1_non_np')).alias('top1'))
    temporary = folder / f'outer{args.outer}.rr.partial'
    rr.write_parquet(temporary)
    temporary.replace(folder / f'outer{args.outer}.rr.parquet')
    booster.save_model(folder / f'outer{args.outer}.txt')
    evidence = {'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'system': args.system, 'fit': args.fit, 'outer': args.outer,
        'outputs': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in folder.glob(f'outer{args.outer}.*') if path.suffix != '.json'}}
    temporary = folder / f'outer{args.outer}.json.partial'
    temporary.write_text(json.dumps(evidence, indent=2))
    temporary.replace(folder / f'outer{args.outer}.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--system', choices=['w1', 'ctl_replace', 'query_replace', 'ctl_add', 'query_add'], required=True)
    parser.add_argument('--outer', type=int, choices=range(5), required=True)
    parser.add_argument('--fit', type=int, choices=range(8), required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
