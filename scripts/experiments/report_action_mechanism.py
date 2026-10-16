"""Report the matched small action-evidence experiment; test and dev stay separate."""
from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

import polars as pl

from casmi.action_evidence.data import sha256, write_json
from casmi.action_evidence.runtime import cell_metrics, ranking_metrics

ARMS = ('relational', 'no-pairwise-bias', 'correspondence-broken')
MATCHED = ('recipe', 'population_sha256', 'frozen_sha256', 'observations_sha256',
           'frozen_encoder_checkpoint_sha256', 'training_metric_identities',
           'episodes_per_epoch', 'skipped_training', 'weighting', 'code', 'config_sha256')


def summarize(rows):
    if not rows:
        raise ValueError('empty evaluation role')
    return {'queries': len(rows), 'mrr25': sum(r['rr25'] for r in rows) / len(rows),
            'top1': sum(r['top1'] for r in rows) / len(rows), 'cells': cell_metrics(rows)}


def paired(treatment, control):
    pairs = [(r, control[r['query_id']]) for r in treatment]
    return {'mrr25_delta': sum(a['rr25'] - b['rr25'] for a, b in pairs) / len(pairs),
            'top1_delta': sum(int(a['top1']) - int(b['top1']) for a, b in pairs) / len(pairs),
            'rr25_improved_queries': [a['query_id'] for a, b in pairs if a['rr25'] > b['rr25']],
            'rr25_worsened_queries': [a['query_id'] for a, b in pairs if a['rr25'] < b['rr25']],
            'entered_top25': [a['query_id'] for a, b in pairs if a['rr25'] > 0 and b['rr25'] == 0],
            'exited_top25': [a['query_id'] for a, b in pairs if b['rr25'] > 0 and a['rr25'] == 0],
            'top1_rescues': [a['query_id'] for a, b in pairs if a['top1'] and not b['top1']],
            'top1_losses': [a['query_id'] for a, b in pairs if b['top1'] and not a['top1']],
            'cell_mrr25_delta': {cell: sum(a['rr25'] - b['rr25'] for a, b in pairs if a['cell'] == cell)
                / sum(a['cell'] == cell for a, _ in pairs) for cell in sorted({a['cell'] for a, _ in pairs})}}


def report(packet: Path, runs: dict[str, tuple[Path, Path]], out: Path):
    packet, out = packet.resolve(), out.resolve()
    if set(runs) != set(ARMS) or out.exists() or out.is_relative_to(packet):
        raise ValueError('three exact arms and new report outside packet required')
    sources = {}

    def bind(path):
        path = path.resolve()
        sources[str(path)] = sha256(path)
        return sources[str(path)]

    def read(path):
        expected = bind(path)
        value = json.loads(path.read_text())
        if sha256(path) != expected:
            raise ValueError('input changed while reading')
        return value

    manifest = read(packet / 'manifest.json')
    for name, expected in manifest['outputs'].items():
        if bind(packet / name) != expected:
            raise ValueError('population payload binding differs')
    queries = pl.read_parquet(packet / 'queries.parquet')
    evaluation = queries.filter(pl.col('split') != 'train')
    if (evaluation.height != 128 or evaluation['query_id'].n_unique() != 128
            or evaluation.group_by('evaluation_role').len().sort('evaluation_role').to_dicts()
            != [{'evaluation_role': 'dev', 'len': 64}, {'evaluation_role': 'test', 'len': 64}]):
        raise ValueError('complete declared dev64/test64 task required')
    candidates = pl.read_parquet(packet / 'candidates.parquet').join(
        evaluation.select('query_id'), on='query_id', how='semi', maintain_order='left')
    pool_columns = ['query_id', 'metric_key', 'smiles']
    expected_pool = set(candidates.filter(pl.col('metric_key').is_not_null()).unique(
        subset=['query_id', 'metric_key'], keep='first', maintain_order=True).select(pool_columns).iter_rows())
    receipts, metrics, reference_pool = {}, {}, None
    for arm in ARMS:
        fit, score = [p.resolve() for p in runs[arm]]
        if out.is_relative_to(fit) or out.is_relative_to(score):
            raise ValueError('report cannot replace run artifacts')
        fit_receipt, complete, score_receipt = [read(p) for p in
            (fit / 'receipt.json', fit / 'checkpoint.json', score / 'receipt.json')]
        plan = read(fit / 'plan.json')
        if (complete['receipt_sha256'] != sources[str(fit / 'receipt.json')]
                or complete['checkpoint_sha256'] != bind(fit / 'final.pt')
                or score_receipt['checkpoint_sha256'] != complete['checkpoint_sha256']
                or score_receipt['packet_sha256'] != sources[str(packet / 'manifest.json')]
                or fit_receipt['population_sha256'] != score_receipt['packet_sha256']
                or fit_receipt['variant'] != arm or fit_receipt['recipe']['epochs'] != 8
                or fit_receipt['selection'] != 'fixed-exposure-final'
                or any(fit_receipt.get(k) != v for k, v in plan.items() if k != 'resume_contract')):
            raise ValueError('fit/checkpoint/score/exposure binding differs')
        epochs = fit_receipt['epochs']
        if [r['epoch'] for r in epochs] != list(range(1, 9)):
            raise ValueError('all eight epochs must complete')
        for key, path in (('frozen_sha256', packet / 'frozen/manifest.json'),
                          ('observations_sha256', packet / 'observations/manifest.json')):
            if fit_receipt[key] != bind(path):
                raise ValueError('fit representation differs')
        for path, expected in fit_receipt['code'].items():
            if bind(Path(path)) != expected:
                raise ValueError('fit source bytes differ')
        if bind(score / 'scores.parquet') != score_receipt['scores_sha256']:
            raise ValueError('scored candidate payload differs')
        rows = pl.read_parquet(score / 'scores.parquet')
        pool = rows.select('query_id', 'metric_key', 'smiles', 'supported', 'eligible_acquisitions').sort(
            ['query_id', 'metric_key'])
        if (rows.height != len(expected_pool) or set(rows.select(pool_columns).iter_rows()) != expected_pool
                or (reference_pool is not None and not pool.equals(reference_pool))
                or not rows.filter(pl.col('supported'))['action_score'].is_finite().all()):
            raise ValueError('candidate pools/support differ or supported score nonfinite')
        reference_pool = pool
        values = ranking_metrics(queries.to_dicts(), rows.to_dicts())
        bind(score / 'per_query.parquet')
        if pl.read_parquet(score / 'per_query.parquet').sort('query_id').to_dicts() != sorted(
                values, key=lambda r: r['query_id']):
            raise ValueError('per-query metrics differ from bound scores')
        receipts[arm], metrics[arm] = fit_receipt, {r['query_id']: r for r in values}
    reference = receipts[ARMS[0]]
    for helper in (ranking_metrics, cell_metrics):
        executing = Path(helper.__code__.co_filename).resolve()
        if reference['code'].get(str(executing)) != sha256(executing):
            raise ValueError('executing metric runtime is not bound by the fit source receipt')
    for arm, receipt in receipts.items():
        if (any(receipt[k] != reference[k] for k in MATCHED)
                or receipt['model']['relations'] != (arm != 'no-pairwise-bias')
                or {k: v for k, v in receipt['model'].items() if k != 'relations'}
                != {k: v for k, v in reference['model'].items() if k != 'relations'}
                or [{k: r[k] for k in ('query_windows', 'optimizer_steps', 'cumulative_optimizer_steps')}
                    for r in receipt['epochs']] != [{k: r[k] for k in
                    ('query_windows', 'optimizer_steps', 'cumulative_optimizer_steps')} for r in reference['epochs']]):
            raise ValueError('arms differ in source, configuration or training exposure')
    result = {'schema': 'action-mechanism-report-v1', 'primary': 'test64', 'roles': {},
        'scope': 'matched fixed8-epoch small-task mechanism evidence; not convergence or leaderboard evidence',
        'training_exposure': {k: reference[k] for k in ('recipe', 'episodes_per_epoch',
            'training_metric_identities', 'skipped_training', 'weighting')},
        'learning_curves': {a: r['epochs'] for a, r in receipts.items()},
        'training_compute_seconds': {a: sum(e['epoch_compute_seconds'] for e in r['epochs']) for a, r in receipts.items()}}
    for role in ('test', 'dev'):
        ids = evaluation.filter(pl.col('evaluation_role') == role)['query_id'].to_list()
        arms = {a: [metrics[a][qid] for qid in ids] for a in ARMS}
        result['roles'][role] = {'arms': {a: summarize(rows) for a, rows in arms.items()},
            'relational_minus_control': {a: paired(arms['relational'], metrics[a]) for a in ARMS[1:]}}
    for helper in (ranking_metrics, cell_metrics, write_json, sha256):
        bind(Path(helper.__code__.co_filename))
    bind(Path(__file__).resolve())
    result['sources'] = sources
    if any(sha256(Path(p)) != expected for p, expected in sources.items()):
        raise ValueError('report source changed before publication')
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.pending')
    try:
        write_json(pending, result)
        os.link(pending, out)  # Atomic publication; refuses a concurrent winner.
    finally:
        pending.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--run', nargs=3, action='append', metavar=('ARM', 'FIT', 'SCORE'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if len(args.run) != 3:
        parser.error('exactly three --run ARM FIT SCORE arguments required')
    report(args.packet, {a: (Path(f), Path(s)) for a, f, s in args.run}, args.out)


if __name__ == '__main__':
    main()
