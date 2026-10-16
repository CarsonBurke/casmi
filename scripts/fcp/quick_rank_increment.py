"""Two matched rankers: fold4 training, fold1 evaluation, one added control head.

Stages are explicit: export uses queued CUDA; fit uses queued CPU. Neither stage
submits jobs. Every dependency remains in the frozen v4 scientific packet.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HELPER_SHA = 'b44e50f9905598b527bd79b193ed60838899829662c3d303da91e63909dbe92f'
PROTOCOL_SHA = '3af8fc9371868dadb418a99164ff0698ef2a377b71b72fc3ea7833be864f5620'
ARMS = ('v2', 'control')
KEYS = ['qid', 'ik14']
LABEL_KEYS = [*KEYS, 'is_true']


def bound_json(path):
    payload = Path(path).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def helper(path):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != HELPER_SHA:
        raise ValueError('exact frozen b44 quick helper required')
    spec = importlib.util.spec_from_file_location('increment_quick_helper', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module


def source_binding(quick, path, expected=None):
    result = {'path': str(Path(path).resolve()), 'sha256': quick.digest(path)}
    if expected is not None and result['sha256'] != expected:
        raise ValueError('source/input differs: ' + str(path))
    return result


def prepare(args):
    quick = helper(args.quick_helper)
    protocol, protocol_sha = bound_json(args.protocol)
    packet, packet_sha = bound_json(args.packet)
    if (protocol_sha != PROTOCOL_SHA or packet_sha != protocol['parent_packet_sha256']
            or args.packet != Path(protocol['parent_packet']).resolve()):
        raise ValueError('exact prospective protocol and parent packet required')
    runner_path = Path(packet['runner']['path'])
    source_binding(quick, runner_path, quick.RUNNER_SHA)
    runner = quick.load(runner_path, 'increment_fcp_runner')
    verified, manifest = runner.verify(args.packet)
    if verified != packet or packet['runner']['sha256'] != quick.RUNNER_SHA:
        raise ValueError('packet/runner differs')
    out = Path(manifest['out'])
    plan = runner.stage_plan(manifest, packet['cache'])
    bindings = {'protocol': {'path': str(args.protocol), 'sha256': protocol_sha},
                'packet': {'path': str(args.packet), 'sha256': packet_sha},
                'quick_helper': {'path': str(args.quick_helper), 'sha256': HELPER_SHA},
                'source': source_binding(quick, Path(__file__))}
    stages = [s for arm in ARMS for s in ('export-' + arm, 'readout-' + arm + '-exclude-1-4')]
    for stage in stages:
        receipt = runner.verify_receipt(out, stage, packet_sha)
        if receipt['outputs'] != runner.output_hashes(plan[stage]):
            raise ValueError('stage output closure differs: ' + stage)
        bindings[stage] = source_binding(quick, out / 'receipts' / (stage + '.json'))
    sys.path.insert(0, str(Path(manifest['rank_source']) / 'src'))
    import casmi
    from casmi import rank
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries

    if Path(casmi.__file__).resolve().parents[1] != Path(manifest['rank_source']).resolve() / 'src':
        raise ValueError('exact frozen rank source required; never mutable main')
    inputs = manifest['inputs']
    full, short = rank.stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    expected = pl.read_parquet(inputs['shortlist']['path']).select(KEYS).sort(KEYS)
    if not full.filter(pl.Series(short)).select(KEYS).equals(expected):
        raise ValueError('full top500 differs from frozen candidate export')
    mapping = pl.read_parquet(out / 'folds.parquet').sort('qid')
    if mapping['qid'].n_unique() != len(mapping):
        raise ValueError('unique fold mapping required')
    queries = read_queries(Path(inputs['queries']['path']))
    popularity = truth_popularity(full)
    weights = query_weights(queries, popularity)
    population = queries.select('qid', 'pool', 'cls').join(mapping, on='qid', validate='1:1').join(
        weights, on='qid', how='left', validate='1:1').with_columns(pl.col('w').fill_null(0.))
    held_ids = mapping.filter(pl.col('fold').is_in([1, 4]))['qid']
    full_mask = full['qid'].is_in(held_ids).to_numpy()
    selected_rows = np.flatnonzero(short & full_mask)
    shortlist = full.filter(pl.Series(short & full_mask)).select(LABEL_KEYS).sort(KEYS)
    metric = quick.load(out / 'executor/transfer_rank.py', 'increment_fcp_metric')
    frozen_report = quick.load(out / 'executor/transfer_report.py', 'increment_fcp_report')

    def verify_final():
        final_packet, final_manifest = runner.verify(args.packet)
        if final_packet != packet or final_manifest != manifest:
            raise ValueError('scientific packet changed')
        for binding in bindings.values():
            source_binding(quick, binding['path'], binding['sha256'])
        for stage in stages:
            receipt = runner.verify_receipt(out, stage, packet_sha)
            if receipt['outputs'] != runner.output_hashes(plan[stage]):
                raise ValueError('stage outputs changed: ' + stage)

    return {'quick': quick, 'protocol': protocol, 'runner': runner, 'manifest': manifest,
            'bindings': bindings, 'rank': rank, 'metric': metric, 'report': frozen_report,
            'out': out, 'mapping': mapping, 'queries': queries, 'population': population,
            'popularity': popularity, 'full': full, 'short': short, 'full_mask': full_mask,
            'selected_rows': selected_rows, 'shortlist': shortlist, 'verify': verify_final}


def ensure_prediction_contract(frame, expected):
    columns = [*LABEL_KEYS, *[name for arm in ARMS for name in (arm + '_supported', arm + '_readout')]]
    if frame.columns != columns:
        raise ValueError('candidate prediction column header differs')
    if not frame.select(LABEL_KEYS).equals(expected.select(LABEL_KEYS)):
        raise ValueError('candidate identity/order/truth labels changed')
    if frame.select(KEYS).n_unique() != len(frame):
        raise ValueError('duplicate candidate prediction')
    for arm in ARMS:
        if frame[arm + '_supported'].dtype != pl.Boolean or frame[arm + '_supported'].null_count():
            raise ValueError('complete boolean support mask required')
        support = frame[arm + '_supported'].to_numpy()
        values = frame[arm + '_readout'].to_numpy()
        if not np.isfinite(values[support]).all() or np.isfinite(values[~support]).any():
            raise ValueError('readout support/null contract differs: ' + arm)


def support_summary(frame):
    return {arm: {'sha256': hashlib.sha256(frame[arm + '_supported'].to_numpy().tobytes()).hexdigest(),
                  'supported': int(frame[arm + '_supported'].sum())} for arm in ARMS}


def export(args):
    import torch

    began = time.monotonic()
    c = prepare(args)
    if args.out.exists():
        raise FileExistsError('preserve existing export directory')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('queued native BF16 CUDA required; no model fallback')
    qids = c['mapping']['qid'].to_numpy()
    folds = c['mapping']['fold'].to_numpy()
    full_short = c['full'].filter(pl.Series(c['short'])).select(LABEL_KEYS).sort(KEYS)
    worker = c['quick'].load(c['out'] / 'executor/transfer_readout.py', 'increment_fcp_readout')
    frame, costs = c['shortlist'], {}
    for arm in ARMS:
        start = time.monotonic()
        manifest, inputs = c['manifest'], c['manifest']['inputs']
        peaks = Path(manifest['evidence'][arm]['directory'])
        scores_path = Path(manifest['evidence'][arm]['scores'])
        scores = full_short.join(pl.read_parquet(scores_path), on=KEYS, how='left')
        table = worker.StaticTable(peaks, scores, qids, 'cuda')
        checkpoint = c['out'] / 'readouts' / arm / 'exclude_1_4.pt'
        c['bindings'][arm + '_head'] = source_binding(c['quick'], checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        context = {'folds_sha256': c['quick'].digest(c['out'] / 'folds.parquet'),
                   'scores_sha256': c['quick'].digest(scores_path),
                   'source_sha256': c['quick'].digest(c['out'] / 'executor/transfer_readout.py'),
                   'input_hashes': {k: c['quick'].digest(inputs[{'rerank': 'stage1'}.get(k, k)]['path'])
                                    for k in ('pool', 'rerank', 'queries')},
                   'shape': {'queries': max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (table.C * table.P))))))),
                             'candidates': table.C, 'peaks': table.P},
                   'peak_hashes': {p.name: c['quick'].digest(p) for p in peaks.iterdir() if p.is_file()}}
        if state.get('epochs') != 20 or state.get('excluded') != (1, 4) or state.get('context') != context:
            raise ValueError('complete exact exclude-1-4 head required: ' + arm)
        model = worker.StaticReadout().cuda().eval()
        model.load_state_dict(state['model'])
        def predict(indices, active=model, resident=table):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return active(*resident.batch(indices))
        compiled = torch.compile(predict, fullgraph=True, mode='reduce-overhead')
        outputs = []
        indices, batch_size = np.flatnonzero(np.isin(folds, [1, 4])), context['shape']['queries']
        with torch.no_grad():
            for offset in range(0, len(indices), batch_size):
                batch = indices[offset:offset + batch_size]
                padded = np.full(batch_size, table.padding, np.int64)
                padded[:len(batch)] = batch
                predicted = compiled(torch.as_tensor(padded, device='cuda')).cpu().float().numpy()
                for local, i in enumerate(batch):
                    rows = table.rows.filter(pl.col('qid') == int(qids[i]))
                    if rows.is_empty():
                        continue
                    valid = table.valid[i, :len(rows)].cpu().numpy()
                    values = predicted[local, :len(rows)]
                    if not np.isfinite(values[valid]).all():
                        raise ValueError('nonfinite supported head prediction: ' + arm)
                    outputs.append(rows.select(LABEL_KEYS).with_columns(
                        pl.Series(arm + '_supported', valid),
                        pl.Series(arm + '_readout', np.where(valid, values, np.nan), nan_to_null=True)))
        predicted = pl.concat(outputs).sort(KEYS)
        if not predicted.select(LABEL_KEYS).equals(frame.select(LABEL_KEYS)):
            raise ValueError('candidate inference changed full frozen shortlist: ' + arm)
        frame = frame.hstack(predicted.select(arm + '_supported', arm + '_readout'))
        costs[arm] = {'wall_seconds': time.monotonic() - start, 'shape': context['shape']}
        del compiled, predict, model, table
        torch.cuda.empty_cache()
    ensure_prediction_contract(frame, c['shortlist'])
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / 'candidates.parquet'
    frame.write_parquet(path)
    output_sha = c['quick'].digest(path)
    c['verify']()
    source_binding(c['quick'], path, output_sha)
    c['quick'].publish(args.out / 'receipt.json', {
        'status': 'complete_candidate_predictions', 'bindings': c['bindings'],
        'outputs': {'candidates.parquet': output_sha},
        'schema': {k: str(v) for k, v in frame.schema.items()}, 'rows': len(frame),
        'support_masks': support_summary(frame),
        'costs': costs, 'wall_seconds': time.monotonic() - began})


def restrict_training(candidates, mapping):
    allowed = mapping.filter(pl.col('fold').is_in([1, 4])).sort('qid')
    if set(candidates['qid']) - set(allowed['qid']):
        raise ValueError('ranker candidate table includes forbidden folds')
    lookup = dict(allowed.select('qid', 'fold').iter_rows())
    uq = candidates['qid'].unique().sort().to_numpy()
    fixed = np.asarray([lookup[int(q)] for q in uq])
    if set(fixed) != {1, 4}:
        raise ValueError('both and only fold4 training / fold1 evaluation required')
    return fixed


def verify_features(rank, baseline, treatment, expected_added):
    if any(c in baseline.columns or c in treatment.columns for c in ('rank_score', 'rank_score_non_np')):
        raise ValueError('stage1 scores must never enter the feature table')
    names = rank.features(baseline.head(0))[1]
    expanded = rank.features(treatment.head(0))[1]
    added = [n for n in expanded if n not in names]
    if set(added) != set(expected_added) or [n for n in expanded if n in names] != names:
        raise ValueError('unexpected feature header diff')
    # Whole-query blocks preserve every relative transform; compare common values.
    common_equal = True
    for rows, _block, matrix in rank.feature_blocks(baseline, names):
        other = rank.features(treatment.slice(int(rows[0]), len(rows)))[0].select(names).to_numpy()
        common_equal &= np.array_equal(matrix, other, equal_nan=True)
    if not common_equal:
        raise ValueError('adding control changes an existing feature value')
    return {'baseline': names, 'treatment': expanded, 'added': added, 'shared_values_exactly_equal': True}


def query_readout(metric, ranked, population):
    default = metric.exact_query_metrics(ranked.sort(KEYS), 'rank_score', 'default')
    cleared = metric.exact_query_metrics(ranked.sort(KEYS), 'rank_score_non_np', 'non_np')
    result = population.select('qid').join(default, on='qid', how='left').join(cleared, on='qid', how='left')
    result = result.with_columns(pl.col('rr_default', 'rr_non_np', 'top1_default', 'top1_non_np').fill_null(0.))
    # Do not zero a truth merely because a forward head was unsupported.
    return result.with_columns((.78 * pl.col('rr_default') + .22 * pl.col('rr_non_np')).alias('rr'),
                               (.78 * pl.col('top1_default') + .22 * pl.col('top1_non_np')).alias('top1'))


def weighted_subset(c, ids):
    population = c['population']
    subset = population.filter(pl.col('qid').is_in(ids)).sort('qid')
    headline = population.filter(pl.col('pool').is_in(['np', 'pub']))
    weights = c['report'].subset_weights(headline, subset.filter(pl.col('pool').is_in(['np', 'pub'])))
    return subset.drop('w').join(weights.select('qid', 'w'), on='qid', how='left').with_columns(pl.col('w').fill_null(0.))


def fit(args):
    began = time.monotonic()
    c = prepare(args)
    if args.out.exists():
        raise FileExistsError('preserve existing ranker outputs')
    receipt, receipt_sha = bound_json(args.predictions / 'receipt.json')
    if receipt['status'] != 'complete_candidate_predictions':
        raise ValueError('complete candidate prediction receipt required')
    for binding in receipt['bindings'].values():
        source_binding(c['quick'], binding['path'], binding['sha256'])
    if receipt['bindings']['packet'] != c['bindings']['packet'] or receipt['bindings']['protocol'] != c['bindings']['protocol']:
        raise ValueError('candidate predictions belong to another protocol/packet')
    candidate_path = args.predictions / 'candidates.parquet'
    source_binding(c['quick'], candidate_path, receipt['outputs']['candidates.parquet'])
    heads = pl.read_parquet(candidate_path)
    if {k: str(v) for k, v in heads.schema.items()} != receipt['schema'] or len(heads) != receipt['rows']:
        raise ValueError('candidate prediction header/count differs')
    ensure_prediction_contract(heads, c['shortlist'])
    if support_summary(heads) != receipt['support_masks'] or receipt['bindings']['source'] != c['bindings']['source']:
        raise ValueError('candidate mask/source binding differs')
    c['bindings']['candidate_receipt'] = {'path': str(args.predictions / 'receipt.json'), 'sha256': receipt_sha}
    c['bindings']['candidate_predictions'] = source_binding(c['quick'], candidate_path)
    rank, manifest = c['rank'], c['manifest']
    inputs = manifest['inputs']
    baseline = rank.read_pool(Path(inputs['pool']['path']), rows=c['selected_rows'])
    for name in ('inverse', 'library', 'analogs'):
        baseline = rank.aligned(baseline, rank.load_scores(inputs[name]['path'], c['full'].select(KEYS), c['selected_rows']))
    baseline = rank.aligned(baseline, pl.read_parquet(manifest['evidence']['v2']['scores']))
    baseline = rank.aligned(baseline, heads.select(*KEYS, pl.col('v2_readout').alias('fwd_readout')))
    treatment = rank.aligned(baseline, heads.select(*KEYS, pl.col('control_readout').alias('control.fwd_readout')))
    if not baseline.select(LABEL_KEYS).equals(c['shortlist']) or not treatment.select(LABEL_KEYS).equals(c['shortlist']):
        raise ValueError('ranker preparation changed candidates or labels')
    fixed = restrict_training(baseline, c['mapping'])
    candidate_qids = baseline['qid'].unique().sort().to_numpy()
    eligible_training = set(baseline.filter(pl.col('is_true'))['qid']) & set(
        c['queries'].filter(pl.col('pool').is_in(['np', 'pub']))['qid'])
    training_qids = [int(q) for q, f in zip(candidate_qids, fixed, strict=True)
                     if f == 4 and q in eligible_training]
    if not training_qids or set(training_qids) - set(c['mapping'].filter(pl.col('fold') == 4)['qid']):
        raise ValueError('nonempty fold4-only training population required')
    feature_diff = verify_features(rank, baseline, treatment, c['protocol']['expected_added_features'])
    eval_ids = c['mapping'].filter(pl.col('fold') == 1)['qid']
    evaluation = weighted_subset(c, eval_ids)
    outer = pl.read_parquet(inputs['outer']['path'])['qid']
    primary = weighted_subset(c, evaluation.filter(pl.col('qid').is_in(outer))['qid'])
    if len(primary) != c['protocol']['primary_queries']:
        raise ValueError('reserved fold1 denominator differs from prospective protocol')
    args.out.mkdir(parents=True, exist_ok=False)
    values, costs = {}, {}
    full = c['full'].filter(pl.Series(c['full_mask']))
    short = c['short'][c['full_mask']]
    for name, candidates in (('baseline', baseline), ('control_added', treatment)):
        start = time.monotonic()
        # This frozen routine sees ONLY folds1/4: keep fold !=1 is exactly fold4.
        ordinary, cleared, booster = c['metric'].fit_outer(rank, candidates, c['queries'], fixed, 1,
            c['popularity'], rounds=600, params={'feature_fraction': 1.0})
        ranked = c['metric'].merge_outer(rank, full, short, ordinary, cleared, eval_ids.to_list())
        ranked_path = args.out / (name + '.parquet')
        ranked.select(*LABEL_KEYS, 'rank_score', 'rank_score_non_np').write_parquet(ranked_path)
        readout = query_readout(c['metric'], ranked, evaluation)
        readout.write_parquet(args.out / (name + '.rr.parquet'))
        booster.save_model(args.out / (name + '.txt'))
        values[name] = readout.select('qid', 'rr')
        costs[name] = {'fit_and_predict_wall_seconds': time.monotonic() - start,
                       'training_fold': 4, 'evaluation_fold': 1, 'rounds': 600,
                       'feature_fraction': 1.0, 'booster_parameters': booster.params}
    def summary(population):
        restricted = {n: v.filter(pl.col('qid').is_in(population['qid'])) for n, v in values.items()}
        result = c['quick'].summarize(population, restricted)
        result['all'] = result.pop('all_fold0')
        return result
    result = {'status': 'complete_exploratory_increment', 'protocol': c['protocol'],
              'primary': 'reserved_outer_fold1', 'primary_queries': len(primary),
              'metric': 'random-tie RR25, .78 default + .22 NP-cleared; unsupported forward features null, inherited evidence still ranks truths',
              'features': feature_diff, 'metrics': {'reserved_outer_fold1': summary(primary),
                                                   'all_fold1_descriptive': summary(evaluation)},
              'training': {'fold': 4, 'eligible_truth_present_np_pub_qids': training_qids},
              'bindings': c['bindings'], 'costs': costs, 'wall_seconds': time.monotonic() - began}
    for binding in receipt['bindings'].values():
        source_binding(c['quick'], binding['path'], binding['sha256'])
    result['outputs'] = {p.name: c['quick'].digest(p) for p in args.out.iterdir() if p.is_file()}
    c['verify']()
    for name, expected in result['outputs'].items():
        source_binding(c['quick'], args.out / name, expected)
    c['quick'].publish(args.out / 'report.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['export', 'fit'])
    for name in ('packet', 'quick-helper', 'protocol', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.stage == 'fit' and args.predictions is None:
        parser.error('--predictions is required for fit')
    {'export': export, 'fit': fit}[args.stage](args)
