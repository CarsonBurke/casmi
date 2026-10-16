"""Predeclared two-arm FCP rank fusion; inference only, queued CUDA required."""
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
PROTOCOL_SHA = 'fdb1e69d66790f18baa2cc80455cb2610a42052bf9927dfb9f577b99bac9e818'
ALPHAS = (0., .25, .5, .75, 1.)
KEYS = ['qid', 'ik14', 'is_true']


def load_helper(path):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != HELPER_SHA:
        raise ValueError('exact reviewed quick-transfer helper required')
    spec = importlib.util.spec_from_file_location('fcp_fusion_quick_helper', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def rank_candidates(v2, control):
    """Preserve the entire common candidate list and require identical support."""
    v2, control = v2.sort('qid', 'ik14'), control.sort('qid', 'ik14')
    if (v2.select('qid', 'ik14').n_unique() != len(v2)
            or control.select('qid', 'ik14').n_unique() != len(control)
            or not v2.select(KEYS).equals(control.select(KEYS))):
        raise ValueError('arms must have identical unique candidates and truth labels')
    left, right = v2['supported'].to_numpy(), control['supported'].to_numpy()
    if not np.array_equal(left, right):
        raise ValueError(f'candidate support differs: v2_only={int((left & ~right).sum())}, '
                         f'control_only={int((right & ~left).sum())}; baseline support preserved, no intersection')
    for frame in (v2, control):
        if not np.isfinite(frame['head'].to_numpy()[left]).all():
            raise ValueError('nonfinite prediction on supported candidate')
    result = v2.select(*KEYS, 'supported', pl.col('head').alias('v2')).with_columns(
        control['head'].alias('control'))
    result = result.with_columns(pl.col('supported').sum().over('qid').alias('n_supported'))
    for arm in ('v2', 'control'):
        result = result.with_columns(
            ((pl.when(pl.col('supported')).then(pl.col(arm)).otherwise(None)
              .rank('average').over('qid') - 1) /
             pl.max_horizontal(pl.col('n_supported') - 1, pl.lit(1))).alias(arm + '_percentile'))
    return result


def blend_candidates(ranked, alpha):
    if alpha not in ALPHAS:
        raise ValueError('predeclared alpha required')
    return ranked.select(*KEYS, pl.when(pl.col('supported')).then(
        (1 - alpha) * pl.col('v2_percentile') + alpha * pl.col('control_percentile'))
        .otherwise(-float('inf')).alias('head')).with_columns(pl.col('head').alias('raw'))


def weighted_rr(population, values):
    population = population.filter(pl.col('pool').is_in(['np', 'pub'])).sort('qid')
    joined = population.join(values, on='qid', how='left', validate='1:1').sort('qid')
    w, rr = joined['w'].to_numpy(), joined['rr'].to_numpy()
    if len(joined) == 0 or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0 or not np.isfinite(rr).all():
        raise ValueError('complete finite weighted calibration population required')
    return float(w @ rr / w.sum())


def choose_alpha(population, grid):
    scores = {alpha: weighted_rr(population, grid[alpha]) for alpha in ALPHAS}
    # Iterate increasing alpha and update only on strict improvement.
    selected = ALPHAS[0]
    for alpha in ALPHAS[1:]:
        if scores[alpha] > scores[selected]:
            selected = alpha
    return selected, scores


def subset_population(population, ids, frozen_report):
    subset = population.filter(pl.col('qid').is_in(ids)).sort('qid')
    headline = population.filter(pl.col('pool').is_in(['np', 'pub']))
    selected = frozen_report.subset_weights(headline, subset.filter(pl.col('pool').is_in(['np', 'pub'])))
    return subset.drop('w').join(selected.select('qid', 'w'), on='qid', how='left').with_columns(pl.col('w').fill_null(0.))


def summarize(quick, population, values):
    restricted = {name: frame.filter(pl.col('qid').is_in(population['qid'])) for name, frame in values.items()}
    result = quick.summarize(population, restricted)
    result['all'] = result.pop('all_fold0')
    return result


def run(packet_path, quick_path, protocol_path, output):
    import torch

    start = time.monotonic()
    packet_path, quick_path, protocol_path, output = map(lambda p: Path(p).resolve(),
                                                       (packet_path, quick_path, protocol_path, output))
    if output.exists():
        raise FileExistsError('preserve existing fusion result: ' + str(output))
    quick = load_helper(quick_path)
    protocol_bytes = protocol_path.read_bytes()
    if hashlib.sha256(protocol_bytes).hexdigest() != PROTOCOL_SHA:
        raise ValueError('exact prospectively frozen fusion protocol required')
    protocol = json.loads(protocol_bytes)
    packet_bytes = packet_path.read_bytes()
    packet_sha = hashlib.sha256(packet_bytes).hexdigest()
    packet = json.loads(packet_bytes)
    if packet_sha != protocol['parent_packet_sha256'] or packet_path != Path(protocol['parent_packet']).resolve():
        raise ValueError('protocol parent packet differs')
    runner_path = Path(packet['runner']['path'])
    if packet['runner']['sha256'] != quick.RUNNER_SHA or quick.digest(runner_path) != quick.RUNNER_SHA:
        raise ValueError('exact reviewed v4 runner required')
    runner = quick.load(runner_path, 'fcp_fusion_runner')
    verified_packet, manifest = runner.verify(packet_path)
    if verified_packet != packet:
        raise ValueError('packet changed before verification')
    out = Path(manifest['out'])
    plan = runner.stage_plan(manifest, packet['cache'])
    bindings = {'packet': {'path': str(packet_path), 'sha256': packet_sha},
                'protocol': {'path': str(protocol_path), 'sha256': PROTOCOL_SHA},
                'quick_helper': {'path': str(quick_path), 'sha256': HELPER_SHA},
                'source': runner.binding(Path(__file__))}
    stages = [stage for arm in ('v2', 'control') for stage in
              ('export-' + arm, 'readout-' + arm + '-exclude-1-4')]
    for stage in stages:
        receipt = runner.verify_receipt(out, stage, packet_sha)
        if receipt['outputs'] != runner.output_hashes(plan[stage]):
            raise ValueError('stage output closure differs: ' + stage)
        bindings[stage] = runner.binding(out / 'receipts' / (stage + '.json'))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('native CUDA BF16 required; no CPU model fallback')
    sys.path.insert(0, str(Path(manifest['rank_source']) / 'src'))
    import casmi
    from casmi import rank
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries

    if Path(casmi.__file__).resolve().parents[1] != Path(manifest['rank_source']).resolve() / 'src':
        raise ValueError('exact frozen W1 rank source required')
    worker = quick.load(out / 'executor/transfer_readout.py', 'fcp_fusion_readout')
    metric = quick.load(out / 'executor/transfer_rank.py', 'fcp_fusion_metric')
    frozen_report = quick.load(out / 'executor/transfer_report.py', 'fcp_fusion_report')
    inputs = manifest['inputs']
    full, short = rank.stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    shortlist = full.filter(pl.Series(short)).select(KEYS).sort('qid', 'ik14')
    expected = pl.read_parquet(inputs['shortlist']['path']).select('qid', 'ik14').sort('qid', 'ik14')
    if not shortlist.select('qid', 'ik14').equals(expected):
        raise ValueError('actual full top500 pool differs from frozen export pool')
    mapping = pl.read_parquet(out / 'folds.parquet').sort('qid')
    qids, folds = mapping['qid'].to_numpy(), mapping['fold'].to_numpy()
    queries = read_queries(Path(inputs['queries']['path']))
    weights = query_weights(queries, truth_popularity(full))
    population = queries.select('qid', 'pool', 'cls').join(mapping, on='qid').join(weights, on='qid', how='left').with_columns(pl.col('w').fill_null(0.))
    calibration = subset_population(population, mapping.filter(pl.col('fold') == 4)['qid'], frozen_report)
    evaluation = subset_population(population, mapping.filter(pl.col('fold') == 1)['qid'], frozen_report)
    outer_ids = pl.read_parquet(inputs['outer']['path'])['qid']
    primary = subset_population(population, evaluation.filter(pl.col('qid').is_in(outer_ids))['qid'], frozen_report)
    held = pl.concat([calibration, evaluation]).sort('qid')
    predictions, costs = {}, {}
    for arm in ('v2', 'control'):
        arm_start = time.monotonic()
        peaks, scores_path = Path(manifest['evidence'][arm]['directory']), Path(manifest['evidence'][arm]['scores'])
        scores = shortlist.join(pl.read_parquet(scores_path), on=['qid', 'ik14'], how='left')
        table = worker.StaticTable(peaks, scores, qids, 'cuda')
        path = out / 'readouts' / arm / 'exclude_1_4.pt'
        checkpoint_binding = runner.binding(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        context = {'folds_sha256': quick.digest(out / 'folds.parquet'), 'scores_sha256': quick.digest(scores_path),
                   'source_sha256': quick.digest(out / 'executor/transfer_readout.py'),
                   'input_hashes': {k: quick.digest(inputs[{'rerank': 'stage1'}.get(k, k)]['path']) for k in ('pool', 'rerank', 'queries')},
                   'shape': {'queries': max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (table.C * table.P))))))),
                             'candidates': table.C, 'peaks': table.P},
                   'peak_hashes': {p.name: quick.digest(p) for p in peaks.iterdir() if p.is_file()}}
        if state.get('epochs') != 20 or state.get('excluded') != (1, 4) or state.get('context') != context:
            raise ValueError('exact complete exclude-1-4 head required: ' + arm)
        model = worker.StaticReadout().cuda().eval()
        model.load_state_dict(state['model'])
        def predict(indices, active=model, resident=table):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return active(*resident.batch(indices))
        compiled = torch.compile(predict, fullgraph=True, mode='reduce-overhead')
        outputs = []
        indices = np.flatnonzero(np.isin(folds, [1, 4]))
        batch_size = context['shape']['queries']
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
                    head = predicted[local, :len(rows)]
                    outputs.append(rows.select(KEYS).with_columns(pl.Series('supported', valid),
                        pl.Series('head', np.where(valid, head, -np.inf))))
        predictions[arm] = pl.concat(outputs).sort('qid', 'ik14')
        wanted = shortlist.filter(pl.col('qid').is_in(held['qid'])).select(KEYS)
        if not predictions[arm].select(KEYS).equals(wanted):
            raise ValueError('inference dropped or changed frozen candidates: ' + arm)
        costs[arm] = {'inference_and_table_wall_seconds': time.monotonic() - arm_start,
                      'shape': context['shape'], 'checkpoint': checkpoint_binding}
        del compiled, predict, model, table
        torch.cuda.empty_cache()

    def verify_final():
        final_packet, final_manifest = runner.verify(packet_path)
        if final_packet != packet or final_manifest != manifest:
            raise ValueError('packet changed during inference')
        for binding in bindings.values():
            if quick.digest(binding['path']) != binding['sha256']:
                raise ValueError('bound source/input/receipt changed: ' + binding['path'])
        for arm in ('v2', 'control'):
            if runner.binding(out / 'readouts' / arm / 'exclude_1_4.pt') != costs[arm]['checkpoint']:
                raise ValueError('head changed during inference')
        for stage in stages:
            receipt = runner.verify_receipt(out, stage, packet_sha)
            if receipt['outputs'] != runner.output_hashes(plan[stage]):
                raise ValueError('stage outputs changed during inference')

    try:
        ranked = rank_candidates(predictions['v2'], predictions['control'])
    except ValueError as error:
        verify_final()
        quick.publish(output, {'status': 'failed_candidate_or_support_contract', 'error': str(error),
                               'bindings': bindings, 'costs': costs})
        raise
    grid_metrics, grid = {}, {}
    for alpha in ALPHAS:
        grid_metrics[alpha] = quick.metrics(blend_candidates(ranked, alpha), held, metric)
        grid[alpha] = grid_metrics[alpha].select('qid', pl.col('rr_head').alias('rr'))
    for arm, alpha in (('v2', 0.), ('control', 1.)):
        original = predictions[arm].with_columns(pl.col('head').alias('raw'))
        direct = quick.metrics(original, held, metric).select('qid', 'rr_head', 'top1_head').sort('qid')
        endpoint = grid_metrics[alpha].select('qid', 'rr_head', 'top1_head').sort('qid')
        if not direct.equals(endpoint):
            raise ValueError('percentile endpoint changes original baseline RR/ties: ' + arm)
    selected_alpha, calibration_scores = choose_alpha(calibration, grid)
    values = {'v2': grid[0.], 'control': grid[1.], 'blend': grid[selected_alpha]}
    result = {'status': 'complete_conditional_fusion', 'scope': 'disjoint fold4 calibration / fold1 evaluation; no W1/LB adoption',
              'primary': 'reserved_outer_fold1', 'selected_alpha': selected_alpha,
              'alpha_orientation': '(1-alpha)*v2 + alpha*control; within-query average-tie percentiles',
              'support': {'contract': 'identical original candidate validity masks; no intersection',
                          'candidates': len(ranked), 'supported_candidates': int(ranked['supported'].sum()),
                          'original_endpoint_rr25_top1_exactly_preserved': True},
              'calibration_grid_rr25': {str(a): v for a, v in calibration_scores.items()},
              'metrics': {'reserved_outer_fold1': summarize(quick, primary, values),
                          'all_fold1_descriptive': summarize(quick, evaluation, values),
                          'calibration_fold4_selected': summarize(quick, calibration, values)},
              'queries': {name: frame.to_dicts() for name, frame in values.items()},
              'limitations': [protocol['limits'], 'single disjoint fold pair; alpha selected only on fold4; no fit uncertainty'],
              'bindings': bindings, 'costs': costs, 'wall_seconds': time.monotonic() - start}
    verify_final()
    quick.publish(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'quick-helper', 'protocol', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.packet, args.quick_helper, args.protocol, args.out)
