"""Explicit CUDA fold-0 FCP diagnostic; no fitting, fusion or job submission.

Root freezes this source before queuing. Full twenty-epoch exclude-0 heads and
all frozen candidates are evaluated; this is not nested ranker or LB evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

RUNNER_SHA = 'c857bd3fc83c198b4c82558b8e6aa757dfb180579280052ae00d8c0d1ff87a48'
ARMS = ('v2', 'control', 'query')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def metrics(candidates, population, frozen):
    """Exact random-tie RR25; unsupported/absent truths are explicit failures."""
    result = population.select('qid')
    for score in ('raw', 'head'):
        frame = frozen.exact_query_metrics(candidates.sort('qid', 'ik14'), score, score)
        frame = frame.with_columns(
            pl.when(pl.col('truth_score_nonfinite_' + score)).then(0.).otherwise(pl.col('rr_' + score)).alias('rr_' + score),
            pl.when(pl.col('truth_score_nonfinite_' + score)).then(0.).otherwise(pl.col('top1_' + score)).alias('top1_' + score))
        result = result.join(frame, on='qid', how='left')
        result = result.with_columns(pl.col('rr_' + score, 'top1_' + score).fill_null(0.),
                                     pl.col('missing_truth_' + score).fill_null(True))
    return result


def summarize(population, values):
    q = population.sort('qid')
    systems = list(values)
    matrix = np.stack([values[s].sort('qid')['rr'].to_numpy() for s in systems], axis=1)
    if not np.isfinite(matrix).all() or matrix.shape[0] != len(q):
        raise ValueError('finite full-population RR required')
    groups = [('all_fold0', q)]
    groups += [(f'{pool}/{cls}', cell) for (pool, cls), cell in q.group_by('pool', 'cls', maintain_order=True)]
    groups += [(pool, q.filter(pl.col('pool') == pool)) for pool in q['pool'].unique().sort()]
    if 'exposure' in q.columns:
        groups += [(exposure, q.filter(pl.col('exposure') == exposure)) for exposure in q['exposure'].unique().sort()]
    rows = {}
    for name, cell in groups:
        indices = np.flatnonzero(np.isin(q['qid'].to_numpy(), cell['qid'].to_numpy()))
        weights = cell['w'].to_numpy()
        if weights.sum() <= 0:
            weights = np.ones(len(cell))  # non-headline e180 is explicitly uniform diagnostic
        weights = weights / weights.sum()
        rr = matrix[indices]
        contrasts = {}
        for i, arm in enumerate(systems):
            for j, control in enumerate(systems[:i]):
                contrasts[arm + '_minus_' + control] = {
                    'delta': float(weights @ (rr[:, i] - rr[:, j])),
                    'rescued_rr25': int(((rr[:, i] > 0) & (rr[:, j] == 0)).sum()),
                    'lost_rr25': int(((rr[:, i] == 0) & (rr[:, j] > 0)).sum()),
                    'improved_queries': int((rr[:, i] > rr[:, j]).sum()),
                    'worsened_queries': int((rr[:, i] < rr[:, j]).sum())}
        rows[name] = {'queries': len(cell), 'weighting': 'frozen within-cell ratios; normalized in subset' if cell['w'].sum() > 0 else 'uniform diagnostic',
                      'rr25': dict(zip(systems, map(float, weights @ rr), strict=True)), 'paired': contrasts}
    return rows


def run(packet_path, output):
    import torch

    start = time.monotonic()
    packet_path = Path(packet_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('preserve existing quick report: ' + str(output))
    packet = json.loads(packet_path.read_text())
    runner_path = Path(packet['runner']['path'])
    if packet['runner']['sha256'] != RUNNER_SHA or digest(runner_path) != RUNNER_SHA:
        raise ValueError('exact reviewed v4 runner required')
    runner = load(runner_path, 'quick_fcp_runner')
    packet, manifest = runner.verify(packet_path)
    out = Path(manifest['out'])
    plan = runner.stage_plan(manifest, packet['cache'])
    bindings = {'packet': runner.binding(packet_path), 'source': runner.binding(Path(__file__))}
    for arm in ARMS:
        for stage in ('export-' + arm, 'readout-' + arm + '-exclude-0'):
            receipt = runner.verify_receipt(out, stage, digest(packet_path))
            if receipt['outputs'] != runner.output_hashes(plan[stage]):
                raise ValueError('receipt output closure changed: ' + stage)
            bindings[stage] = runner.binding(out / 'receipts' / (stage + '.json'))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('native CUDA BF16 required; no model fallback')
    sys.path.insert(0, str(Path(manifest['rank_source']) / 'src'))
    import casmi
    from casmi import rank
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries

    if Path(casmi.__file__).resolve().parents[1] != Path(manifest['rank_source']).resolve() / 'src':
        raise ValueError('requires exact frozen W1 rank source')
    worker = load(out / 'executor/transfer_readout.py', 'quick_fcp_readout')
    frozen_metric = load(out / 'executor/transfer_rank.py', 'quick_fcp_metric')
    frozen_report = load(out / 'executor/transfer_report.py', 'quick_fcp_report')
    inputs = manifest['inputs']
    full, short = rank.stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    shortlist = full.filter(pl.Series(short)).select('qid', 'ik14', 'is_true').sort('qid', 'ik14')
    expected = pl.read_parquet(inputs['shortlist']['path']).select('qid', 'ik14').sort('qid', 'ik14')
    if not shortlist.select('qid', 'ik14').equals(expected):
        raise ValueError('actual top500 pool differs from frozen export pool')
    mapping = pl.read_parquet(out / 'folds.parquet').sort('qid')
    qids, folds = mapping['qid'].to_numpy(), mapping['fold'].to_numpy()
    queries = read_queries(Path(inputs['queries']['path']))
    weights = query_weights(queries, truth_popularity(full))
    population = queries.select('qid', 'pool', 'cls').join(mapping, on='qid').join(weights, on='qid', how='left').with_columns(pl.col('w').fill_null(0.))
    outer_ids = pl.read_parquet(inputs['outer']['path'])['qid'].to_list()
    held = population.filter(pl.col('fold') == 0).sort('qid').with_columns(
        pl.when(pl.col('qid').is_in(outer_ids)).then(pl.lit('reserved_outer_fold0')).otherwise(pl.lit('development_or_other_fold0')).alias('exposure'))
    headline = population.filter(pl.col('pool').is_in(['np', 'pub']))
    selected = frozen_report.subset_weights(headline, held.filter(pl.col('pool').is_in(['np', 'pub'])))
    held = held.drop('w').join(selected.select('qid', 'w'), on='qid', how='left').with_columns(pl.col('w').fill_null(0.))
    values, query_records, costs = {}, {}, {}
    for arm in ARMS:
        arm_start = time.monotonic()
        peaks = Path(manifest['evidence'][arm]['directory'])
        scores_path = Path(manifest['evidence'][arm]['scores'])
        scores = shortlist.join(pl.read_parquet(scores_path), on=['qid', 'ik14'], how='left')
        table = worker.StaticTable(peaks, scores, qids, 'cuda')
        state = torch.load(out / 'readouts' / arm / 'exclude_0.pt', map_location='cpu', weights_only=False)
        context = {'folds_sha256': digest(out / 'folds.parquet'), 'scores_sha256': digest(scores_path),
                   'source_sha256': digest(out / 'executor/transfer_readout.py'),
                   'input_hashes': {k: digest(inputs[{'rerank': 'stage1'}.get(k, k)]['path']) for k in ('pool', 'rerank', 'queries')},
                   'shape': {'queries': max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (table.C * table.P))))))),
                             'candidates': table.C, 'peaks': table.P},
                   'peak_hashes': {p.name: digest(p) for p in peaks.iterdir() if p.is_file()}}
        if state.get('epochs') != 20 or state.get('excluded') != (0,) or state.get('context') != context:
            raise ValueError('not exact complete heldout-0 head: ' + arm)
        model = worker.StaticReadout().cuda().eval()
        model.load_state_dict(state['model'])
        batch_size = context['shape']['queries']

        def predict(indices, active=model, resident=table):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return active(*resident.batch(indices))

        compiled = torch.compile(predict, fullgraph=True, mode='reduce-overhead')
        outputs = []
        indices = np.flatnonzero(folds == 0)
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
                    raw = table.ll[i, :len(rows)].cpu().numpy()
                    head = predicted[local, :len(rows)]
                    if not np.isfinite(head[valid]).all():
                        raise ValueError('nonfinite head on valid candidate')
                    outputs.append(rows.select('qid', 'ik14', 'is_true').with_columns(
                        pl.Series('raw', np.where(valid, raw, -np.inf)),
                        pl.Series('head', np.where(valid, head, -np.inf))))
        per_query = metrics(pl.concat(outputs), held, frozen_metric)
        for kind in ('raw', 'head'):
            values[arm + '_' + kind] = per_query.select('qid', pl.col('rr_' + kind).alias('rr'))
        query_records[arm] = per_query.to_dicts()
        costs[arm] = {'inference_and_table_wall_seconds': time.monotonic() - arm_start,
                      'shape': context['shape'], 'checkpoint': runner.binding(out / 'readouts' / arm / 'exclude_0.pt')}
        del compiled, predict, model, table
        torch.cuda.empty_cache()
    result = {'scope': 'single heldout fold0; full top500 frozen candidate pool; direct scores only',
              'limitations': ['selected development checkpoints and historical guided-list exposure',
                              'one heldout fold; not full nested ranker, fusion, leaderboard prediction or adoption',
                              'query-weighted conditional shortlist evidence; no fit uncertainty'],
              'primary_contrast': 'query_head_minus_control_head on reserved_outer_fold0, with all_fold0 descriptive',
              'secondary_contrasts': 'raw forward contrasts and within-arm head-minus-raw diagnose mechanism/complementarity; no selection from pairwise grid',
              'metric': 'random-tie expected RR25; absent/unsupported truth is zero; shared valid masks for raw/head',
              'bindings': bindings, 'costs': costs, 'metrics': summarize(held, values),
              'queries': query_records, 'wall_seconds': time.monotonic() - start}
    # Recheck the same immutable dependency closure after inference, before certifying it.
    final_packet, final_manifest = runner.verify(packet_path)
    if final_packet != packet or final_manifest != manifest or runner.binding(packet_path) != bindings['packet']:
        raise ValueError('scientific packet changed during prediction')
    for arm in ARMS:
        if runner.binding(out / 'readouts' / arm / 'exclude_0.pt') != costs[arm]['checkpoint']:
            raise ValueError('head checkpoint changed during prediction')
        for stage in ('export-' + arm, 'readout-' + arm + '-exclude-0'):
            receipt = runner.verify_receipt(out, stage, digest(packet_path))
            if (runner.binding(out / 'receipts' / (stage + '.json')) != bindings[stage]
                    or receipt['outputs'] != runner.output_hashes(plan[stage])):
                raise ValueError('stage evidence changed during prediction')
    if runner.binding(Path(__file__)) != bindings['source']:
        raise ValueError('diagnostic source changed during prediction')
    publish(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.packet, args.out)
