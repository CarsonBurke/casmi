"""Explicit CPU standalone intensity-view diagnostic; no fitting or job submission."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import polars as pl

HELPER_SHA = 'b44e50f9905598b527bd79b193ed60838899829662c3d303da91e63909dbe92f'
BUILDER_SHA = '5e44e5ffda558aee78089a17d895526e910743f9404d55e17736f8503dfaf46a'
KEYS = ['qid', 'ik14']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path, name, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError('reviewed source changed: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_features(packet, builder):
    protocol, recipe, paths = builder.verify(packet)
    if protocol['lineage']['mode'] != 'fresh_bound' or not protocol['lineage']['decisive_source_binding']:
        raise ValueError('diagnostic requires exact fresh source-bound features')
    directory = packet.parent / 'features'
    completion_path = directory / 'complete.json'
    completion = builder.read(completion_path)
    if completion['protocol_sha256'] != digest(packet) or completion['lineage'] != protocol['lineage']:
        raise ValueError('feature completion belongs to another protocol/lineage')
    if set(completion['outputs']) != {'features.parquet', 'coverage.json'}:
        raise ValueError('unexpected feature completion outputs')
    bindings = {str(packet): digest(packet), str(completion_path): digest(completion_path)}
    for name, expected in completion['outputs'].items():
        path = directory / name
        if digest(path) != expected:
            raise ValueError('feature payload changed: ' + name)
        bindings[str(path)] = expected
    return protocol, paths, bindings


def join_features(candidates, features, expected_keys, names):
    for frame in (candidates, features, expected_keys):
        if frame.select(KEYS).n_unique() != len(frame):
            raise ValueError('duplicate candidate keys')
        if not frame.select(KEYS).sort(KEYS).equals(expected_keys.select(KEYS).sort(KEYS)):
            raise ValueError('feature/truth universe differs from frozen shortlist')
    return candidates.join(features.select(*KEYS, *names), on=KEYS, how='left', validate='1:1').select(
        *KEYS, 'is_true', pl.col(names[0]).alias('raw'), pl.col(names[1]).alias('head'))


def run(packet, helper_path, output):
    started = time.monotonic()
    packet, helper_path, output = map(lambda p: Path(p).resolve(), (packet, helper_path, output))
    if output.exists():
        raise FileExistsError('preserve existing diagnostic: ' + str(output))
    helper = load(helper_path, 'quick_intensity_metric_helper', HELPER_SHA)
    protocol_header = json.loads(packet.read_text())
    builder_path = Path(protocol_header['source']['path'])
    if protocol_header['source']['sha256'] != BUILDER_SHA:
        raise ValueError('exact reviewed frozen intensity builder required')
    builder = load(builder_path, 'quick_intensity_builder', BUILDER_SHA)
    protocol, paths, bindings = verify_features(packet, builder)
    bindings.update({str(helper_path): HELPER_SHA, str(Path(__file__).resolve()): digest(__file__)})
    manifest = builder.read(paths['manifest'])
    inputs = manifest['inputs']
    rank_source = Path(manifest['rank_source']).resolve() / 'src'
    sys.path.insert(0, str(rank_source))
    import casmi
    from casmi import rank
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries

    if Path(casmi.__file__).resolve().parents[1] != rank_source:
        raise ValueError('exact frozen W1 rank source required')
    full, short = rank.stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    truth = full.filter(pl.Series(short)).select(*KEYS, 'is_true')
    feature_path = packet.parent / 'features/features.parquet'
    features = pl.read_parquet(feature_path)
    candidates = join_features(truth, features, pl.read_parquet(paths['shortlist']).select(KEYS), builder.FEATURES)
    queries = read_queries(paths['queries'])
    population = queries.select('qid', 'pool', 'cls').join(query_weights(queries, truth_popularity(full)), on='qid', how='left').with_columns(pl.col('w').fill_null(0.))
    metric_source = Path(manifest['out']) / 'executor/transfer_rank.py'
    frozen_metric = load(metric_source, 'quick_intensity_frozen_metric', manifest['source_hashes']['executor/transfer_rank.py'])
    metrics = helper.metrics(candidates, population, frozen_metric)
    values = {name: metrics.select('qid', pl.col('rr_' + kind).alias('rr')) for name, kind in [('p05', 'raw'), ('p0', 'head')]}
    frozen_report = load(Path(manifest['out']) / 'executor/transfer_report.py', 'quick_intensity_frozen_report', manifest['source_hashes']['executor/transfer_report.py'])
    outer_path = Path(inputs['outer']['path'])
    outer = pl.read_parquet(outer_path).select('qid')
    headline = population.filter(pl.col('pool').is_in(['np', 'pub']))
    reserved = frozen_report.subset_weights(headline, outer)
    reserved_values = {name: frame.join(reserved.select('qid'), on='qid') for name, frame in values.items()}
    reserved_summary = helper.summarize(reserved, reserved_values)
    reserved_summary['all_reserved_outer'] = reserved_summary.pop('all_fold0')
    all_summary = helper.summarize(population, values)
    all_summary['all_queries'] = all_summary.pop('all_fold0')
    result = {'primary': 'p0_minus_p05 standalone RR25 on reserved_outer; no fitted combination',
              'scope': 'fresh v2 gate-free arithmetic-density summaries; frozen top500 lists, all queries retained',
              'limitations': ['not historical NP power-gain replication', 'standalone scores do not establish added-feature or fused-ranker utility',
                              'reserved outer retains historical stage1/guided-list dependencies; no leaderboard prediction or adoption'],
              'metric': 'reviewed exact random-tie expected RR25; absent/unsupported truth zero',
              'features': dict(zip(['p05', 'p0'], builder.FEATURES, strict=True)),
              'bindings': bindings, 'reserved_outer': reserved_summary,
              'all_queries_descriptive': all_summary,
              'candidate_statuses': features.group_by('density_view_status').len().to_dicts(),
              'queries': metrics.to_dicts(), 'wall_seconds': time.monotonic() - started}
    # Same source-bound closure before and after computation; no changed evidence is certified.
    _, _, final_bindings = verify_features(packet, builder)
    if final_bindings != {k: v for k, v in bindings.items() if k in final_bindings}:
        raise ValueError('feature evidence changed during metric calculation')
    if any(digest(path) != expected for path, expected in bindings.items()):
        raise ValueError('diagnostic dependency changed during metric calculation')
    helper.publish(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--metric-helper', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.packet, args.metric_helper, args.out)
