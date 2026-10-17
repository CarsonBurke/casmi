#!/usr/bin/env python3
"""Replay a completed frozen string panel and audit local prefix telemetry on CPU.

No model imports or execution. Finite string scores never become identity mass
or a certificate about cached decoding, search or molecular generalization.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def load_consumer(manifest):
    path = Path(manifest['consumer']['path'])
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest['consumer']['sha256']:
        raise ValueError('frozen consumer changed')
    spec = importlib.util.spec_from_file_location('_panel_consumer', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def validate_telemetry(row, sequence, vocab):
    """Check mask counts and probability/rank consistency, not unrecorded logits."""
    telemetry = row.get('prefix_telemetry')
    targets = sequence['target_token_ids']
    if not isinstance(telemetry, list) or len(telemetry) != len(targets):
        raise ValueError('exact active prefix telemetry required')
    for i, (t, target, remaining) in enumerate(zip(
            telemetry, targets, sequence['remaining_heavy_before_prediction'], strict=True)):
        allowed = [all(a <= n for a, n in zip(atoms, remaining, strict=True)) for atoms in vocab['atoms']]
        allowed[vocab['pad']] = allowed[vocab['bos']] = False
        allowed[vocab['eos']] = not any(remaining)
        lo, hi, count = (t.get(k) for k in ('rank_min', 'rank_max', 'finite_allowed_vocab'))
        gap = t.get('best_minus_selected_log_probability')
        lp = row['token_log_probabilities'][i]
        if (t.get('prefix_position') != i + 1 or t.get('selected_token_id') != target
                or any(type(x) is not int for x in (lo, hi, count))
                or not 1 <= lo <= hi <= count or count != sum(allowed) or not allowed[target]
                or type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0
                or type(lp) not in (int, float) or not math.isfinite(lp) or lp > 0):
            raise ValueError('invalid active prefix identity/mask/rank/gap')
        # At least hi allowed tokens are >= the selected probability. A best
        # token has exactly zero gap, including BF16 ties. Allow FP32 rounding.
        if ((lo == 1) != (gap == 0) or lp + gap > 2e-5 or lp > -math.log(hi) + 2e-5):
            raise ValueError('prefix probability contradicts local rank/gap')
        lower_mass = hi * math.exp(lp) if lo == 1 else math.exp(lp + gap) + (hi - 1) * math.exp(lp)
        if lower_mass > 1 + 2e-5:
            raise ValueError('prefix probability and best gap imply impossible total mass')


def verify_preregistration(packet, terminal, manifest):
    seal = read_json(packet / 'admission-seal.json')
    for name, expected in seal['bindings'].items():
        if sha(packet / name) != expected:
            raise ValueError('changed sealed launch/review: ' + name)
    launch = read_json(packet / 'launch-v3.json')
    if sha(packet / 'preregistration.json') != launch['preregistration_sha256']:
        raise ValueError('preregistration differs from sealed launch')
    prereg = read_json(packet / 'preregistration.json')
    if (prereg['manifest']['sha256'] != terminal['manifest_sha256']
            or prereg['request'] != manifest['request'] or prereg['consumer'] != manifest['consumer']
            or prereg['checkpoint'] != manifest['checkpoint']
            or launch['supervisor_sha256'] != terminal['supervisor_sha256']
            or sha(Path(launch['argv'][2])) != terminal['supervisor_sha256']):
        raise ValueError('preregistration/source/terminal binding differs')
    if (prereg['prediction']['negative_truth_margins_common_each_arm_min_misses'] != 5
            or prereg['prediction']['A_improves_margin_at_least_2nats_max_misses'] != 2
            or prereg['prediction']['rival_prediction'] !=
            'at least4misses exceed fixed rival maximum by>=2nats under EACHcommonarm redirects next experiment toward search/serialization; finite panel cannot prove global search failure'):
        raise ValueError('forecast implementation differs from frozen prediction')


def replay(request, bundle, consumer, root):
    contract = consumer.load_contract(root, request)
    regenerated = contract.readout(request, bundle['payload'], bundle['execution_receipt'])
    if any(bundle['readout'].get(k) != v for k, v in regenerated.items()):
        raise ValueError('published readout differs from frozen arithmetic replay')
    sequences = {(q['qid'], s['sequence_id']): s['sequence']
                 for q in request['queries'] for s in q['sequences']}
    for row in bundle['payload']['scores']:
        validate_telemetry(row, sequences[row['qid'], row['sequence_id']], request['vocabulary'])
    return regenerated


def describe(request, bundle):
    readout, scores = bundle['readout'], bundle['payload']['scores']
    index = {(s['qid'], s['arm'], s['context'], s['sequence_id']): s for s in scores}
    queries, origins = [], {'rival': [], 'positive_control': []}
    for query, result in zip(request['queries'], readout['queries'], strict=True):
        if query['qid'] != result['qid']:
            raise ValueError('query order differs')
        cells = result['cells']
        row = {k: result[k] for k in ('qid', 'pool', 'metric_key', 'previously_unreached')}
        row['edit_truth_present'] = query['edit_truth_present']
        row['cells'] = cells
        row['canonical_prefixes'] = {}
        row['positive_controls'] = {}
        for arm in ('U', 'A', 'F'):
            for context in ('common', 'empty'):
                key = arm + ':' + context
                target = index[query['qid'], arm, context, query['sequences'][0]['sequence_id']]
                prefix = target['prefix_telemetry']
                row['canonical_prefixes'][key] = {
                    'active_predictions': len(prefix),
                    'max_strict_local_rank': max(t['rank_min'] for t in prefix),
                    'max_tied_local_rank': max(t['rank_max'] for t in prefix),
                    'sum_best_minus_selected_nats': math.fsum(t['best_minus_selected_log_probability'] for t in prefix),
                    'max_best_minus_selected_nats': max(t['best_minus_selected_log_probability'] for t in prefix)}
                controls = result.get('positive_controls', [])
                if controls:
                    lift = max(c['cells'][key]['control_minus_canonical_sum_nats'] for c in controls)
                    row['positive_controls'][key] = {'observed_spellings': len(controls),
                        'best_observed_alias_minus_canonical_nats': lift,
                        'best_observed_alias_minus_wrong_max_nats': cells[key]['margin_sum_nats'] + lift}
        for seq in query['sequences']:
            if seq['role'] not in origins:
                continue
            for origin in seq.get('origins', []):
                score = index[query['qid'], origin['arm'], 'common', seq['sequence_id']]
                tf = math.fsum(v for v in score['token_log_probabilities'] if v is not None)
                origins[seq['role']].append(tf - origin['saved_log_probability'])
        queries.append(row)
    misses = [q for q in queries if q['previously_unreached']]
    negative = {a: sum(q['cells'][a + ':common']['margin_sum_nats'] < 0 for q in misses) for a in ('U', 'A', 'F')}
    gains = [q['qid'] for q in misses if q['cells']['A:common']['margin_sum_nats'] - q['cells']['U:common']['margin_sum_nats'] >= 2]
    robust = [q['qid'] for q in misses if all(q['cells'][a + ':common']['margin_sum_nats'] >= 2 for a in ('U', 'A', 'F'))]
    return {'schema': 'likelihood-panel-analysis-v1', 'scope': 'fixed conditional strings; no identity mass/search certificate',
        'numerical_admission': 'INDETERMINATE_UNMEASURED_FULL_FACTORIZED_CACHED_PARITY',
        'forecast': {'negative_misses_common': negative, 'A_gain_ge2_miss_qids': gains,
                     'robust_positive_miss_qids': robust,
                     'primary_prediction_matched': min(negative.values()) >= 5 and len(gains) <= 2,
                     'rival_prediction_matched': len(robust) >= 4},
        'negative_canonical_cells': sum(c['margin_sum_nats'] < 0 for q in queries for c in q['cells'].values()),
        'total_canonical_cells': len(queries) * 6,
        'forecast_discrimination_warning': 'canonical negatives also occur for reached identities; matching forecast does not identify missing-truth mechanism',
        'summary': readout['summary'], 'queries': queries,
        'saved_score_differences': {role: {'origin_count': len(v),
            'mean_signed_tf_minus_cached_nats': math.fsum(v) / len(v) if v else None,
            'mean_absolute_tf_minus_cached_nats': math.fsum(abs(x) for x in v) / len(v) if v else None,
            'max_absolute_tf_minus_cached_nats': max(map(abs, v), default=None)} for role, v in origins.items()},
        'saved_wrong_rival_pair_order': {k: v for k, v in readout['saved_score_parity'].items() if k != 'anchors'}}


def audit(root, packet, output):
    manifest_path = root / 'data/tmp/alignment_likelihood_launch_readiness_20261016_v1/manifest.json'
    manifest = read_json(manifest_path)
    terminal = read_json(packet / 'attempt/terminal.json')
    if sha(manifest_path) != terminal['manifest_sha256']:
        raise ValueError('launch manifest differs from terminal')
    verify_preregistration(packet, terminal, manifest)
    consumer = load_consumer(manifest)
    request_path = Path(manifest['request']['path'])
    request = json.loads(consumer.checked_bytes(request_path, manifest['request']['sha256']))
    verified = consumer.verify_sources(root, request)
    bundle_path = output / 'scored_bundle.json'
    if sha(bundle_path) != terminal['validation']['bundle_sha256']:
        raise ValueError('complete bundle differs from terminal')
    bundle = read_json(bundle_path)
    for name, key in [('scores.json', 'payload'), ('execution_receipt.json', 'execution_receipt'), ('readout.json', 'readout')]:
        if read_json(output / name) != bundle[key]:
            raise ValueError('bundle/convenience output differs: ' + name)
    receipt = bundle['execution_receipt']
    for binding in receipt['executor_sources'].values():
        if sha(root / binding['path']) != binding['sha256'] or binding['sha256'] != manifest['consumer']['sha256']:
            raise ValueError('published consumer source differs from receipt/launch')
    if (terminal['status'] != 'complete_conditional_string_diagnostic'
            or terminal['child_returncode'] != 0 or terminal['timed_out']
            or terminal['queued_job_id'] != receipt['queued_job_id']
            or terminal['completed_case_count'] != 1818 or terminal['elapsed_seconds'] > 600
            or receipt['scoring_implementation'] != 'factorized_teacher_forced'
            or receipt['full_forward_numerical_equivalence'] != 'UNPROVEN'
            or receipt['cached_decode_score_equivalence'] != 'UNPROVEN'):
        raise ValueError('completion/method/numerical admission differs')
    replay(request, bundle, consumer, root)
    report = describe(request, bundle)
    report['verified_source_files'] = verified
    report['prefix_rows_validated'] = sum(len(s['prefix_telemetry']) for s in bundle['payload']['scores'])
    report['execution'] = {'job_id': receipt['queued_job_id'], 'supervisor_elapsed_seconds': terminal['elapsed_seconds'],
                           'method': receipt['scoring_implementation'], 'model_calls_this_analysis': 0}
    paths = [manifest_path, request_path, packet / 'preregistration.json', packet / 'admission-seal.json',
             packet / 'launch-v3.json', packet / 'attempt/terminal.json', output / 'score_likelihood_diagnostic.py',
             bundle_path, output / 'scores.json', output / 'execution_receipt.json', output / 'readout.json', Path(__file__)]
    report['bindings'] = {str(p): sha(p) for p in paths}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = audit(a.source_root.resolve(), a.packet.resolve(), a.scores.resolve())
    with a.out.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('forecast', 'negative_canonical_cells', 'prefix_rows_validated')}))


if __name__ == '__main__':
    main()
