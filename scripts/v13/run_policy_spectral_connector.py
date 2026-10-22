#!/usr/bin/env python3
"""One source-bound MLQ lease: frozen inverse export, matched connector fit, full readout.

Imports of neural libraries occur only after fresh CPU reconstruction and authority
checks. There is no CPU, eager, alternate precision, reduced grid, or retry route.
"""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

VIEWS = ('U', 'direct_genuine', 'direct_swap', 'pooled_genuine', 'pooled_swap')
CONSUMED_JOBS = (13934, 14081, 14085, 14094, 14095, 14112, 14116, 14179)
OPTIONS = {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'}


def revised_protocol():
    return {'schema': 'policy-spectral-connector-protocol-v1',
        'budget': {'total_wall_cap_seconds': 900, 'external_group_guard_seconds': 890,
            'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0,
            'startup_failures_count': True, 'retry_or_budget_reset': False},
        'generator_policy': {'emulate_precision_casts': True},
        'inverse_policy': 'Original default policy; exact all22 exported feature audit equality to14095 before generator policy patch',
        'selection_route': 'Factorized encode once per64 query batch; decode candidate batches; same route as final readout',
        'training_route': 'Full compiled teacher-forced token-mean cross-entropy through frozen generator',
        'gradient_admission': 'Both arms first actual backward finite, aggregate nonzero before either optimizer step; upstream zeros permitted',
        'exposure': {'epochs_per_arm': 12, 'updates_per_arm': 192, 'batch_size': 64},
        'scope': 'New within-policy U baseline; original14095 remains failed; no original scorer restoration or numerical-route parity claim'}


def validate_export_audit(actual, expected):
    if (actual != expected or len(actual) != 22
            or [r['start_qid'] for r in actual] != list(range(0, 1408, 64))
            or any(r['queries'] != 64 or set(r['feature_bytes_sha256']) != {'u', 'raw_condition', 'peak_states', 'peak_mask'}
                or any(len(v) != 64 for v in r['feature_bytes_sha256'].values()) for r in actual)):
        raise ValueError('original-policy complete22batch inverse export differs')


def validate_gradient_audit(audit):
    if set(audit) != {'direct', 'pooled'}:
        raise ValueError('both first-step gradient audits required')
    for arm in audit.values():
        parameters = arm.get('parameters', {})
        if (arm.get('frozen_generator_gradients') != 0 or arm.get('connector_nonzero_finite') is not True
                or not parameters or any(not p['finite'] for p in parameters.values())
                or not any(p['nonzero_count'] > 0 for p in parameters.values())):
            raise ValueError('first-real-step connector gradient/frozen generator audit failed')


def validate_memory_audit(report, arm, plan, job, request_sha256, plan_sha256):
    expected = {'arm': arm, 'qids': plan['roles']['train'][:64], 'queued_job_id': job,
        'execution_request_file_sha256': request_sha256, 'plan_file_sha256': plan_sha256,
        'gate_memory_exact': True, 'gate_mask_exact': True, 'memory_shape_equal': True, 'mask_shape_equal': True,
        'memory_different_count': 0, 'mask_different_count': 0,
        'finite': {'original_memory': True, 'adapted_memory': True,
            'original_nonfinite_count': 0, 'adapted_nonfinite_count': 0}}
    types = report.get('dtypes', {})
    if (any(report.get(k) != v for k, v in expected.items())
            or types.get('original_memory') != types.get('adapted_memory')
            or types.get('original_mask') != 'torch.bool' or types.get('adapted_mask') != 'torch.bool'):
        raise ValueError('durable zero-offset memory admission differs')


def validate_policy_witness(witness):
    fields = {'emulate_precision_casts', 'eager_numerics_use_pytorch_libdevice'}
    if (set(witness) != {'before', 'active'} or any(set(v) != fields for v in witness.values())
            or any(type(v) is not bool for row in witness.values() for v in row.values())
            or witness['before']['emulate_precision_casts'] is not False
            or witness['active']['emulate_precision_casts'] is not True
            or witness['before']['eager_numerics_use_pytorch_libdevice'] != witness['active']['eager_numerics_use_pytorch_libdevice']):
        raise ValueError('generator compiler policy witness differs')


def validate_policy_lineage(root, request):
    module = load(root, request['sources']['precision_consumer'], '_policy_precision_admission')
    policy_request = checked(root, request['sources']['precision_request'])
    bundle_path = checked(root, request['sources']['precision_bundle'])
    result = module.audit(SimpleNamespace(source_root=root, request=policy_request,
        request_sha256=request['sources']['precision_request']['sha256'], out=bundle_path.parent, queued_job_id=14179))
    terminal = read(checked(root, request['sources']['precision_terminal']))
    if (terminal['id'] != 14179 or terminal['state'] != 'succeeded' or terminal['attemptCount'] != 1
            or terminal['attempts'][0]['exitCode'] != 0):
        raise ValueError('completed single-attempt14179 required')
    precision_request = read(policy_request)
    if precision_request['sources']['consumer'] != request['sources']['precision_consumer']:
        raise ValueError('precision source binding differs')
    for name in ('inductor_config', 'inductor_compile_tasks', 'inductor_triton'):
        if request['sources'][name] != precision_request['sources'][name]:
            raise ValueError('installed compiler binding differs: ' + name)
    payload = read(bundle_path)
    if payload['readout']['forecast_both_strict_heads_finite_exact_equal_strict_U'] is not True:
        raise ValueError('completed strict-policy exact memory admission missing')
    return result


def scientific_addendum():
    return {'schema': 'spectral-connector-scientific-addendum-v1',
        'mechanism_gate': 'Original frozen three-part evaluation mechanism gate unchanged',
        'practical_continuation_gate': {'role': 'evaluation',
            'direct_genuine_minus_U_mean_margin_ge': 0.0,
            'direct_rescues_minus_losses_from_U_ge': 0, 'combine': 'ALL'},
        'interpretation': 'Mechanism and practical gates reported separately; neither proves deployment benefit or changes prior14081 failed rescue gate.',
        'zero_offset_parity_scope': 'Exact encoder memory check on first64 training queries only; no full/cached numerical equivalence certificate'}


def validate_generator_config(actual, expected):
    if actual != expected:
        raise ValueError('loaded generator complete configuration differs from bound production lineage')


def validate_neural_receipt(receipt, parent):
    validate_gradient_audit(receipt.get('gradient_audit', {}))
    if receipt.get('revised_protocol') != revised_protocol():
        raise ValueError('revised protocol differs')
    frozen = receipt.get('frozen_generator_parameter_audit', {})
    if not frozen.get('before') or frozen.get('before') != frozen.get('after'):
        raise ValueError('frozen generator parameter digest differs')
    required = {
        'inverse_compilation': {**OPTIONS, 'dynamic': False},
        'runtime_inventory_sha256': digest(parent['sources']['model']['runtime_sources']),
        'scientific_addendum': scientific_addendum(),
        'zero_offset_parity_scope': scientific_addendum()['zero_offset_parity_scope']}
    if any(receipt.get(k) != v for k, v in required.items()):
        raise ValueError('receipt frozen gradients, inverse compilation, inventory or scientific scope differs')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def checked(root, ref):
    path = root / ref['path']
    if sha(path) != ref['sha256']:
        raise ValueError('changed bound file: ' + str(path))
    return path


def load(root, ref, name):
    path = checked(root, ref)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses require a registered module.
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def publish(path, value):
    """Atomic durable publication into a fresh, exclusively owned output directory."""
    path = Path(path)
    if path.exists():
        raise ValueError('refuse to replace result: ' + str(path))
    temporary = path.with_suffix(path.suffix + '.writing')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require_fresh_interpreter():
    if any(n == 'casmi' or n.startswith('casmi.') or n.split('.')[0] in ('torch', 'jax', 'tensorflow') for n in sys.modules):
        raise ValueError('fresh interpreter without neural imports required')


def preflight(args):
    require_fresh_interpreter()
    root = args.source_root.resolve()
    if not args.execution_authorized or not sys.dont_write_bytecode:
        raise ValueError('explicit execution flag and python -B required')
    if type(args.queued_job_id) is not int or args.queued_job_id <= 0 or args.queued_job_id in CONSUMED_JOBS:
        raise ValueError('actual new queued job ID required')
    if sha(args.execution_request) != args.execution_request_sha256 or sha(args.plan) != args.plan_sha256:
        raise ValueError('execution request or plan file SHA differs')
    request, plan, authority = read(args.execution_request), read(args.plan), read(args.authorization_file)
    if request.get('scientific_addendum') != scientific_addendum():
        raise ValueError('prospective scientific addendum differs')
    if request['schema'] != 'policy-spectral-connector-execution-v1':
        raise ValueError('execution schema differs')
    if checked(root, request['plan']).resolve() != args.plan.resolve():
        raise ValueError('request binds another plan')
    required = {'execution_request_file_sha256': args.execution_request_sha256,
        'plan_file_sha256': args.plan_sha256, 'consumer_sha256': sha(Path(__file__)),
        'queued_job_id': args.queued_job_id, 'total_wall_cap_seconds': 900,
        'external_group_guard_seconds': 890, 'max_attempts': 1, 'max_parallel_runs': 1,
        'priority': 0, 'execution_authorized': True, 'group_guard_admitted': True}
    if any(authority.get(k) != v or type(authority.get(k)) is not type(v) for k, v in required.items()):
        raise ValueError('actual-job, source, budget, or group-guard authority differs')
    for ref in request['sources'].values():
        checked(root, ref)
    if checked(root, request['sources']['runtime']).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('executing consumer differs from frozen source')
    parent = read(checked(root, request['parent_request']))
    environment = {'python': platform.python_version(), 'packages': {name: importlib.metadata.version(name) for name in parent['environment']['packages']}}
    if environment != parent['environment']:
        raise ValueError('frozen execution environment differs')
    if request['parent_request'] != plan['sources']['parent']:
        raise ValueError('parent source lineage differs')
    if request['sources']['planner']['sha256'] != plan['sources']['consumer']['sha256']:
        raise ValueError('execution planner differs from CPU-qualified plan producer')
    planner = load(root, request['sources']['planner'], '_connector_planner')
    if request.get('revised_protocol') != revised_protocol() or request['budget'] != revised_protocol()['budget'] or plan['protocol'] != planner.protocol():
        raise ValueError('frozen finite protocol differs')
    validate_policy_lineage(root, request)
    validate_export_audit(read(checked(root, request['sources']['original_inverse_feature_audit'])),
        read(checked(root, request['sources']['original_inverse_feature_audit'])))
    values = planner.gather(root, plan['sources'])
    if planner.build_plan(*values, plan['sources']) != plan:
        raise ValueError('plan differs from original source reconstruction')
    runtime = root / parent['sources']['model']['runtime_root']
    for name, expected in parent['sources']['model']['runtime_sources'].items():
        if sha(runtime / name) != expected:
            raise ValueError('changed frozen production runtime: ' + name)
    protected = [runtime, args.plan.parent.resolve(), args.execution_request.parent.resolve()]
    protected += [checked(root, ref).parent.resolve() for name, ref in parent['sources'].items()
                  if isinstance(ref, dict) and 'path' in ref and name.endswith(('consumer', 'helper', 'contract'))]
    if any(args.out.resolve().is_relative_to(path) for path in protected):
        raise ValueError('output must be outside protected source packets')
    if args.out.exists():
        raise ValueError('fresh exclusive output directory required')
    return request, plan, authority, parent, planner, runtime


def peak_indices(packed, queries):
    """Validate packed ownership before gathering; never borrow adjacent spectra."""
    import numpy as np
    starts = np.asarray(packed['spec_tok'], dtype=np.int64)
    owners = np.asarray(packed['tok_spec']).reshape(-1)
    conditional = np.asarray(packed['tok_cond']).reshape(-1)
    if len(starts) != len(queries) or not np.asarray(packed['spec_valid']).all():
        raise ValueError('complete packed spectrum batch required')
    counts = np.asarray([q['acquisition']['actual_peak_count'] for q in queries])
    if np.any(counts < 1) or np.any(counts > 128):
        raise ValueError('exact positive top128 peak counts required')
    mask = np.arange(128)[None] < counts[:, None]
    locations = starts[:, None] + 1 + np.arange(128)[None]
    if (np.any(owners[starts] != np.arange(len(starts))) or not conditional[starts].all()
            or np.any(locations[mask] >= len(owners))
            or np.any(owners[locations[mask]] != np.broadcast_to(np.arange(len(starts))[:, None], mask.shape)[mask])
            or conditional[locations[mask]].any()):
        raise ValueError('packed condition/peak ownership differs')
    # Invalid slots may cross rows or array bounds; redirect them to their own
    # condition token before gather, then zero explicitly with the valid mask.
    return starts, np.where(mask, locations, starts[:, None]), mask


def feature_owners(plan, qids, swapped=False):
    """Swapping changes peak values alone; every target covariate retains its owner."""
    donor_qids = []
    for qid in qids:
        row = plan['queries'][qid]
        if row['qid'] != qid:
            raise ValueError('ordered query ownership required')
        donor = row if not swapped else plan['queries'][row['donor_qid']]
        if swapped:
            names = ('lib', 'adduct', 'mode', 'domain', 'high_res', 'ce_class', 'actual_peak_count')
            if (donor['qid'] == qid or donor['role'] != row['role'] or donor['formula'] != row['formula']
                    or donor['donor_qid'] != qid or donor['metric_key'] == row['metric_key']
                    or any(donor['acquisition'][k] != row['acquisition'][k] for k in names)):
                raise ValueError('same-role matched mutual wrong-identity donor required')
        donor_qids.append(donor['qid'])
    return {'u': list(qids), 'raw_condition': list(qids), 'peak_states': donor_qids, 'peak_mask': list(qids)}


def training_epoch(plan, epoch):
    if type(epoch) is not int or not 0 <= epoch < 12:
        raise ValueError('exact epoch0..11 required')
    rows = [plan['queries'][i] for i in plan['roles']['train']]
    if len(rows) != 1024 or len({r['metric_key'] for r in rows}) != 1024:
        raise ValueError('complete1024 distinct training identities required')
    return [(r['qid'], r['training_spelling_indices'][epoch]) for r in rows]


def best_epoch(values):
    if len(values) != 12 or any(not math.isfinite(v) for v in values):
        raise ValueError('all12 finite selection measurements required')
    return min(range(12), key=lambda i: values[i]) + 1


def logmeanexp(values):
    if len(values) != 4 or any(not math.isfinite(x) for x in values):
        raise ValueError('four finite first-EOS string scores required')
    maximum = max(values)
    return maximum + math.log(sum(math.exp(v - maximum) for v in values) / 4)


def sequence_expander(planner, vocabulary, helper):
    # Keep only consumed arrays, not the frozen helper's large per-prefix heavy
    # schedule. The contract hash is checked once for each unique graph spelling.
    cache = {}
    def expand(graph, index):
        compact = graph['sequences'][index]['sequence']
        key = (graph['metric_key'], index, compact['contract_sha256'])
        if key not in cache:
            full = planner.expand_sequence(graph, index, vocabulary, helper)
            cache[key] = {k: full[k] for k in ('input_token_ids', 'target_token_ids',
                'active_predictions', 'max_predictions', 'score_mask')}
        return cache[key]
    return expand


def case_sequence(plan, case, expand=None):
    row = plan['queries'][case['qid']]
    identity = next(i for i in row['identities'] if i['metric_key'] == case['identity_key'])
    return (identity['graph']['sequences'][case['spelling_index']]['sequence'] if expand is None
            else expand(identity['graph'], case['spelling_index']))


def validate_scores(plan, scores, helper=None, expand=None):
    expected = {(v, c['case_id']) for v in VIEWS for c in plan['evaluation_cases']}
    actual = [(s['view'], s['case_id']) for s in scores]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('complete unique five-view held score grid required')
    bound_cases = {c['case_id']: c for c in plan['evaluation_cases']}
    for score in scores:
        case = bound_cases[score['case_id']]
        if any(score.get(k) != v for k, v in case.items()):
            raise ValueError('score case ownership differs from frozen plan')
        sequence = case_sequence(plan, case, expand)
        values = score['token_log_probabilities']
        if (type(score['sum_log_probability']) not in (int, float)
                or type(score['raw_sum_log_probability']) not in (int, float)
                or score['active_predictions'] != sequence['active_predictions']
                or len(values) != sequence['max_predictions']
                or not math.isfinite(score['raw_sum_log_probability']) or score['raw_sum_log_probability'] > 0
                or not math.isfinite(score['sum_log_probability']) or score['sum_log_probability'] > 0):
            raise ValueError('finite complete active scores required')
        active = []
        for keep, value in zip(sequence['score_mask'], values, strict=True):
            if keep:
                if type(value) not in (int, float) or not math.isfinite(value) or value > 0:
                    raise ValueError('finite nonpositive active token scores required')
                active.append(value)
            elif value is not None:
                raise ValueError('post-EOS padding must be explicitly unscored')
        if len(active) != sequence['active_predictions'] or not active or math.fsum(active) != score['sum_log_probability']:
            raise ValueError('first-EOS score arithmetic differs')
        if helper is not None:
            measured = helper.selected_log_probability(sequence, values)
            if measured['sum_log_probability'] != score['sum_log_probability']:
                raise ValueError('frozen helper first-EOS arithmetic differs')


def readout(plan, scores, expand=None):
    validate_scores(plan, scores, expand=expand)
    by_query = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for score in scores:
        by_query[score['qid']][score['view']][score['identity_key']][score['spelling_index']] = score
    queries = []
    for row in plan['queries']:
        if row['role'] == 'train':
            continue
        views = {}
        for view in VIEWS:
            supports, raw = {}, {}
            for identity in row['identities']:
                key = identity['metric_key']
                strings = by_query[row['qid']][view][key]
                if set(strings) != set(range(4)):
                    raise ValueError('all four fixed strings per identity required')
                supports[key] = logmeanexp([strings[i]['sum_log_probability'] for i in range(4)])
                raw[key] = statistics.mean(-strings[i]['raw_sum_log_probability'] / strings[i]['active_predictions'] for i in range(4))
            truth = row['metric_key']
            wrong = [v for k, v in supports.items() if k != truth]
            if not wrong:
                raise ValueError('same-formula wrong support required')
            views[view] = {'truth_support': supports[truth], 'max_wrong_support': max(wrong),
                'margin': supports[truth] - max(wrong), 'truth_raw_token_nll': raw[truth],
                'identity_supports': supports}
        direct = views['direct_genuine']['margin']
        pooled = views['pooled_genuine']['margin']
        baseline = views['U']['margin']
        swap = views['direct_swap']['margin']
        queries.append({'qid': row['qid'], 'metric_key': row['metric_key'], 'role': row['role'],
            'lib': row['acquisition']['lib'], 'domain': row['acquisition'].get('domain', 'unavailable'),
            'donor_qid': row.get('donor_qid'), 'strata': row['graph'].get('strata', 'unavailable'),
            'views': views, 'direct_minus_pooled': direct - pooled,
            'direct_genuine_minus_swap': direct - swap,
            'direct_rescue_from_U': baseline <= 0 < direct, 'direct_loss_from_U': direct <= 0 < baseline,
            'pooled_rescue_from_U': baseline <= 0 < pooled, 'pooled_loss_from_U': pooled <= 0 < baseline,
            'direct_minus_U': direct - baseline, 'pooled_minus_U': pooled - baseline,
            'direct_minus_U_truth_raw_token_nll': views['direct_genuine']['truth_raw_token_nll'] - views['U']['truth_raw_token_nll'],
            'pooled_minus_U_truth_raw_token_nll': views['pooled_genuine']['truth_raw_token_nll'] - views['U']['truth_raw_token_nll'],
            'direct_pooled_positive_cell': [direct > 0, pooled > 0],
            'thresholds': {str(t): {'direct_minus_pooled_ge': direct - pooled >= t,
                                  'direct_genuine_minus_swap_ge': direct - swap >= t} for t in (0, 1, 2)}})
    roles = {}
    for role in ('development', 'selection', 'evaluation'):
        rows = [r for r in queries if r['role'] == role]
        if len(rows) != 128:
            raise ValueError('complete128 per held role required')
        a = statistics.mean(r['direct_minus_pooled'] for r in rows)
        b = sum(r['direct_minus_pooled'] > 0 for r in rows)
        c = statistics.mean(r['direct_genuine_minus_swap'] for r in rows)
        roles[role] = {'direct_minus_pooled_mean': a, 'direct_minus_pooled_positive': b,
            'direct_genuine_minus_swap_mean': c, 'joint_gate': a >= 1 and b >= 72 and c >= 1,
            'direct_rescues_from_U': sum(r['direct_rescue_from_U'] for r in rows),
            'direct_losses_from_U': sum(r['direct_loss_from_U'] for r in rows),
            'pooled_rescues_from_U': sum(r['pooled_rescue_from_U'] for r in rows),
            'pooled_losses_from_U': sum(r['pooled_loss_from_U'] for r in rows)}
        for arm in ('direct', 'pooled'):
            gains = [r[arm + '_minus_U'] for r in rows]
            nll = [r[arm + '_minus_U_truth_raw_token_nll'] for r in rows]
            roles[role][arm + '_minus_U'] = {'mean': statistics.mean(gains), 'median': statistics.median(gains),
                'min': min(gains), 'max': max(gains), 'positive': sum(v > 0 for v in gains)}
            roles[role][arm + '_minus_U_truth_raw_token_nll'] = {'mean': statistics.mean(nll),
                'median': statistics.median(nll), 'min': min(nll), 'max': max(nll), 'positive': sum(v > 0 for v in nll)}
        roles[role]['practical_continuation_gate'] = (roles[role]['direct_minus_U']['mean'] >= 0
            and roles[role]['direct_rescues_from_U'] - roles[role]['direct_losses_from_U'] >= 0)
    pooled_differences = []
    indexed = {(s['view'], s['case_id']): s for s in scores}
    for c in plan['evaluation_cases']:
        pooled_differences.append(abs(indexed['pooled_genuine', c['case_id']]['sum_log_probability'] - indexed['pooled_swap', c['case_id']]['sum_log_probability']))
    pairs = []
    by_qid = {r['qid']: r for r in queries}
    for row in queries:
        donor = row['donor_qid']
        if donor is not None and row['qid'] < donor:
            other = by_qid[donor]
            pairs.append({'qids': [row['qid'], donor], 'role': row['role'],
                'mean_direct_minus_pooled': (row['direct_minus_pooled'] + other['direct_minus_pooled']) / 2,
                'mean_direct_genuine_minus_swap': (row['direct_genuine_minus_swap'] + other['direct_genuine_minus_swap']) / 2,
                'gain_sign_discordant': (row['direct_minus_pooled'] > 0) != (other['direct_minus_pooled'] > 0)})
    library_counts = {role: dict(Counter(r['lib'] for r in queries if r['role'] == role)) for role in roles}
    domain_counts = {role: dict(Counter(r['domain'] for r in queries if r['role'] == role)) for role in roles}
    target_roles = {r['metric_key']: r['role'] for r in plan['queries']}
    rival_target_roles = {role: dict(Counter(target_roles.get(i['metric_key'], 'not_target')
        for r in plan['queries'] if r['role'] == role for i in r['identities'] if i['metric_key'] != r['metric_key'])) for role in roles}
    pair_counts = {role: {'pairs': sum(p['role'] == role for p in pairs),
        'mean_gain_positive': sum(p['role'] == role and p['mean_direct_minus_pooled'] > 0 for p in pairs),
        'gain_sign_discordant': sum(p['role'] == role and p['gain_sign_discordant'] for p in pairs)} for role in roles}
    return {'status': 'complete', 'roles': roles, 'queries': queries, 'matched_pairs': pairs, 'matched_pair_counts': pair_counts, 'library_counts': library_counts,
        'domain_counts': domain_counts, 'rival_target_role_counts': rival_target_roles,
        'pooled_swap_max_abs_string_score_difference': max(pooled_differences),
        'pooled_feature_invariance_expected': True, 'pooled_score_invariance_exact': max(pooled_differences) == 0,
        'prospective_primary_gate': roles['evaluation']['joint_gate'],
        'prospective_practical_continuation_gate': roles['evaluation']['practical_continuation_gate'],
        'scientific_addendum': scientific_addendum(),
        'scope': 'Local conditional feasibility; finite fixedK4 support; no deployment/population/identity-mass or full-factorized numerical parity claim.'}


def zero_offset_memory_diagnostics(original, adapted, original_mask, adapted_mask, *, dtypes=None):
    """CPU array arithmetic only; report the exact gate without setting a tolerance.

    Relative error is symmetric: abs(a-b)/max(abs(a),abs(b)); a pair of zeros
    has relative error zero. Nonfinite pairs are counted and excluded from error
    summaries, whose denominator is the number of finite pairs.
    """
    import numpy as np
    original, adapted = np.asarray(original), np.asarray(adapted)
    original_mask, adapted_mask = np.asarray(original_mask), np.asarray(adapted_mask)
    memory_shape_equal = original.shape == adapted.shape
    mask_shape_equal = original_mask.shape == adapted_mask.shape
    report = {'dtypes': dtypes or {'original_memory': str(original.dtype), 'adapted_memory': str(adapted.dtype),
        'original_mask': str(original_mask.dtype), 'adapted_mask': str(adapted_mask.dtype)},
        'shapes': {'original_memory': list(original.shape), 'adapted_memory': list(adapted.shape),
            'original_mask': list(original_mask.shape), 'adapted_mask': list(adapted_mask.shape)},
        'memory_shape_equal': memory_shape_equal, 'mask_shape_equal': mask_shape_equal,
        'gate_memory_exact': bool(np.array_equal(original, adapted)),
        'gate_mask_exact': bool(np.array_equal(original_mask, adapted_mask)),
        'finite': {'original_memory': bool(np.isfinite(original).all()), 'adapted_memory': bool(np.isfinite(adapted).all()),
            'original_nonfinite_count': int((~np.isfinite(original)).sum()),
            'adapted_nonfinite_count': int((~np.isfinite(adapted)).sum())},
        'mask_different_count': int(np.count_nonzero(original_mask != adapted_mask)) if mask_shape_equal else None,
        'memory_different_count': int(np.count_nonzero(original != adapted)) if memory_shape_equal else None,
        'error_summary_scope': 'Elementwise finite pairs only; null summaries if shapes differ or no finite pairs',
        'relative_error_definition': 'abs(adapted-original)/max(abs(original),abs(adapted)); both zero =>0; nonfinite pairs excluded',
        'offset_telemetry': 'Unavailable: no separate connector neural pass is added',
        'causal_scope': 'Observed memory/mask discrepancy only; cause undetermined'}
    error = {'finite_pairs': None, 'max_abs': None, 'rms': None,
        'symmetric_relative_max': None, 'symmetric_relative_rms': None, 'both_zero_pairs': None}
    if memory_shape_equal:
        first, second = original.astype(np.float64), adapted.astype(np.float64)
        finite = np.isfinite(first) & np.isfinite(second)
        error['finite_pairs'] = int(finite.sum())
        if finite.any():
            first, second = first[finite], second[finite]
            difference = np.abs(second - first)
            denominator = np.maximum(np.abs(first), np.abs(second))
            relative = np.divide(difference, denominator, out=np.zeros_like(difference), where=denominator != 0)
            error.update({'max_abs': float(difference.max()), 'rms': float(np.sqrt(np.mean(difference ** 2))),
                'symmetric_relative_max': float(relative.max()), 'symmetric_relative_rms': float(np.sqrt(np.mean(relative ** 2))),
                'both_zero_pairs': int((denominator == 0).sum())})
    report['memory_error'] = error
    return report


def enforce_zero_offset_audit(path, report):
    """Publish the diagnostic durably before enforcing the unchanged exact gate."""
    publish(path, report)
    if not report['gate_mask_exact'] or not report['gate_memory_exact']:
        raise ValueError('zero-offset U memory equivalence failed before fit: '
            f"mask_exact={report['gate_mask_exact']}, memory_exact={report['gate_memory_exact']}; durable audit={path}")


def selection_route_diagnostics(result, history, selected_epochs):
    report = {}
    for arm in ('direct', 'pooled'):
        rows = [r for r in result['queries'] if r['role'] == 'selection']
        if len(rows) != 128:
            raise ValueError('complete selection diagnostic required')
        chosen = history[arm]['selection_identity_K4_token_nll'][selected_epochs[arm] - 1]
        final = statistics.mean(r['views'][arm + '_genuine']['truth_raw_token_nll'] for r in rows)
        report[arm] = {'selected_epoch_factorized_token_nll': chosen,
            'final_factorized_token_nll': final, 'final_minus_selector': final - chosen}
    return {'arms': report, 'scope': 'Descriptive same factorized route selected/final discrepancy on128selection targetK4; no numerical parity certification or new model calls'}


def execute(args):
    started = time.monotonic()
    request, plan, authority, parent, planner, runtime = preflight(args)
    authority_sha256 = sha(args.authorization_file)
    args.out.mkdir(parents=True, exist_ok=False)
    def phase(name, **fields):
        print(json.dumps({'phase': name, 'elapsed_seconds': time.monotonic() - started, **fields}), flush=True)
    phase('authority_and_CPU_reconstruction_complete', queued_job_id=args.queued_job_id)
    root = args.source_root.resolve()
    sys.path.insert(0, str(runtime / 'src'))
    import torch
    import torch.nn.functional as F
    from torch._inductor import config as inductor_config

    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.sample import constrain_logits
    from casmi.inverse.data import pack_spectra
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore
    precision_module = load(root, request['sources']['precision_consumer'], '_active_precision_policy')
    before_policy = precision_module.precision_policy_snapshot(inductor_config)
    if before_policy['emulate_precision_casts'] is not False:
        raise ValueError('inverse export requires original default compiler policy')
    initialize_cuda()
    torch._dynamo.config.suppress_errors = False
    verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
    module = load(root, request['sources']['model'], '_spectral_connector_model')
    numerical = load(root, parent['sources']['numerical_consumer'], '_connector_numerical')
    helper = load(root, parent['sources']['likelihood_helper'], '_connector_likelihood_helper')
    expand = sequence_expander(planner, parent['vocabulary'], helper)
    inverse, _ = load_inverse(checked(root, plan['sources']['inverse_checkpoint']), 'cuda')
    inverse.requires_grad_(False)
    encode_inverse = torch.compile(inverse.spec.encode, **{**OPTIONS, 'dynamic': False})
    store = SpectrumStore((root / plan['sources']['meta']['path']).parent)
    features = {key: [] for key in ('u', 'raw_condition', 'peak_states', 'peak_mask')}
    export_audit = []
    with torch.no_grad():
        for start in range(0, len(plan['queries']), 64):
            rows = plan['queries'][start:start + 64]
            if len(rows) != 64:
                raise ValueError('complete fixed export batches required')
            packed = pack_spectra(store, [r['spectrum_id'] for r in rows], 128, 136, rows=64)
            starts, locations, mask = peak_indices(packed, rows)
            for row in rows:
                sid = row['spectrum_id']
                masses, intensities = planner.retained_peaks(*store.peaks(sid))
                value = hashlib.sha256(masses.astype('<f8').tobytes() + intensities.astype('<f4').tobytes()).hexdigest()
                if value != row['acquisition']['peaks_sha256']:
                    raise ValueError('export raw peak bytes differ from frozen plan')
            batch = {k: torch.from_numpy(v).to('cuda') for k, v in packed.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                u, states = encode_inverse(batch)
            valid = torch.as_tensor(mask, device='cuda')
            raw = states[torch.as_tensor(starts, device='cuda')].float()
            peaks = states[torch.as_tensor(locations, device='cuda')].float()
            peaks = torch.where(valid[..., None], peaks, 0)
            values = {'u': u.float(), 'raw_condition': raw, 'peak_states': peaks, 'peak_mask': valid}
            if any(not bool(torch.isfinite(t).all()) for t in values.values()):
                raise ValueError('nonfinite exported feature')
            if not bool(torch.allclose(u.float().norm(dim=-1), torch.ones(64, device='cuda'), atol=0.01, rtol=0)):
                raise ValueError('normalized U provenance admission failed')
            for key, tensor in values.items():
                features[key].append(tensor)
            export_audit.append({'start_qid': start, 'queries': 64,
                'feature_bytes_sha256': {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k, v in values.items()}})
    features = {k: torch.cat(v) for k, v in features.items()}
    del encode_inverse, inverse, store, states, batch
    gc.collect()
    torch.cuda.empty_cache()
    validate_export_audit(export_audit, read(checked(root, request['sources']['original_inverse_feature_audit'])))
    publish(args.out / 'feature_audit.json', export_audit)
    phase('inverse_export_complete', rows=len(plan['queries']), batches=len(export_audit))
    precision_admission = {'queued_job_id': 14179, 'bundle_sha256': request['sources']['precision_bundle']['sha256']}
    with inductor_config.patch({'emulate_precision_casts': True}):
        active_policy = precision_module.precision_policy_snapshot(inductor_config)
        if active_policy['emulate_precision_casts'] is not True:
            raise ValueError('active generator policy missing')
        policy_witness = {'before': before_policy, 'active': active_policy}
        validate_policy_witness(policy_witness)
        publish(args.out / 'active_generator_policy.json', policy_witness)
        generator, vocab, _ = load_generator(checked(root, plan['sources']['generator_checkpoint']),
            (root / parent['vocabulary']['source']['path']).parent)
        if list(vocab.tokens) != parent['vocabulary']['tokens'] or vocab.atoms().astype(int).tolist() != parent['vocabulary']['atoms']:
            raise ValueError('generator vocabulary differs from frozen lineage')
        lineage_parent = read(checked(root, parent['sources']['parent_request']))
        production_config = numerical.validate_lineage(root, lineage_parent, helper)
        validate_generator_config(vars(generator.config), production_config)
        generator.requires_grad_(False).eval()
        def parameter_hashes(model):
            return {name: hashlib.sha256(value.detach().view(torch.uint8).cpu().contiguous().numpy().tobytes()).hexdigest()
                for name, value in model.named_parameters()}
        frozen_generator_before = parameter_hashes(generator)
        publish(args.out / 'frozen_generator_before.json', frozen_generator_before)
        atoms = torch.as_tensor(vocab.atoms(), device='cuda')
        torch.manual_seed(0)
        direct = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('direct')).to('cuda')
        pooled = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('pooled')).to('cuda')
        pooled.connector.load_state_dict(copy.deepcopy(direct.connector.state_dict()))
        wrappers = {'direct': direct, 'pooled': pooled}
        precision_bundle = read(checked(root, request['sources']['precision_bundle']))
        archived_parameters = checked(root, request['sources']['precision_bundle']).parent / 'parameter_audit.json'
        if sha(archived_parameters) != precision_bundle['receipt']['parameter_audit_sha256']:
            raise ValueError('archived initial parameter audit changed')
        initial_parameters = {arm: {'parameter_hashes': {name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, value in wrapper.connector.state_dict().items()}, 'training': wrapper.training, 'generator_training': generator.training}
            for arm, wrapper in wrappers.items()}
        precision_module.validate_parameter_identity(initial_parameters, read(archived_parameters))
        publish(args.out / 'initial_connector_parameter_audit.json', initial_parameters)
        compiled = {arm: torch.compile(model, **OPTIONS) for arm, model in wrappers.items()}
        encoders = {arm: torch.compile(model.encode, **OPTIONS) for arm, model in wrappers.items()}
        base_encode = torch.compile(generator.encode, **OPTIONS)
        decode = torch.compile(generator.decode, **OPTIONS)
        heavy = torch.tensor([q['graph']['heavy'] for q in plan['queries']], device='cuda', dtype=torch.float32)
        hydrogen = torch.tensor([q['graph']['hydrogen'] for q in plan['queries']], device='cuda')
        mass = torch.tensor([q['graph']['mass'] for q in plan['queries']], device='cuda')
        def sequence(case):
            return case_sequence(plan, case, expand)
        def assemble(cases):
            sequences = [sequence(c) for c in cases]
            lengths = [s['active_predictions'] for s in sequences]
            width = max(lengths)
            inputs = torch.tensor([s['input_token_ids'] + [vocab.pad] * (width - n) for s, n in zip(sequences, lengths, strict=True)], device='cuda')
            targets = torch.tensor([s['target_token_ids'] + [vocab.pad] * (width - n) for s, n in zip(sequences, lengths, strict=True)], device='cuda')
            return inputs, targets, lengths
        def conditions(qids, swapped=False):
            owners = feature_owners(plan, qids, swapped)
            indices = torch.tensor(qids, device='cuda')
            donors = torch.tensor(owners['peak_states'], device='cuda')
            return {'u': features['u'][indices], 'raw_condition': features['raw_condition'][indices],
                'peak_states': features['peak_states'][donors], 'peak_mask': features['peak_mask'][indices],
                'heavy': heavy[indices], 'hydrogen': hydrogen[indices], 'mass': mass[indices]}
        precision_bundle = read(checked(root, request['sources']['precision_bundle']))
        # Zero-initialized connector must reproduce the original U memory before fitting.
        sanity_qids = plan['roles']['train'][:64]
        cond = conditions(sanity_qids)
        for name, tensor in cond.items():
            expected = precision_bundle['receipt']['condition_artifact']['tensors'][name]
            if (str(tensor.dtype) != expected['native_dtype'] or list(tensor.shape) != expected['shape']
                    or hashlib.sha256(tensor.detach().view(torch.uint8).cpu().contiguous().numpy().tobytes()).hexdigest() != expected['native_bytes_sha256']):
                raise ValueError('fresh64 native policy condition input differs: ' + name)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            original, original_mask = base_encode(embedding=cond['u'], heavy=cond['heavy'], hydrogen=cond['hydrogen'], mass=cond['mass'])
            for arm in wrappers:
                adapted, adapted_mask = encoders[arm](**cond)
                report = zero_offset_memory_diagnostics(original.detach().float().cpu().numpy(),
                    adapted.detach().float().cpu().numpy(), original_mask.detach().cpu().numpy(), adapted_mask.detach().cpu().numpy(),
                    dtypes={'original_memory': str(original.dtype), 'adapted_memory': str(adapted.dtype),
                        'original_mask': str(original_mask.dtype), 'adapted_mask': str(adapted_mask.dtype)})
                report.update({'arm': arm, 'qids': sanity_qids, 'queued_job_id': args.queued_job_id,
                    'scope': scientific_addendum()['zero_offset_parity_scope'],
                    'gate_mask_exact': torch.equal(original_mask, adapted_mask),
                    'gate_memory_exact': torch.equal(original, adapted) and original.dtype == adapted.dtype
                        and bool(torch.isfinite(original).all()) and bool(torch.isfinite(adapted).all()),
                    'execution_request_file_sha256': args.execution_request_sha256, 'plan_file_sha256': args.plan_sha256})
                enforce_zero_offset_audit(args.out / ('zero_offset_memory_audit_' + arm + '.json'), report)
        phase('zero_offset_U_memory_sanity_passed')
        selection_cases = [c for c in plan['evaluation_cases'] if plan['queries'][c['qid']]['role'] == 'selection' and c['identity_key'] == plan['queries'][c['qid']]['metric_key']]
        def raw_evaluate(arm, cases):
            values = defaultdict(list)
            with torch.no_grad():
                memories, masks, qids = [], [], plan['roles']['selection']
                for start in range(0, len(qids), 64):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        memory, mask = encoders[arm](**conditions(qids[start:start + 64]))
                    memories.append(memory)
                    masks.append(mask)
                memory, mask = torch.cat(memories), torch.cat(masks)
                index = {qid: i for i, qid in enumerate(qids)}
                ordered = sorted(cases, key=lambda c: (sequence(c)['active_predictions'], c['case_id']))
                for start in range(0, len(ordered), 64):
                    batch_cases = ordered[start:start + 64]
                    inputs, targets, lengths = assemble(batch_cases)
                    selected = torch.tensor([index[c['qid']] for c in batch_cases], device='cuda')
                    owners = torch.tensor([c['qid'] for c in batch_cases], device='cuda')
                    remaining = heavy[owners, None] - atoms[inputs].cumsum(1)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = decode(inputs, remaining, memory[selected], mask[selected])
                    sums = F.log_softmax(logits.float(), -1).gather(-1, targets[..., None]).squeeze(-1)
                    sums = torch.where(targets != vocab.pad, sums, 0).sum(-1).cpu().tolist()
                    for case, value, length in zip(batch_cases, sums, lengths, strict=True):
                        values[case['qid']].append(-value / length)
            if set(values) != set(plan['roles']['selection']) or any(len(v) != 4 for v in values.values()):
                raise ValueError('selection must measure every128identity K4')
            return statistics.mean(statistics.mean(v) for v in values.values())
        def token_loss(logits, targets):
            return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=vocab.pad)
        compiled_loss = torch.compile(token_loss, **OPTIONS)
        history, chosen, steps, gradient_audit = {}, {}, {}, {}
        optimizers, first_losses = {}, {}
        first_cases = [{'qid': qid, 'identity_key': plan['queries'][qid]['metric_key'], 'spelling_index': spelling}
            for qid, spelling in training_epoch(plan, 0)[:64]]
        inputs, targets, _ = assemble(first_cases)
        for arm, model in wrappers.items():
            model.train()
            optimizers[arm] = torch.optim.AdamW(model.connector.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
            optimizers[arm].zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = compiled[arm](inputs, token_atoms=atoms, **conditions([c['qid'] for c in first_cases]))
                loss = compiled_loss(logits, targets)
            if not bool(torch.isfinite(loss)):
                raise ValueError('nonfinite first training loss')
            loss.backward()
            parameters = {}
            for name, value in model.connector.named_parameters():
                gradient = value.grad
                parameters[name] = {'present': gradient is not None,
                    'finite': gradient is None or bool(torch.isfinite(gradient).all()),
                    'nonzero_count': 0 if gradient is None else int(torch.count_nonzero(gradient)),
                    'max_abs': 0.0 if gradient is None else float(gradient.abs().max())}
            gradient_audit[arm] = {'frozen_generator_gradients': sum(p.grad is not None or p.requires_grad for p in generator.parameters()),
                'connector_nonzero_finite': any(p['nonzero_count'] > 0 for p in parameters.values()) and all(p['finite'] for p in parameters.values()),
                'parameters': parameters}
            first_losses[arm] = loss.detach()
        validate_gradient_audit(gradient_audit)
        publish(args.out / 'first_step_gradient_audit.json', gradient_audit)
        if parameter_hashes(generator) != frozen_generator_before:
            raise ValueError('generator parameters changed during first backwards')
        phase('both_actual_first_backwards_admitted_before_optimizer_updates')
        for arm, model in wrappers.items():
            optimizer = optimizers[arm]
            losses, best_value, best_state, epoch_losses = [], math.inf, None, []
            steps[arm] = 0
            for epoch in range(12):
                model.train()
                epoch_cases = [{'qid': qid, 'identity_key': plan['queries'][qid]['metric_key'], 'spelling_index': spelling} for qid, spelling in training_epoch(plan, epoch)]
                running = []
                for start in range(0, 1024, 64):
                    cases = epoch_cases[start:start + 64]
                    inputs, targets, _ = assemble(cases)
                    if epoch == 0 and start == 0:
                        loss = first_losses[arm]
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            logits = compiled[arm](inputs, token_atoms=atoms, **conditions([c['qid'] for c in cases]))
                            loss = compiled_loss(logits, targets)
                        if not bool(torch.isfinite(loss)):
                            raise ValueError('nonfinite training loss')
                        loss.backward()
                    optimizer.step()
                    running.append(float(loss.detach()))
                    steps[arm] += 1
                model.eval()
                value = raw_evaluate(arm, selection_cases)
                losses.append(value)
                epoch_losses.append(statistics.mean(running))
                if value < best_value:
                    best_value, best_state = value, copy.deepcopy(model.connector.state_dict())
                phase('epoch_complete', arm=arm, epoch=epoch + 1, train_token_nll=epoch_losses[-1], selection_identity_K4_token_nll=value, steps=steps[arm])
            history[arm] = {'selection_identity_K4_token_nll': losses, 'training_batch_mean_token_nll': epoch_losses}
            chosen[arm] = best_epoch(losses)
            model.connector.load_state_dict(best_state)
            checkpoint = args.out / (arm + '_connector.pt')
            torch.save({'connector': best_state, 'selected_epoch': chosen[arm], 'plan_file_sha256': args.plan_sha256}, checkpoint)
            del optimizer, best_state
        if steps != {'direct': 192, 'pooled': 192}:
            raise ValueError('complete paired training exposure required')
        publish(args.out / 'selection.json', {'history': history, 'selected_epoch': chosen, 'steps': steps})
        scores = []
        telemetry_checked_active_predictions = 0
        pooled_genuine_memory = None
        pooled_genuine_mask = None
        cases = sorted(plan['evaluation_cases'], key=lambda c: (sequence(c)['active_predictions'], c['case_id']))
        held = [q['qid'] for q in plan['queries'] if q['role'] != 'train']
        with torch.no_grad():
            for view in VIEWS:
                memories, masks = [], []
                for start in range(0, len(held), 64):
                    qids = held[start:start + 64]
                    condition = conditions(qids, view.endswith('_swap'))
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        if view == 'U':
                            memory, mask = base_encode(embedding=condition['u'], heavy=condition['heavy'], hydrogen=condition['hydrogen'], mass=condition['mass'])
                        else:
                            memory, mask = encoders[view.split('_')[0]](**condition)
                    memories.append(memory)
                    masks.append(mask)
                memory, mask = torch.cat(memories), torch.cat(masks)
                if view == 'pooled_genuine':
                    pooled_genuine_memory, pooled_genuine_mask = memory, mask
                elif view == 'pooled_swap' and (not torch.equal(memory, pooled_genuine_memory) or not torch.equal(mask, pooled_genuine_mask)):
                    raise ValueError('pooled genuine/swapped memory invariance failed')
                memory_index = {qid: i for i, qid in enumerate(held)}
                for start in range(0, len(cases), 64):
                    batch_cases = cases[start:start + 64]
                    inputs, targets, lengths = assemble(batch_cases)
                    indices = torch.tensor([memory_index[c['qid']] for c in batch_cases], device='cuda')
                    qids = torch.tensor([c['qid'] for c in batch_cases], device='cuda')
                    remaining = heavy[qids, None] - atoms[inputs].cumsum(1)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = decode(inputs, remaining, memory[indices], mask[indices])
                    constrained = numerical.score_logits(torch, logits, inputs, targets, heavy[qids], atoms, lengths, vocab, constrain_logits)
                    raw = F.log_softmax(logits.float(), -1).gather(-1, targets[..., None]).squeeze(-1)
                    raw = torch.where(targets != vocab.pad, raw, 0).sum(-1).cpu().tolist()
                    for case, measured, unconstrained, length in zip(batch_cases, constrained, raw, lengths, strict=True):
                        numerical.validate_prefix_telemetry(measured['prefix_telemetry'], sequence(case)['target_token_ids'])
                        telemetry_checked_active_predictions += length
                        token_values = measured['token_log_probabilities'] + [None] * (sequence(case)['max_predictions'] - length)
                        total = helper.selected_log_probability(sequence(case), token_values)['sum_log_probability']
                        scores.append({**case, 'view': view, 'sum_log_probability': total,
                            'token_log_probabilities': token_values,
                            'raw_sum_log_probability': unconstrained, 'active_predictions': length})
                phase('complete_held_view', view=view, scored_strings=len(cases))
        if telemetry_checked_active_predictions != plan['coverage']['held_full_active_predictions']:
            raise ValueError('complete active-prefix telemetry validation required')
        validate_scores(plan, scores, helper, expand)
        result = readout(plan, scores, expand)
        result['selection_route_comparison'] = selection_route_diagnostics(result, history, chosen)
        # Source hash replay only: the CPU planner's no-neural-import invariant must
        # never be weakened by calling its gather path after neural execution.
        planner.verify_sources(root, plan['sources'])
        for ref in request['sources'].values():
            checked(root, ref)
        verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
        if (sha(args.execution_request) != args.execution_request_sha256 or sha(args.plan) != args.plan_sha256
                or sha(args.authorization_file) != authority_sha256
                or sha(Path(__file__)) != request['sources']['runtime']['sha256']):
            raise ValueError('authority, request, or plan changed during execution')
        frozen_generator_after = parameter_hashes(generator)
        if frozen_generator_before != frozen_generator_after:
            raise ValueError('frozen generator parameters changed')
        receipt = {'revised_protocol': revised_protocol(),
            'policy_witness': policy_witness, 'precision_admission': precision_admission,
            'initial_connector_parameter_audit_sha256': sha(args.out / 'initial_connector_parameter_audit.json'),
            'frozen_generator_parameter_audit': {'before': frozen_generator_before, 'after': frozen_generator_after},
            'first_step_gradient_audit_sha256': sha(args.out / 'first_step_gradient_audit.json'),
            'zero_offset_memory_audit_sha256': {arm: sha(args.out / ('zero_offset_memory_audit_' + arm + '.json')) for arm in wrappers},
            'status': 'complete', 'queued_job_id': args.queued_job_id,
            'execution_request_file_sha256': args.execution_request_sha256, 'plan_file_sha256': args.plan_sha256,
            'authorization_file_sha256': authority_sha256,
            'authorization_source': {'path': str(args.authorization_file.resolve()), 'sha256': authority_sha256},
            'source_bindings': request['sources'],
            'checkpoint_bindings': {k: plan['sources'][k] for k in ('inverse_checkpoint', 'generator_checkpoint')},
            'runtime_inventory_sha256': digest(parent['sources']['model']['runtime_sources']),
            'feature_audit_sha256': sha(args.out / 'feature_audit.json'), 'scores_sha256': digest(scores),
            'selected_epoch': chosen, 'steps': steps, 'gradient_audit': gradient_audit,
            'selected_connector_sha256': {arm: sha(args.out / (arm + '_connector.pt')) for arm in wrappers},
            'coverage': plan['coverage'], 'environment': parent['environment'],
            'device': {'name': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()), 'cuda': torch.version.cuda},
            'telemetry_checked_active_predictions': telemetry_checked_active_predictions,
            'prefix_telemetry': 'validated per batch and discarded; no rank claims', 'precision': 'native CUDA BF16; constrained FP32 log_softmax',
            'compilation': OPTIONS, 'inverse_compilation': {**OPTIONS, 'dynamic': False},
            'fallback': 'forbidden', 'zero_offset_U_memory_exact': True,
            'zero_offset_parity_scope': scientific_addendum()['zero_offset_parity_scope'],
            'scientific_addendum': scientific_addendum(),
            'budget': request['budget'], 'elapsed_seconds': time.monotonic() - started,
            'full_factorized_cached_numerical_parity': 'UNPROVEN'}
        publish(args.out / 'scored_bundle.json', {'scores': scores, 'receipt': receipt, 'readout': result,
            'selection': {'history': history, 'selected_epoch': chosen, 'steps': steps}, 'authority': authority})
        publish(args.out / 'readout.json', result)
        phase('complete', primary_gate=result['prospective_primary_gate'])
        return receipt

def audit(args):
    """Pure CPU replay of complete score arithmetic and bound execution receipts."""
    require_fresh_interpreter()
    root = args.source_root.resolve()
    if sha(args.execution_request) != args.execution_request_sha256 or sha(args.plan) != args.plan_sha256:
        raise ValueError('execution request or plan file SHA differs')
    request, plan = read(args.execution_request), read(args.plan)
    checked(root, request['plan'])
    for ref in request['sources'].values():
        checked(root, ref)
    parent = read(checked(root, request['parent_request']))
    planner = load(root, request['sources']['planner'], '_connector_audit_planner')
    planner.verify_sources(root, plan['sources'])
    # Structural protocol validation plus source hashes; exact original-data plan
    # reconstruction was the mandatory pre-neural lease admission.
    inspected = {q['metric_key'] for q in parent['queries']}
    planner.validate_plan(plan, set(), set(), inspected)
    bundle = read(args.out / 'scored_bundle.json')
    scores, receipt, selection, authority = [bundle[k] for k in ('scores', 'receipt', 'selection', 'authority')]
    required = {'status': 'complete', 'execution_request_file_sha256': args.execution_request_sha256,
        'plan_file_sha256': args.plan_sha256, 'source_bindings': request['sources'],
        'checkpoint_bindings': {k: plan['sources'][k] for k in ('inverse_checkpoint', 'generator_checkpoint')},
        'scores_sha256': digest(scores), 'coverage': plan['coverage'], 'environment': parent['environment'],
        'telemetry_checked_active_predictions': plan['coverage']['held_full_active_predictions'], 'steps': {'direct': 192, 'pooled': 192},
        'budget': request['budget'], 'compilation': OPTIONS, 'fallback': 'forbidden',
        'precision': 'native CUDA BF16; constrained FP32 log_softmax', 'zero_offset_U_memory_exact': True}
    validate_neural_receipt(receipt, parent)
    if request.get('scientific_addendum') != scientific_addendum():
        raise ValueError('prospective scientific addendum differs')
    if any(receipt.get(k) != v for k, v in required.items()):
        raise ValueError('receipt source, complete grid, precision, or execution accounting differs')
    if (sha(checked(root, receipt['authorization_source'])) != receipt['authorization_file_sha256']
            or read(root / receipt['authorization_source']['path']) != authority):
        raise ValueError('original authority file changed')
    validate_policy_lineage(root, request)
    if request.get('revised_protocol') != revised_protocol() or request['budget'] != revised_protocol()['budget']:
        raise ValueError('frozen finite budget differs')
    job = receipt['queued_job_id']
    if type(job) is not int or job <= 0 or job in CONSUMED_JOBS:
        raise ValueError('actual new job receipt required')
    if args.queued_job_id is not None and job != args.queued_job_id:
        raise ValueError('receipt job differs from actual queued job')
    if not 0 < receipt['elapsed_seconds'] < 900:
        raise ValueError('original finite wall cap exceeded')
    required_authority = {'execution_request_file_sha256': args.execution_request_sha256,
        'plan_file_sha256': args.plan_sha256, 'consumer_sha256': request['sources']['runtime']['sha256'],
        'queued_job_id': job, 'total_wall_cap_seconds': 900, 'external_group_guard_seconds': 890,
        'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0, 'execution_authorized': True,
        'group_guard_admitted': True}
    if any(authority.get(k) != v or type(authority.get(k)) is not type(v) for k, v in required_authority.items()):
        raise ValueError('bundled exact execution authority differs')
    if selection['steps'] != receipt['steps'] or selection['selected_epoch'] != receipt['selected_epoch']:
        raise ValueError('selector complete training steps or epoch differs')
    for arm in ('direct', 'pooled'):
        values = selection['history'][arm]['selection_identity_K4_token_nll']
        training = selection['history'][arm]['training_batch_mean_token_nll']
        if (best_epoch(values) != receipt['selected_epoch'][arm] or len(training) != 12
                or any(not math.isfinite(v) or v < 0 for v in training)):
            raise ValueError('all12epochs earliest selector arithmetic differs')
        if sha(args.out / (arm + '_connector.pt')) != receipt['selected_connector_sha256'][arm]:
            raise ValueError('selected connector bytes changed')
    if sha(args.out / 'feature_audit.json') != receipt['feature_audit_sha256']:
        raise ValueError('exported feature audit bytes changed')
    if (read(args.out / 'first_step_gradient_audit.json') != receipt['gradient_audit']
            or sha(args.out / 'first_step_gradient_audit.json') != receipt['first_step_gradient_audit_sha256']):
        raise ValueError('durable first backward audit differs')
    initial_path = args.out / 'initial_connector_parameter_audit.json'
    precision_bundle = read(checked(root, request['sources']['precision_bundle']))
    archived_parameters = checked(root, request['sources']['precision_bundle']).parent / 'parameter_audit.json'
    if sha(initial_path) != receipt['initial_connector_parameter_audit_sha256'] or sha(archived_parameters) != precision_bundle['receipt']['parameter_audit_sha256']:
        raise ValueError('initial parameter audit bytes changed')
    precision_module = load(root, request['sources']['precision_consumer'], '_replay_precision_parameters')
    precision_module.validate_parameter_identity(read(initial_path), read(archived_parameters))
    validate_policy_witness(receipt['policy_witness'])
    for arm in ('direct', 'pooled'):
        audit_path = args.out / ('zero_offset_memory_audit_' + arm + '.json')
        if sha(audit_path) != receipt['zero_offset_memory_audit_sha256'][arm]:
            raise ValueError('zero-offset admission artifact bytes changed')
        validate_memory_audit(read(audit_path), arm, plan, job, args.execution_request_sha256, args.plan_sha256)
    if read(args.out / 'frozen_generator_before.json') != receipt['frozen_generator_parameter_audit']['before']:
        raise ValueError('durable initial generator parameters differ')
    if receipt['precision_admission'] != {'queued_job_id': 14179, 'bundle_sha256': request['sources']['precision_bundle']['sha256']}:
        raise ValueError('precision admission receipt differs')
    if read(args.out / 'active_generator_policy.json') != receipt['policy_witness'] or receipt['policy_witness']['active']['emulate_precision_casts'] is not True:
        raise ValueError('active generator policy audit differs')
    exports = read(args.out / 'feature_audit.json')
    validate_export_audit(exports, read(checked(root, request['sources']['original_inverse_feature_audit'])))
    if (len(exports) != 22 or [r['start_qid'] for r in exports] != list(range(0, 1408, 64))
            or any(r['queries'] != 64 or set(r['feature_bytes_sha256']) != {'u', 'raw_condition', 'peak_states', 'peak_mask'}
                   or any(len(v) != 64 for v in r['feature_bytes_sha256'].values()) for r in exports)):
        raise ValueError('full22batch inverse feature export required')
    helper = load(root, parent['sources']['likelihood_helper'], '_connector_audit_helper')
    expand = sequence_expander(planner, parent['vocabulary'], helper)
    validate_scores(plan, scores, helper, expand)
    replay = readout(plan, scores, expand)
    replay['selection_route_comparison'] = selection_route_diagnostics(replay, selection['history'], selection['selected_epoch'])
    if replay != bundle['readout']:
        raise ValueError('pure CPU readout differs from complete scored bundle')
    require_fresh_interpreter()
    result = {'status': 'CPU_bundle_audit_passed', 'queued_job_id': job,
        'bundle_sha256': sha(args.out / 'scored_bundle.json'), 'scores': len(scores), 'model_calls': 0}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--qualify-only', action='store_true')
    for name in ('source-root', 'plan', 'execution-request', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('plan-sha256', 'execution-request-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--authorization-file', type=Path)
    parser.add_argument('--queued-job-id', type=int)
    parser.add_argument('--execution-authorized', action='store_true')
    args = parser.parse_args()
    if args.audit_only:
        audit(args)
    else:
        if args.authorization_file is None:
            parser.error('--authorization-file required for execution')
        if args.qualify_only:
            preflight(args)
            print(json.dumps({'status': 'CPU_policy_study_preflight_passed', 'model_calls': 0}), flush=True)
        else:
            execute(args)


if __name__ == '__main__':
    main()
