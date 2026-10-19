#!/usr/bin/env python3
"""Source-bound wrong-structure condition diagnostic; CPU preparation imports no neural code."""
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

PARENT = 'data/tmp/serialization_oracle_readiness_20261017_v1/request.json'
BUNDLE = 'data/tmp/serialization_oracle_execution_20261019_v1/scores/scored_bundle.json'
ORACLE = 'data/tmp/serialization_oracle_readiness_20261017_v1/source/serialization_oracle_panel.py'
INVERSE = 'runs/inverse/v3_frag/best.pt'
OPTIONS = {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'}
SCHEMA = 'condition-specificity-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def binding(root, path):
    return {'path': str(Path(path).resolve().relative_to(root)), 'sha256': sha(path)}


def load(root, ref, name):
    path = root / ref['path']
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != ref['sha256']:
        raise ValueError('changed frozen source: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def protocol():
    return {'schema': SCHEMA, 'execution_authorized': False,
        'selection': 'Each query: canonical graph of lexicographically minimum wrong metric key; no score selection; fixed D across every original string.',
        'reuse': 'Original C/U immutable token scores, never rescored; unchanged 24 queries,236 identities,944 strings.',
        'estimand': '[C truth-C selected-decoy]-[D truth-D selected-decoy] using equal-four first-EOS constrained sum-LL logmeanexp; C-D truth margins versus all original wrong identities separately.',
        'prediction': {'directional_contrast_ge2_all24': 18, 'directional_contrast_ge2_misses7': 4, 'gate': 'BOTH'},
        'primary_interpretable_prediction': {'joint_qualifying_misses7': 4,
            'joint_definition': 'SAME query has C-Dtruthmargin>=2 AND C-Dtruthsupport>0 AND D-Cselecteddecoysupport>0'},
        'falsifier': 'Primary interpretable forecast fails if fewer than4misses jointly satisfy its margin and both reciprocal conditions; original subjective pair-contrast forecast fails if either directional-count gate fails. Report each separately; no general claim about spectra adequacy.',
        'reciprocal': 'Report C-D truth support and D-C selected-decoy support separately with positive and >=2 counts; the prospective primary forecast requires reciprocal positivity AND margin>=2 jointly on >=4/7 same misses.',
        'scope': 'One selected wrong graph per query is not all wrong conditions. Privileged inputs, inspected development panel, incomplete rivals and four legal spellings; not deployable inference, identity mass, MRR or population inference.',
        'numeric': 'Native CUDA BF16 compiled inverse molecules and factorized generator; FP32 constrained log-softmax; full/factorized/cached parity INDETERMINATE. Regenerated C never replaces original C.',
        'vector_admission': {'dimension': 512, 'unit_norm_atol': 0.01,
            'true_regeneration_cosine_min': 0.9999, 'true_regeneration_maxabs_max': 0.002,
            'true_regeneration': 'Report cosine,maxabs,RMS,norm differences; cosine below0.9999 OR maxabs above0.002 stops before decoder: numerical provenance indeterminate, original budget consumed. Never substitute original C. This gross numerical admission is not full parity or a decoder error bound.'},
        'compute': {'total_wall_cap_seconds': 240, 'external_group_guard_seconds': 230, 'kill_grace_seconds': 5,
            'priority': 0, 'max_attempts': 1, 'max_parallel_runs': 1, 'forecast_seconds': [80, 160],
            'forecast_basis': 'Inferential from14081 plus one production-shaped inverse batch; unmeasured compilation cost.',
            'inverse_graphs': 48, 'inverse_geometry': 'Production padded4097 molecule slots;1024 graph token rows of136;1310720 fingerprint-entry slots per tower view, not a tiny48-row tensor.', 'D_memories': 24, 'encoder_batches64': 1, 'decoder_batches64': 15,
            'limits': 'One full panel; startup/failures charged; no retry, cap reset, downsize, CPU/eager/precision fallback, training, sampling or queue/hold changes.'}}


def select_decoys(parent):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    selected = []
    for query in parent['queries']:
        identities = query['identities']
        keys = [i['metric_key'] for i in identities]
        if len(set(keys)) != len(keys) or identities[0]['role'] != 'truth':
            raise ValueError('unique identities and leading truth required')
        wrong = [i for i in identities if i['role'] == 'wrong']
        if not wrong:
            raise ValueError('wrong identity required')
        decoy = min(wrong, key=lambda identity: identity['metric_key'])
        mol = Chem.MolFromSmiles(decoy['canonical'])
        if mol is None:
            raise ValueError('invalid decoy graph')
        canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
        key = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))[:14]
        if (canonical != decoy['canonical'] or key != decoy['metric_key'] or key == query['metric_key']
                or CalcMolFormula(mol) != query['formula']):
            raise ValueError('decoy graph/fullformula/metric binding differs')
        selected.append({'qid': query['qid'], 'metric_key': key, 'canonical': canonical,
                         'formula': query['formula']})
    return selected


def derive(parent, sources, truth_graphs):
    """D recipe hashes are fixed before neural vectors exist; no oracle D validation."""
    selected = select_decoys(parent)
    queries = copy.deepcopy(parent['queries'])
    cases = []
    for query, decoy in zip(queries, selected, strict=True):
        recipe = {'selection': decoy, 'inverse': sources['inverse'],
                  'preparer': sources['preparer'], 'runtime_sources_sha256': parent['sources']['model']['runtime_sources_sha256']}
        query['conditions'] = {'D': {'sha256': digest(recipe), 'recipe': recipe}}
        for seq in query['sequences']:
            case = {'qid': query['qid'], 'metric_key': query['metric_key'], 'formula': query['formula'],
                'arm': 'D', 'context': 'empty', 'sequence_id': seq['sequence_id'],
                'tokens_sha256': seq['sequence']['tokens_sha256'],
                'condition_sha256': digest(recipe), 'context_sha256': query['contexts']['empty']['sha256']}
            cases.append({**case, 'case_id': digest(case)})
    request = {'schema': SCHEMA, 'future_model_execution_authorized': False, 'sources': sources,
        'protocol': protocol(), 'queries': queries, 'decoys': selected, 'truth_graphs': truth_graphs,
        'cases': cases, 'environment': parent['environment'], 'vocabulary': parent['vocabulary'],
        'max_len': parent['max_len'], 'coverage': {'queries': len(queries), 'cases': len(cases),
            'active_predictions': sum(s['sequence']['active_predictions'] for q in queries for s in q['sequences'])}}
    request['request_sha256'] = digest(request)
    return request


def parent_context(root, sources):
    for ref in sources.values():
        if sha(root / ref['path']) != ref['sha256']:
            raise ValueError('changed bound input: ' + ref['path'])
    oracle = load(root, sources['oracle'], '_specificity_parent')
    parent, numerical, helper, contract, _ = oracle.preflight(root, root / sources['parent']['path'], sources['parent']['sha256'])
    bundle = read(root / sources['bundle']['path'])
    if bundle['execution_receipt']['queued_job_id'] != 14081:
        raise ValueError('exact completed14081 parent scores required')
    result = contract.readout(parent, bundle['payload'], bundle['execution_receipt'], helper)
    if result != bundle['readout']:
        raise ValueError('original C/U score replay differs')
    if sources['preparer'] != {'path': str(Path(parent['sources']['model']['runtime_root']) / 'src/casmi/denovo/prepare.py'),
                              'sha256': parent['sources']['model']['runtime_sources']['src/casmi/denovo/prepare.py']}:
        raise ValueError('same frozen runtime preparer required')
    if sources['inverse']['sha256'] != parent['sources']['freshly_verified'][INVERSE]:
        raise ValueError('same original C inverse checkpoint required')
    return parent, bundle, numerical, helper, contract


def truth_graphs(root, parent):
    import polars as pl
    from rdkit import Chem
    table = pl.read_parquet(root / 'data/splits/queries.parquet')
    result = []
    for q in parent['queries']:
        spelling = table.row(q['source_qid'], named=True)['smiles']
        mol = Chem.MolFromSmiles(spelling)
        Chem.RemoveStereochemistry(mol)
        if Chem.MolToSmiles(mol, isomericSmiles=False) != q['identities'][0]['canonical']:
            raise ValueError('original true graph differs')
        result.append(spelling)
    return result


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def prepare(root, out):
    if out.exists():
        raise ValueError('fresh packet required')
    out.mkdir(parents=True)
    source = out / 'source'
    source.mkdir()
    consumer = source / Path(__file__).name
    consumer.write_bytes(Path(__file__).read_bytes())
    parent = read(root / PARENT)
    runtime = root / parent['sources']['model']['runtime_root']
    sources = {name: binding(root, path) for name, path in {
        'parent': root / PARENT, 'bundle': root / BUNDLE, 'oracle': root / ORACLE,
        'inverse': root / INVERSE, 'preparer': runtime / 'src/casmi/denovo/prepare.py',
        'consumer': consumer}.items()}
    parent, _, _, _, _ = parent_context(root, sources)
    request = derive(parent, sources, truth_graphs(root, parent))
    write(out / 'request.json', request)
    print(json.dumps({'request_file_sha256': sha(out / 'request.json'), 'coverage': request['coverage'],
                      'execution_authorized': False}))


def preflight(root, path, expected):
    if sha(path) != expected:
        raise ValueError('exact reviewed request SHA required')
    request = read(path)
    parent, bundle, numerical, helper, contract = parent_context(root, request['sources'])
    rebuilt = derive(parent, request['sources'], truth_graphs(root, parent))
    if rebuilt != request:
        raise ValueError('request differs from source-bound full D reconstruction')
    if request['coverage'] != {'queries': 24, 'cases': 944, 'active_predictions': 49462}:
        raise ValueError('full944 score panel required')
    if any(n in sys.modules for n in ('torch', 'tensorflow', 'jax')):
        raise ValueError('pure CPU fresh interpreter required')
    return request, parent, bundle, numerical, helper, contract


def vector_diagnostics(request, parent, vectors):
    import numpy as np
    array = np.asarray(vectors, dtype=np.float32)
    if array.shape != (48, 512) or not np.isfinite(array).all():
        raise ValueError('48 finite512 inverse vectors required')
    norms = np.linalg.norm(array, axis=1)
    if not np.all(np.abs(norms - 1) <= protocol()['vector_admission']['unit_norm_atol']):
        raise ValueError('inverse vectors must be unit normalized')
    rows = []
    for i, q in enumerate(parent['queries']):
        u = np.asarray(q['conditions']['U']['values'], dtype=np.float32)
        c = np.asarray(q['conditions']['C']['values'], dtype=np.float32)
        d, regenerated = array[i], array[i + 24]
        def cosine(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        rows.append({'qid': q['qid'], 'D_recipe_sha256': request['queries'][i]['conditions']['D']['sha256'],
            'D_values': d.tolist(), 'regenerated_C_values': regenerated.tolist(),
            'D_value_bytes_sha256': hashlib.sha256(np.asarray(d, dtype='<f4').tobytes()).hexdigest(),
            'regenerated_C_value_bytes_sha256': hashlib.sha256(np.asarray(regenerated, dtype='<f4').tobytes()).hexdigest(),
            'cos_U_C': cosine(u, c), 'cos_U_D': cosine(u, d), 'cos_C_D': cosine(c, d),
            'regenerated_C_cos_original': cosine(c, regenerated),
            'regenerated_C_maxabs': float(np.max(np.abs(c - regenerated))),
            'regenerated_C_rms': float(np.sqrt(np.mean((c - regenerated) ** 2))),
            'original_C_norm': float(np.linalg.norm(c)), 'D_norm': float(norms[i]),
            'regenerated_C_norm': float(norms[i + 24])})
    if any(r['regenerated_C_cos_original'] < 0.9999 or r['regenerated_C_maxabs'] > 0.002 for r in rows):
        diagnostics = [{k: v for k, v in r.items() if not k.endswith('_values')} for r in rows]
        raise ValueError('regenerated true-vector cosine below0.9999 or maxabs above0.002; stop before decoder, numerical provenance indeterminate: ' + json.dumps(diagnostics))
    return rows


def validate_scores(request, scores, receipt, helper, parent):
    expected = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'parent_bundle_sha256': request['sources']['bundle']['sha256'],
        'executor_sources': request['sources'], 'scores_sha256': digest(scores),
        'precision': 'native CUDA BF16; constrained FP32 log_softmax', 'compilation': OPTIONS,
        'scoring_implementation': 'factorized_teacher_forced', 'fallback': 'forbidden',
        'checkpoint_sha256': parent['sources']['model']['checkpoint']['sha256'],
        'runtime_sources_sha256': parent['sources']['model']['runtime_sources_sha256'],
        'inverse_checkpoint_sha256': request['sources']['inverse']['sha256'], 'unique_memories': 24,
        'environment': parent['environment']}
    if any(receipt.get(k) != value for k, value in expected.items()):
        raise ValueError('complete source-bound D execution receipt required')
    if type(receipt.get('queued_job_id')) is not int or receipt['queued_job_id'] <= 0 or receipt['queued_job_id'] in (13934, 14081):
        raise ValueError('fresh positive actual job ID required')
    vectors = receipt.get('vectors', [])
    if len(vectors) != 24 or [v['qid'] for v in vectors] != [q['qid'] for q in request['queries']]:
        raise ValueError('exact query/vector ownership required')
    array = [v['D_values'] for v in vectors] + [v['regenerated_C_values'] for v in vectors]
    if vector_diagnostics(request, parent, array) != vectors:
        raise ValueError('vector witnesses/diagnostics differ')
    if len(scores) != len(request['cases']) or len({s['case_id'] for s in scores}) != len(scores):
        raise ValueError('complete unique D score grid required')
    by_id = {s['case_id']: s for s in scores}
    seqs = {(q['qid'], s['sequence_id']): s['sequence'] for q in request['queries'] for s in q['sequences']}
    results = {}
    for case in request['cases']:
        row = by_id.get(case['case_id'])
        if row is None or any(row.get(k) != v for k, v in case.items()):
            raise ValueError('D score condition/query/sequence binding differs')
        results[case['qid'], case['sequence_id']] = helper.selected_log_probability(
            seqs[case['qid'], case['sequence_id']], row['token_log_probabilities'])['sum_log_probability']
    return results


def readout(request, parent, original, scores, receipt, helper, contract):
    d_scores = validate_scores(request, scores, receipt, helper, parent)
    old_scores = contract.validate_payload(parent, original['payload'], original['execution_receipt'], helper)
    old = {(c['qid'], c['arm'], c['sequence_id']): old_scores[c['case_id']]['sum_log_probability'] for c in parent['cases']}
    rows = []
    for q, decoy, vector in zip(request['queries'], request['decoys'], receipt['vectors'], strict=True):
        arrays = {arm: [[(d_scores[q['qid'], s['sequence_id']] if arm == 'D' else old[q['qid'], arm, s['sequence_id']])
                        for s in identity['sequences']] for identity in q['identities']] for arm in ('U', 'C', 'D')}
        supports = {a: [contract.logmeanexp(v) for v in values] for a, values in arrays.items()}
        cells = {a: contract.identity_cell(values) for a, values in arrays.items()}
        for arm in ('U', 'C', 'D'):
            for field in ('canonical_wrong_winner', 'finite_wrong_winner'):
                cells[arm][field + '_keys'] = [q['identities'][i]['metric_key'] for i in cells[arm][field + '_indices']]
        j = next(i for i, identity in enumerate(q['identities']) if identity['metric_key'] == decoy['metric_key'])
        truth = supports['C'][0] - supports['D'][0]
        wrong = supports['D'][j] - supports['C'][j]
        pair = truth + wrong
        rows.append({k: q[k] for k in ('qid', 'metric_key', 'pool', 'previously_unreached')} |
            {'selected_decoy': decoy, 'cells': cells, 'identity_supports': {a: dict(zip(
                [i['metric_key'] for i in q['identities']], values, strict=True)) for a, values in supports.items()},
             'C_minus_D_truth_support_nats': truth, 'D_minus_C_selected_decoy_support_nats': wrong,
             'directional_contrast_nats': pair, 'directional_contrast_ge2': pair >= 2.,
             'directional_contrast_distance_to2_nats': pair - 2.,
             'C_minus_D_truth_margin_distance_to2_nats': cells['C']['margin_nats'] - cells['D']['margin_nats'] - 2.,
             'D_selected_decoy_margin_vs_all_other_identities_nats': supports['D'][j] - max(value for index, value in enumerate(supports['D']) if index != j),
             'C_selected_decoy_margin_vs_all_other_identities_nats': supports['C'][j] - max(value for index, value in enumerate(supports['C']) if index != j),
             'reciprocal_positive': truth > 0 and wrong > 0,
             'primary_joint_qualifying': primary_joint(cells['C']['margin_nats'] - cells['D']['margin_nats'], truth, wrong),
             'C_minus_D_truth_margin_nats': cells['C']['margin_nats'] - cells['D']['margin_nats'],
             'C_minus_D_wrong_max_support_nats': cells['C']['max_wrong_logmeanexp_nats'] - cells['D']['max_wrong_logmeanexp_nats'],
             'vector_diagnostics': {k: v for k, v in vector.items() if not k.endswith('_values')}})
    groups = {'all24': rows, 'misses7': [r for r in rows if r['previously_unreached']],
              'np': [r for r in rows if r['pool'] == 'np'], 'pub': [r for r in rows if r['pool'] == 'pub'],
              'np_misses': [r for r in rows if r['pool'] == 'np' and r['previously_unreached']],
              'pub_misses': [r for r in rows if r['pool'] == 'pub' and r['previously_unreached']]}
    summary = {}
    for name, group in groups.items():
        fields = ('directional_contrast_nats', 'C_minus_D_truth_support_nats', 'D_minus_C_selected_decoy_support_nats',
                  'C_minus_D_truth_margin_nats', 'C_minus_D_wrong_max_support_nats',
                  'D_selected_decoy_margin_vs_all_other_identities_nats')
        summary[name] = {'n': len(group), 'directional_contrast_ge2_count': sum(r['directional_contrast_ge2'] for r in group),
            'reciprocal_positive_count': sum(r['reciprocal_positive'] for r in group),
            'primary_joint_qualifying_count': sum(r['primary_joint_qualifying'] for r in group)}
        for field in fields:
            values = [r[field] for r in group]
            summary[name][field] = {'mean': statistics.mean(values), 'median': statistics.median(values),
                'range': [min(values), max(values)], 'positive_count': sum(v > 0 for v in values),
                'ge2_count': sum(v >= 2 for v in values)}
    return {'status': 'complete_condition_specificity_diagnostic', 'request_sha256': request['request_sha256'],
        'queries': rows, 'summary': summary, 'forecast_both_gates_pass':
        summary['all24']['directional_contrast_ge2_count'] >= 18 and summary['misses7']['directional_contrast_ge2_count'] >= 4,
        'primary_interpretable_forecast_both_gates_pass':
        summary['misses7']['primary_joint_qualifying_count'] >= 4,
        'scope': protocol()['scope'], 'numerical_parity': 'INDETERMINATE',
        'execution_evidence_scope': 'Source-bound receipt checks cannot independently prove neural execution.'}


def primary_joint(truth_margin_difference, truth_support_difference, decoy_support_difference):
    return truth_margin_difference >= 2. and truth_support_difference > 0 and decoy_support_difference > 0


def authorize(args):
    if not args.execution_authorized or not args.authorization_file or type(args.queued_job_id) is not int or args.queued_job_id <= 0:
        raise ValueError('separate explicit execution authority and actual positive job ID required')
    authority = read(args.authorization_file)
    expected = {'scope': SCHEMA, 'authorized': True, 'request_file_sha256': args.request_sha256,
        'consumer_sha256': sha(Path(__file__)), 'job_id': args.queued_job_id,
        'total_wall_cap_seconds': 240, 'external_group_guard_seconds': 230, 'kill_grace_seconds': 5,
        'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0, 'external_group_guard_admitted': True}
    if any(authority.get(k) != v for k, v in expected.items()) or args.queued_job_id in (13934, 14081):
        raise ValueError('fresh source-bound240s one-attempt authority required')


def execute(args):
    authorize(args)
    request, parent, original, numerical, helper, contract = preflight(args.source_root, args.request, args.request_sha256)
    if args.out.exists() or sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('fresh output and exact frozen executor required')
    runtime = args.source_root / parent['sources']['model']['runtime_root']
    protected = [runtime, args.request.resolve().parent, (args.source_root / PARENT).parent,
                 (args.source_root / BUNDLE).parent]
    if any(args.out.resolve().is_relative_to(p) for p in protected):
        raise ValueError('output must preserve all original packets')
    if any(n == 'casmi' or n.startswith('casmi.') for n in sys.modules):
        raise ValueError('fresh frozen runtime interpreter required')
    sys.path.insert(0, str(runtime / 'src'))
    import numpy as np
    import polars as pl
    import torch

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.prepare import molecules
    from casmi.denovo.sample import constrain_logits
    from casmi.inverse.score import load_inverse

    started = time.monotonic()
    initialize_cuda()
    torch._dynamo.config.suppress_errors = False
    verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
    print(json.dumps({'phase': 'inverse_start', 'elapsed_seconds': time.monotonic() - started}), flush=True)
    inverse, _ = load_inverse(args.source_root / request['sources']['inverse']['path'], 'cuda')
    vectors = molecules(inverse, pl.Series([d['canonical'] for d in request['decoys']] + request['truth_graphs']))
    vector_report = vector_diagnostics(request, parent, vectors)
    print(json.dumps({'phase': 'inverse_complete', 'elapsed_seconds': time.monotonic() - started,
        'graphs': len(vectors), 'min_regenerated_C_cosine': min(v['regenerated_C_cos_original'] for v in vector_report),
        'max_regenerated_C_maxabs': max(v['regenerated_C_maxabs'] for v in vector_report)}), flush=True)
    del inverse
    gc.collect()
    torch.cuda.empty_cache()
    model, vocab, _ = load_generator(args.source_root / parent['sources']['model']['checkpoint']['path'],
                                    (args.source_root / request['vocabulary']['source']['path']).parent)
    lineage_parent = read(args.source_root / parent['sources']['parent_request']['path'])
    cfg = numerical.validate_lineage(args.source_root, lineage_parent, helper)
    if vars(model.config) != cfg or list(vocab.tokens) != request['vocabulary']['tokens'] or vocab.atoms().tolist() != request['vocabulary']['atoms']:
        raise ValueError('loaded generator config/vocabulary differs')
    encode, decode = torch.compile(model.encode, **OPTIONS), torch.compile(model.decode, **OPTIONS)
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    queries = copy.deepcopy({q['qid']: q for q in request['queries']})
    for q, vector in zip(queries.values(), vectors[:24], strict=True):
        q['conditions']['D']['values'] = np.asarray(vector, dtype=np.float32).tolist()
    def formula_features(formula):
        counts = parse_formula(formula)
        return counts.get('H', 0), formula_mass(counts)
    def assemble(cases):
        return numerical.assemble_batch(torch, cases, queries, vocab, 'cuda', formula_features)
    def encoding(condition):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return encode(**condition)
    def forward(inputs, condition, cases):
        memory, mask = numerical.gather_memories(torch, cases, memories)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return decode(inputs, condition['heavy'][:, None] - atoms[inputs].cumsum(1), memory, mask)
    def scoring(logits, inputs, targets, heavy, lengths):
        return numerical.score_logits(torch, logits, inputs, targets, heavy, atoms, lengths, vocab, constrain_logits)
    with torch.inference_mode():
        memories, enc_times = numerical.encode_memories(numerical.plan_memory_batches(request, 64), assemble, encoding)
        scores, times = numerical.score_batches(request, numerical.plan_batches(request, 64), assemble, forward, scoring)
    print(json.dumps({'phase': 'generator_complete', 'cases': len(scores),
        'elapsed_seconds': time.monotonic() - started}), flush=True)
    # Reconstruct original bindings after execution without admitting neural imports in CPU preflight.
    rebound, _, _, _, _ = parent_context_after_execution(args.source_root, request)
    if rebound != parent or sha(args.request) != args.request_sha256 or sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('source/request/executor changed during execution')
    verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
    receipt = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'parent_bundle_sha256': request['sources']['bundle']['sha256'], 'executor_sources': request['sources'],
        'scores_sha256': digest(scores), 'precision': 'native CUDA BF16; constrained FP32 log_softmax',
        'compilation': OPTIONS, 'scoring_implementation': 'factorized_teacher_forced', 'fallback': 'forbidden',
        'checkpoint_sha256': parent['sources']['model']['checkpoint']['sha256'],
        'runtime_sources_sha256': parent['sources']['model']['runtime_sources_sha256'],
        'inverse_checkpoint_sha256': request['sources']['inverse']['sha256'], 'unique_memories': len(memories),
        'environment': parent['environment'],
        'queued_job_id': args.queued_job_id, 'vectors': vector_report, 'encoder_batches': enc_times,
        'batches': times, 'elapsed_scoring_seconds': time.monotonic() - started}
    result = readout(request, parent, original, scores, receipt, helper, contract)
    args.out.mkdir(parents=True, exist_ok=False)
    numerical.publish(args.out / 'scored_bundle.json', {'scores': scores, 'execution_receipt': receipt, 'readout': result})
    print(json.dumps({'status': result['status'], 'forecast_both_gates_pass': result['forecast_both_gates_pass']}))


def parent_context_after_execution(root, request):
    """Recheck every original source without invoking fresh-interpreter preflight."""
    sources = request['sources']
    for ref in sources.values():
        if sha(root / ref['path']) != ref['sha256']:
            raise ValueError('bound source changed during execution')
    oracle = load(root, sources['oracle'], '_specificity_post')
    parent = read(root / sources['parent']['path'])
    numerical, helper, contract = oracle.dependencies(root, parent['sources'])
    _, queries = oracle.reconstruct(root, parent['sources'], helper)
    rebuilt = contract.build_request(queries, parent['sources'], parent['vocabulary'], parent['environment'], helper)
    if rebuilt != parent or derive(parent, sources, truth_graphs(root, parent)) != request:
        raise ValueError('original parent/D reconstruction changed')
    bundle = read(root / sources['bundle']['path'])
    if contract.readout(parent, bundle['payload'], bundle['execution_receipt'], helper) != bundle['readout']:
        raise ValueError('original score replay changed')
    return parent, bundle, numerical, helper, contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'preflight', 'score', 'audit'))
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--request-sha256')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--authorization-file', type=Path)
    parser.add_argument('--execution-authorized', action='store_true')
    parser.add_argument('--queued-job-id', type=int)
    args = parser.parse_args()
    args.source_root = args.source_root.resolve()
    if not sys.dont_write_bytecode:
        parser.error('python -B required')
    if args.mode == 'prepare':
        prepare(args.source_root, args.out.resolve())
    elif args.mode == 'score':
        execute(args)
    else:
        request, parent, original, numerical, helper, contract = preflight(args.source_root, args.request, args.request_sha256)
        if args.mode == 'audit':
            bundle = read(args.bundle)
            result = readout(request, parent, original, bundle['scores'], bundle['execution_receipt'], helper, contract)
            if result != bundle['readout']:
                raise ValueError('published D readout differs from replay')
            print(json.dumps(result, sort_keys=True))
        else:
            print(json.dumps({'status': 'CPU_verified_unexecuted', 'coverage': request['coverage'],
                'encoder_batches': len(numerical.plan_memory_batches(request, 64)),
                'decoder_batches': len(numerical.plan_batches(request, 64)), 'model_calls': 0,
                'execution_authorized': False}, sort_keys=True))


if __name__ == '__main__':
    main()
