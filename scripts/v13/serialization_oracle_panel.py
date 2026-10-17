#!/usr/bin/env python3
"""Prepare, verify and consume the fixed U/C serialization diagnostic.

Preparation/preflight/audit are CPU source arithmetic only. Scoring requires new
explicit source-bound authority; the completed13934 authority cannot be reused.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

PARENT = 'data/tmp/alignment_likelihood_spelling_controls_20261016_v1/request.json'
LAUNCH = 'data/tmp/alignment_likelihood_launch_readiness_20261016_v1/manifest.json'
READINESS = 'data/tmp/likelihood_panel_interpretation_20261017_v1/serialization-readiness.json'
CROOT = 'data/tmp/v13/execution_root_v4/conditions'
ORIGIN_TERMINAL = 'data/tmp/likelihood_finite_execution_20261017_v1/attempt/terminal.json'
ORIGIN_RECEIPT = 'data/tmp/alignment_likelihood_spelling_controls_scores_20261016_v1/execution_receipt.json'
TOKEN = re.compile(r'(\[[^\]]+\]|Br|Cl|%\d{2}|[A-Za-z]|\d|[=#\-+\\/():.~@*$])')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def binding(root, path):
    path = Path(path).resolve()
    return {'path': str(path.relative_to(root)), 'sha256': sha(path)}


def load(root, ref, name):
    path = root / ref['path']
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != ref['sha256']:
        raise ValueError('changed frozen source: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def dependencies(root, sources):
    numerical = load(root, sources['numerical_consumer'], '_oracle_numerical')
    helper = load(root, sources['likelihood_helper'], '_oracle_helper')
    contract = load(root, sources['oracle_contract'], '_oracle_contract')
    return numerical, helper, contract


def graph_spellings(spelling, formula, key, vocab, heavy, helper):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(spelling)
    if mol is None:
        raise ValueError('invalid source graph')
    Chem.RemoveStereochemistry(mol)
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    metric = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))[:14]
    if metric != key or CalcMolFormula(mol) != formula:
        raise ValueError('source graph metric identity/full formula differs')
    candidates = {Chem.MolToSmiles(mol, canonical=False, rootedAtAtom=i, doRandom=False,
                                 isomericSmiles=False) for i in range(mol.GetNumAtoms())}
    candidates.discard(canonical)
    index = {v: i for i, v in enumerate(vocab['tokens'])}
    admitted = []
    for spelling in [canonical, *sorted(candidates)]:
        tokens = TOKEN.findall(spelling)
        if ''.join(tokens) != spelling or any(t not in index for t in tokens):
            continue
        ids = [vocab['bos'], *(index[t] for t in tokens), vocab['eos']]
        if len(ids) > 162:
            continue
        sequence = helper.sequence_contract(ids, vocab, heavy, max_len=162)
        parsed = Chem.MolFromSmiles(spelling)
        if Chem.MolToSmiles(parsed, isomericSmiles=False) != canonical or CalcMolFormula(parsed) != formula:
            raise ValueError('serialization changed source graph/formula')
        admitted.append({'spelling': spelling, 'sequence': sequence})
    if len(admitted) < 4 or admitted[0]['spelling'] != canonical:
        raise ValueError('canonical plus three unique legal spellings required; no padding/downsize')
    return canonical, admitted[:4], len(admitted)


def reconstruct(root, sources, helper):
    """Reproduce query ownership, C vectors and every spelling from original files."""
    import numpy as np
    import polars as pl
    from rdkit import Chem

    for name, expected in sources['freshly_verified'].items():
        if sha(root / name) != expected:
            raise ValueError('changed bound input: ' + name)
    parent_ref = sources['parent_request']
    if sha(root / parent_ref['path']) != parent_ref['sha256']:
        raise ValueError('changed original parent request')
    parent = read(root / parent_ref['path'])
    helper.validate_request(parent)
    if parent['request_sha256'] != parent_ref['request_sha256']:
        raise ValueError('original parent canonical digest differs')
    terminal = read(root / sources['origin_terminal']['path'])
    origin = read(root / sources['origin_receipt']['path'])
    if (terminal['queued_job_id'] != 13934 or terminal['status'] != 'complete_conditional_string_diagnostic'
            or terminal['request_file_sha256'] != parent_ref['sha256']
            or terminal['manifest_sha256'] != sha(root / LAUNCH)
            or origin['request_sha256'] != parent['request_sha256']
            or origin['checkpoint_sha256'] != sources['model']['checkpoint']['sha256']
            or origin['runtime_sources_sha256'] != sources['model']['runtime_sources_sha256']
            or sources['model'] != parent['sources']['model']):
        raise ValueError('completed13934 parent/checkpoint lineage differs; authority is consumed')
    launch_request = read(root / LAUNCH)['request']
    if (launch_request['path'] != str((root / parent_ref['path']).resolve())
            or launch_request['sha256'] != parent_ref['sha256']
            or launch_request['canonical_sha256'] != parent_ref['request_sha256']):
        raise ValueError('original launch request binding differs')
    numerical = load(root, sources['numerical_consumer'], '_oracle_parent_numerical')
    numerical.verify_sources(root, parent)
    numerical.validate_lineage(root, parent, helper)
    c_manifest = read(root / CROOT / 'manifest.json')
    npz_path = root / CROOT / 'queries.npz'
    table_path = root / 'data/splits/queries.parquet'
    if (sha(npz_path) != c_manifest['outputs']['queries.npz']
            or sha(table_path) != c_manifest['inputs'][str(table_path)]):
        raise ValueError('original C source manifest differs')
    for path in (root / 'runs/inverse/v3_frag/best.pt',
                 root / 'data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v2/source/src/casmi/denovo/prepare.py'):
        if sha(path) != c_manifest['inputs'][str(path)]:
            raise ValueError('C inverse checkpoint/generator preparation lineage differs')
    table = pl.read_parquet(table_path).with_row_index('qid')
    queries = []
    with np.load(npz_path, allow_pickle=False) as arrays:
        if list(arrays['qid']) != list(range(len(table))):
            raise ValueError('C qid/table row-index lineage differs')
        for old in parent['queries']:
            positions = np.flatnonzero(arrays['qid'] == old['source_qid'])
            if len(positions) != 1:
                raise ValueError('unique C query row required')
            row = int(positions[0])
            original = table.row(old['source_qid'], named=True)
            if (original['key'], original['formula'], original['pool'], original['cls']) != (
                    old['metric_key'], old['formula'], old['pool'], 'C3'):
                raise ValueError('C query identity/formula/pool/source ownership differs')
            q = {k: copy.deepcopy(old[k]) for k in ('qid', 'source_qid', 'metric_key', 'formula',
                    'heavy', 'pool', 'previously_unreached')}
            q['previously_generated'] = any(s['role'] == 'positive_control' for s in old['sequences'])
            q['contexts'] = {'empty': copy.deepcopy(old['contexts']['empty'])}
            conditions = {}
            for arm in ('U', 'C'):
                if arm == 'U':
                    condition = copy.deepcopy(old['conditions']['U'])
                else:
                    vector = arrays['molecule'][row]
                    if vector.dtype.str != '<f4' or vector.shape != (512,) or not np.isfinite(vector).all():
                        raise ValueError('original C float32 finite512-vector required')
                    condition = {'artifact': binding(root, npz_path), 'array': 'molecule', 'row': row,
                        'dtype': '<f4', 'shape': [512], 'values': vector.tolist(),
                        'value_bytes_sha256': hashlib.sha256(vector.tobytes()).hexdigest()}
                condition['source'] = {**condition['artifact'], 'row_id': old['source_qid'],
                                       'metric_key': old['metric_key']}
                condition['sha256'] = helper.digest({k: v for k, v in condition.items() if k not in ('values', 'sha256')})
                conditions[arm] = condition
            q['conditions'] = conditions
            grouped = {}
            for seq in old['sequences']:
                if seq['role'] in ('target', 'rival'):
                    grouped.setdefault(seq['metric_key'], []).append(seq['spelling'])
            keys = [q['metric_key'], *sorted(set(grouped) - {q['metric_key']})]
            q['parent_identity_keys'], q['identities'] = keys, []
            seen_graphs = set()
            for i, key in enumerate(keys):
                canonical, spellings, _ = graph_spellings(min(grouped[key]), q['formula'], key,
                                                         parent['vocabulary'], q['heavy'], helper)
                if canonical in seen_graphs:
                    raise ValueError('duplicate source graph/identity weights')
                seen_graphs.add(canonical)
                if i == 0:
                    raw = Chem.MolFromSmiles(original['smiles'])
                    Chem.RemoveStereochemistry(raw)
                    if Chem.MolToSmiles(raw, isomericSmiles=False) != canonical:
                        raise ValueError('C truth graph differs from supplied target graph')
                q['identities'].append({'metric_key': key, 'role': 'truth' if i == 0 else 'wrong',
                    'canonical': canonical, 'spellings': [s['spelling'] for s in spellings],
                    'sequences': [{**s, 'sequence_id': 'target' if i == j == 0 else f'identity-{i}-spelling-{j}'}
                                  for j, s in enumerate(spellings)]})
            queries.append(q)
    return parent, queries


def protocol():
    return {'schema': 'serialization-oracle-protocol-v1', 'execution_authorized': False,
        'authority': 'CPU readiness only; completed13934 authority consumed; no new model jobs permitted here',
        'population': {'queries': 24, 'np': 12, 'pub': 12, 'misses': 7, 'misses_np': 5, 'misses_pub': 2,
            'success_selected_descriptive_only': 4, 'identity_records': 236, 'K': 4, 'canonical_in_K': True,
            'cases': 1888, 'active_predictions': 98924, 'memories': 48, 'encoder_batches64': 1,
            'decoder_batches64': 30, 'contexts': ['empty'], 'arms': ['U', 'C']},
        'estimand': 'Perquery logmeanexp of4 truth constrained sum-LLs minus max wrong identity logmeanexp4; CminusU paired difference; canonical-single margin and serialization gain separately',
        'weights': 'Exactly one truth and each fixed wrong identity once; K4 unique strings equally weighted; no query weighting or success-conditioned spelling selection',
        'decomposition': 'Report truth-score change and strongest-wrong-score change, their difference, both wrong winners/ties and winner switches',
        'selection_limits': ['Wrong identities were selected from old U/A/F proposals, not C; missing C-favored competitors confound C-only rescue as a global quality claim.',
            'Equal4 counts do not equalize available serialization fractions/quality (admissible roots8–87).',
            'Privileged QUERY-truth C held constant for truth/all wrong strings; unavailable at deployment, never candidate self-conditioning.',
            'Prior retained83 development identities gave measured8 vs clean30 hits@128, same selected EMA12288, no relatives,256draws/beam32; C superiority is not a new independent prediction.',
            'Shared decoder/initializer and inspected development exposure remain; no C3 generalization or identity mass/MRR claim.'],
        'prediction': 'New subjective bet: CminusU finite margin>=2nats on>=4of7misses; distinct from absolute rescue.',
        'decisions': {'C_only': 'C>=2,U<0', 'U_only': 'U>=2,C<0', 'both': 'C>=2,U>=2',
            'neither_negative': 'C<0,U<0', 'borderline': 'all other cases',
            'interface_priority': '>=4 C-only misses: conditional interface headroom, cannot localize spectral content vs compression/calibration; no deployable repair inferred',
            'serialization_priority': '>=4 misses canonical<0 and K4>=2 in BOTHarms; explicit nonmonotonic canonical-to-K4 comparison',
            'no_rescue': 'Keep decoder/chemicalprior, limited serialization coverage and hard-rival selection live; neither branch proves mechanism',
            'sensitivity_only': 'CminusU>=2 with negative C is sensitivity, not rescue'},
        'power_and_precision': {'scope': 'Fixed postselected24/7/4 diagnostic; no population significance, powered MRR or independent confirmation claim',
            'count_resolution': {'all24': 1 / 24, 'miss7': 1 / 7, 'NPmiss5': .2, 'Pubmiss2': .5},
            'report': 'all query rows, paired shifts, means/medians/ranges, pool strata, threshold distances; no optional stopping or subset selection',
            'numeric': 'Native BF16 compiled logits, constrained FP32 log_softmax, stable CPU logmeanexp;2nats operational threshold is NOT an error bound',
            'parity': 'INDETERMINATE: full-forward/factorized/cached equivalence unproven; selected13934 .778max difference is not unseen-target bound'},
        'compute': {'prior_job': 13934, 'prior_supervisor_seconds': 41.95344432099955,
            'forecast_seconds': [30, 90], 'proposed_total_cap_seconds': 120, 'max_attempts': 1,
            'priority': 0, 'max_parallel_runs': 1, 'memory': '48empty5-token memories; prior144included657common; peakworkspace unmeasured',
            'limits': 'One full panel; no training, new embeddings, proposals, fallback, eager/precision downgrade, rerun, cap renewal or queue/hold changes. Future external group guard and normal lease required.'}}


def prepare(root, out):
    if out.exists():
        raise ValueError('fresh packet required')
    out.mkdir(parents=True)
    source = out / 'source'
    source.mkdir()
    for original in (Path(__file__), root / 'src/casmi/denovo/serialization_oracle.py'):
        (source / original.name).write_bytes(original.read_bytes())
    with (out / 'protocol.json').open('x') as stream:
        json.dump(protocol(), stream, indent=2, sort_keys=True)
        stream.write('\n')
    manifest = read(root / LAUNCH)
    parent = read(root / PARENT)
    sources = {'parent_request': {**binding(root, root / PARENT), 'request_sha256': parent['request_sha256']},
        'model': parent['sources']['model'],
        'numerical_consumer': manifest['consumer'],
        'likelihood_helper': parent['sources']['preparation']['likelihood_diagnostic.py'],
        'oracle_contract': binding(root, source / 'serialization_oracle.py'),
        'consumer': binding(root, source / Path(__file__).name), 'freshly_verified': {}}
    sources['protocol'] = binding(root, out / 'protocol.json')
    sources['origin_terminal'] = binding(root, root / ORIGIN_TERMINAL)
    sources['origin_receipt'] = binding(root, root / ORIGIN_RECEIPT)
    paths = [root / READINESS, root / LAUNCH, root / CROOT / 'manifest.json', root / CROOT / 'queries.npz',
             root / 'data/splits/queries.parquet', root / 'runs/inverse/v3_frag/best.pt',
             root / 'data/tmp/v13/execution_root_v4/repairs/conditions_dynamic_v2/source/src/casmi/denovo/prepare.py',
             root / 'data/tmp/alignment_cpu_readiness_20261015/packet_v3/src/casmi/queries.py',
             root / ORIGIN_TERMINAL, root / ORIGIN_RECEIPT, out / 'protocol.json']
    sources['freshly_verified'] = {binding(root, p)['path']: sha(p) for p in paths}
    numerical, helper, contract = dependencies(root, sources)
    _, queries = reconstruct(root, sources, helper)
    request = contract.build_request(queries, sources, parent['vocabulary'], parent['environment'], helper)
    with (out / 'request.json').open('x') as stream:
        json.dump(request, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'request_file_sha256': sha(out / 'request.json'), 'coverage': request['coverage'],
                      'execution_authorized': False}))


def preflight(root, request_path, expected):
    if sha(request_path) != expected:
        raise ValueError('reviewed request file digest required')
    request = read(request_path)
    for role in ('consumer', 'protocol', 'origin_terminal', 'origin_receipt'):
        ref = request['sources'][role]
        if sha(root / ref['path']) != ref['sha256']:
            raise ValueError('changed declared consumer/protocol/origin: ' + role)
    if read(root / request['sources']['protocol']['path']) != protocol():
        raise ValueError('frozen estimands/decision/resource protocol differs')
    numerical, helper, contract = dependencies(root, request['sources'])
    contract.validate_request(request, helper)
    parent, queries = reconstruct(root, request['sources'], helper)
    rebuilt = contract.build_request(queries, request['sources'], parent['vocabulary'], parent['environment'], helper)
    if rebuilt != request:
        raise ValueError('request differs from original query C/vector/identity/spelling reconstruction')
    report = {'status': 'CPU_verified_unexecuted', 'coverage': request['coverage'],
        'encoder_batches': len(numerical.plan_memory_batches(request, 64)),
        'decoder_batches': len(numerical.plan_batches(request, 64)),
        'numerical_admission': contract.PARITY, 'model_calls': 0,
        'neural_libraries_imported': [n for n in ('torch', 'tensorflow', 'jax') if n in sys.modules],
        'execution_authorized': False}
    if report['neural_libraries_imported']:
        raise ValueError('fresh interpreter without neural imports required')
    return request, numerical, helper, contract, report


def authorize(args):
    if (not args.execution_authorized or not args.authorization_file
            or type(args.queued_job_id) is not int or args.queued_job_id <= 0):
        raise ValueError('new separate source-bound execution authority required before model imports')
    authority = read(args.authorization_file)
    if (authority.get('scope') != 'serialization-oracle-v1' or authority.get('authorized') is not True
            or authority.get('request_file_sha256') != args.request_sha256
            or authority.get('consumer_sha256') != sha(Path(__file__))
            or authority.get('job_id') != args.queued_job_id or args.queued_job_id == 13934
            or authority.get('total_wall_cap_seconds') != 120
            or authority.get('max_attempts') != 1 or authority.get('max_parallel_runs') != 1
            or authority.get('priority') != 0 or authority.get('external_group_guard_admitted') is not True):
        raise ValueError('new panel/consumer/120s single-attempt authority and group guard required')


def execute(args):
    # No request/preflight metadata or old job13934 grants this authority.
    authorize(args)
    request, numerical, helper, contract, _ = preflight(args.source_root, args.request, args.request_sha256)
    if args.out.exists():
        raise ValueError('fresh output required; no retry/resume')
    if sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('frozen oracle consumer bytes required')
    runtime = args.source_root / request['sources']['model']['runtime_root']
    if any(args.out.resolve().is_relative_to(p) for p in (
            args.request.resolve().parent, runtime,
            (args.source_root / request['sources']['parent_request']['path']).parent)):
        raise ValueError('score output cannot modify original request/runtime packets')
    if any(n == 'casmi' or n.startswith('casmi.') for n in sys.modules):
        raise ValueError('fresh frozen numerical interpreter required')
    sys.path.insert(0, str(runtime / 'src'))
    import torch

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator
    from casmi.denovo.sample import constrain_logits

    started = time.monotonic()
    initialize_cuda()
    model, vocab, _ = load_generator(args.source_root / request['sources']['model']['checkpoint']['path'],
                                    (args.source_root / request['vocabulary']['source']['path']).parent)
    parent = read(args.source_root / request['sources']['parent_request']['path'])
    cfg = numerical.validate_lineage(args.source_root, parent, helper)
    if vars(model.config) != cfg or list(vocab.tokens) != request['vocabulary']['tokens'] or vocab.atoms().tolist() != request['vocabulary']['atoms']:
        raise ValueError('loaded generator/vocabulary differs from bound parent')
    verify_loaded_modules(runtime, request['sources']['model']['runtime_sources'])
    torch._dynamo.config.suppress_errors = False
    options = {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'}
    encode, decode = torch.compile(model.encode, **options), torch.compile(model.decode, **options)
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    queries = {q['qid']: q for q in request['queries']}
    def formula_features(formula):
        return prepare_formula(formula, parse_formula, formula_mass)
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
        memories, encoder_timings = numerical.encode_memories(numerical.plan_memory_batches(request, 64), assemble, encoding)
        scores, timings = numerical.score_batches(request, numerical.plan_batches(request, 64), assemble, forward, scoring)
    # Recheck original files, not an invented post-execution request.
    reconstruct(args.source_root, request['sources'], helper)
    verify_loaded_modules(runtime, request['sources']['model']['runtime_sources'])
    if sha(args.request) != args.request_sha256 or sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('request/executor changed during scoring')
    receipt = {'status': 'complete', 'request_sha256': request['request_sha256'],
        'checkpoint_sha256': request['sources']['model']['checkpoint']['sha256'],
        'runtime_sources_sha256': request['sources']['model']['runtime_sources_sha256'],
        'environment': request['environment'], 'queued_job_id': args.queued_job_id,
        'executor_sources': {k: request['sources'][v] for k, v in (
            ('consumer', 'consumer'), ('contract', 'oracle_contract'),
            ('numerical_consumer', 'numerical_consumer'), ('likelihood_helper', 'likelihood_helper'))},
        'scores_sha256': helper.digest(scores), 'scoring_implementation': 'factorized_teacher_forced',
        'numerical_admission': contract.PARITY, 'precision': 'native CUDA BF16; constrained FP32 log_softmax',
        'compilation': options, 'fallback': 'forbidden', 'unique_memories': len(memories),
        'encoder_batches': encoder_timings, 'batches': timings, 'elapsed_scoring_seconds': time.monotonic() - started}
    payload = {'status': 'complete_teacher_forced_scores', 'request_sha256': request['request_sha256'],
        'normalization': helper.NORMALIZATION, 'scoring_api': helper.SCORING_API,
        'execution_receipt_sha256': helper.digest(receipt), 'scores': scores}
    result = contract.readout(request, payload, receipt, helper)
    args.out.mkdir(parents=True, exist_ok=False)
    numerical.publish(args.out / 'scored_bundle.json', {'payload': payload, 'execution_receipt': receipt, 'readout': result})
    print(json.dumps({'status': result['status'], 'numerical_admission': contract.PARITY}))


def prepare_formula(formula, parse_formula, formula_mass):
    counts = parse_formula(formula)
    return counts.get('H', 0), formula_mass(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'preflight', 'score', 'audit'))
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--request', type=Path)
    p.add_argument('--request-sha256')
    p.add_argument('--bundle', type=Path)
    p.add_argument('--authorization-file', type=Path)
    p.add_argument('--execution-authorized', action='store_true')
    p.add_argument('--queued-job-id', type=int)
    a = p.parse_args()
    a.source_root = a.source_root.resolve()
    if not sys.dont_write_bytecode:
        p.error('python -B required')
    if a.mode == 'prepare':
        prepare(a.source_root, a.out.resolve())
    elif a.mode == 'score':
        execute(a)
    else:
        request, _, helper, contract, report = preflight(a.source_root, a.request, a.request_sha256)
        if a.mode == 'audit':
            bundle = read(a.bundle)
            result = contract.readout(request, bundle['payload'], bundle['execution_receipt'], helper)
            if result != bundle['readout']:
                raise ValueError('published readout differs from source-bound replay')
            print(json.dumps(result, sort_keys=True))
        else:
            print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
