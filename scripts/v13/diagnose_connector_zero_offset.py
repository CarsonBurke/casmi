#!/usr/bin/env python3
"""Distinct finite numerical prerequisite; never fits, decodes, retries or repairs a study."""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

SCHEMA = 'connector-zero-offset-diagnostic-v1'
PINS = {'original_runtime': '3ecd42ce780c6700f81ed0ecc2dd05d4d31324d928085e7f4b6b7ac41a40c79f',
    'model': 'f297504b04f98e0e3813f46319cd18a4ed142141eac5c8213ef1f388aa935b99',
    'diagnostics': '92f5a7f71d20c19cef82c2c9b0ab73db1e00dd3f64ad9b7ae50f2d8a722346ba',
    'planner': '958c937f581b3e532f11c73e3b8dd4e5be63350d92e1c0a4ec02ceac27143c76',
    'plan': '91b52478c8f57587642b26948ffb99cf7e8509466169eaa37317a1734a311c12',
    'original_request': '8c69e85aae373b444c6fe1bcc8547d151147c29ab30aa141f52dd07256af179c',
    'terminal': '3a2275fb5928dcaf86f2144fa151ea5152d29264409622a2210fadc5a32f42fe',
    'original_authority': '9925f00190050d63e23f0860e21ef69f8495c8fd78dda2ccb33bbc93e7b3104b',
    'feature_audit': 'e2357d7391d6763ab931403ec27a355f0f23ebd2ab24824817c95c5e8ab5c657'}
ROUTES = ('U', 'direct', 'pooled')
STAGES = ('offsets', 'condition', 'condition_plus_offsets', 'formula', 'noise_zero_input',
    'noise_state', 'condition_plus_noise', 'preencoder', 'encoder_0', 'encoder_1', 'encoder_2', 'encoder_3', 'final')


def protocol():
    return {'schema': SCHEMA, 'purpose': 'Numerical localization prerequisite, separate from failed14095; no scientific retry',
        'rows': 'Exactly original plan queries0:64 == original first64 train sanity qids',
        'inverse': {'calls': 1, 'batch': 64, 'max_peaks': 128, 'packed_rows': 64, 'row_length': 136,
            'options': {'fullgraph': True, 'dynamic': False, 'backend': 'inductor', 'mode': 'default'}},
        'routes': list(ROUTES),
        'unmodified_and_probe_compile_options': {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'}, 'unmodified_calls': 3, 'instrumented_calls': 3,
        'total_compiled_neural_invocations': 7,
        'call_count_scope': 'Seven explicit compiled entry calls; internal compilation/capture/warmup work also consumes the same300s wall cap',
        'condition_layout': 'Advanced-index copies of all four feature arrays and formula metadata with original sanity qids; current tensor strides/storage offsets archived, original allocator/cache identity unattested', 'precision': 'native CUDA BF16 autocast; no fallback',
        'construction': 'Original seed0; direct CPU constructor then CUDA; pooled CPU constructor then CUDA; copy direct connector state; wrapper.trainingTrue; generator.eval; no_grad',
        'probe_stage_order': list(STAGES),
        'stage_order_scope': 'Declared canonical probe-output comparison order, not original execution order or a compiled DAG order',
        'probes': 'Offsets, condition(U), condition+offset, formula, noise(0), condition+noise, preencoder, every encoder block, final norm and mask',
        'stage_interpretation': 'Conditional on all four regenerated feature byte hashes matching original batch0 AND each instrumented final memory/mask/dtype matching its own uninstrumented route. Otherwise descriptive only; no fusion-cause conclusion.',
        'outcomes': 'Input drift, offsets nonzero/nonfinite, masks/memories unequal or probe inequivalence are completed diagnostic outcomes, never a retry/reset or tolerance relaxation.',
        'artifacts': 'Native raw bytes and lossless numeric arrays for feature inputs and every unmodified/probed stage; immutable NPZ artifacts and pure CPU replay',
        'budget': {'total_wall_cap_seconds': 300, 'external_group_guard_seconds': 290,
            'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0, 'startup_failures_count': True,
            'retry_or_budget_reset': False},
        'forbidden': ['fit', 'backward', 'optimizer', 'decoder', 'sampling', 'seed_grid', 'new_model_checkpoints', 'eager_or_CPU_model']}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def checked(root, ref):
    path = root / ref['path']
    if sha(path) != ref['sha256']:
        raise ValueError('changed source: ' + str(path))
    return path


def load(root, ref, name):
    path = checked(root, ref)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def fresh():
    if any(n == 'casmi' or n.startswith('casmi.') or n.split('.')[0] in ('torch', 'jax', 'tensorflow') for n in sys.modules):
        raise ValueError('fresh interpreter without neural imports required')


def validate_original_bindings(root, request):
    if request.get('schema') != SCHEMA or request.get('protocol') != protocol():
        raise ValueError('distinct frozen diagnostic protocol required')
    sources = request['sources']
    for name, expected in PINS.items():
        if sources[name]['sha256'] != expected:
            raise ValueError('wrong original scientific binding: ' + name)
    for ref in sources.values():
        checked(root, ref)
    old, plan, parent, terminal, features = [read(checked(root, sources[k])) for k in
        ('original_request', 'plan', 'parent_request', 'terminal', 'feature_audit')]
    if (old['plan'] != sources['plan'] or old['sources']['runtime'] != sources['original_runtime']
            or old['sources']['model'] != sources['model'] or old['sources']['planner'] != sources['planner']
            or old['parent_request'] != sources['parent_request'] or sources['planner'] != plan['sources']['consumer']):
        raise ValueError('original request, plan and neural source lineage differs')
    old_authority = read(checked(root, sources['original_authority']))
    expected_old = {'queued_job_id': 14095, 'execution_request_file_sha256': PINS['original_request'],
        'consumer_sha256': PINS['original_runtime'], 'plan_file_sha256': PINS['plan'],
        'total_wall_cap_seconds': 1500, 'external_group_guard_seconds': 1490, 'max_attempts': 1}
    if any(old_authority.get(k) != value for k, value in expected_old.items()):
        raise ValueError('original14095 authority lineage differs')
    if (terminal['id'] != 14095 or terminal['state'] != 'failed' or terminal['attemptCount'] != 1
            or len(terminal['attempts']) != 1 or terminal['attempts'][0]['id'] != 11264
            or terminal['attempts'][0]['exitCode'] != 1):
        raise ValueError('immutable original failed attempt required')
    if (len(features) != 22 or [v['start_qid'] for v in features] != list(range(0, 1408, 64))
            or any(v['queries'] != 64 or set(v['feature_bytes_sha256']) != {'u', 'raw_condition', 'peak_states', 'peak_mask'} for v in features)):
        raise ValueError('original complete22batch feature export required')
    qids = plan['roles']['train'][:64]
    if qids != list(range(64)) or [q['qid'] for q in plan['queries'][:64]] != qids:
        raise ValueError('original first export batch must equal exact first64 TRAIN sanity qids')
    environment = {'python': platform.python_version(), 'packages': {name: importlib.metadata.version(name) for name in parent['environment']['packages']}}
    if environment != parent['environment'] or request.get('environment') != environment:
        raise ValueError('exact original execution environment required')
    return old, plan, parent, features, qids


def validate_authority(authority, args):
    if type(args.queued_job_id) is not int or args.queued_job_id <= 0 or args.queued_job_id in (13934, 14081, 14085, 14094, 14095):
        raise ValueError('distinct actual new diagnostic job ID required')
    expected = {'execution_request_file_sha256': args.request_sha256,
        'plan_file_sha256': PINS['plan'], 'consumer_sha256': sha(Path(__file__)),
        'queued_job_id': args.queued_job_id, **{key: value for key, value in protocol()['budget'].items()
            if key not in ('startup_failures_count', 'retry_or_budget_reset')},
        'execution_authorized': True, 'group_guard_admitted': True}
    if any(authority.get(k) != v or type(authority.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError('distinct source-bound finite actual-job authority differs')


def preflight(args):
    fresh()
    if not sys.dont_write_bytecode or not args.execution_authorized or sha(args.request) != args.request_sha256:
        raise ValueError('python -B, exact request and explicit execution authority required')
    root, request = args.source_root.resolve(), read(args.request)
    validate_authority(read(args.authorization_file), args)
    old, plan, parent, features, qids = validate_original_bindings(root, request)
    if checked(root, request['sources']['consumer']).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('executing consumer differs from frozen diagnostic source')
    planner = load(root, request['sources']['planner'], '_zero_planner')
    values = planner.gather(root, plan['sources'])
    if planner.build_plan(*values, plan['sources']) != plan:
        raise ValueError('original full plan reconstruction differs')
    runtime = root / parent['sources']['model']['runtime_root']
    protected = [runtime.resolve(), args.request.parent.resolve(), (root / request['sources']['plan']['path']).parent.resolve()]
    protected += [checked(root, ref).parent.resolve() for ref in request['sources'].values()]
    if args.out.exists() or any(args.out.resolve().is_relative_to(p) for p in protected):
        raise ValueError('fresh output outside all original source/result packets required')
    fresh()
    return request, old, plan, parent, features, qids, planner, runtime


def save_arrays(path, tensors):
    """Store native bytes and numeric values; BF16 values expand losslessly to FP32."""
    import numpy as np
    arrays, metadata = {}, {}
    for name, tensor in tensors.items():
        detached = tensor.detach().contiguous()
        raw = detached.view(__import__('torch').uint8).cpu().numpy()
        value = (detached.float() if str(detached.dtype) == 'torch.bfloat16' else detached).cpu().numpy()
        arrays[name], arrays['native_bytes__' + name] = value, raw
        metadata[name] = {'native_dtype': str(detached.dtype), 'shape': list(detached.shape),
            'native_bytes_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
            'values_sha256': hashlib.sha256(value.tobytes()).hexdigest(), 'values_dtype': str(value.dtype),
            'source_strides': list(tensor.stride()), 'source_storage_offset': tensor.storage_offset(),
            'source_contiguous': tensor.is_contiguous()}
    temporary = path.with_suffix('.writing')
    with temporary.open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise ValueError('immutable array output already exists')
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return {'path': path.name, 'sha256': sha(path), 'tensors': metadata}


def array_stats(value):
    import numpy as np
    value = np.asarray(value)
    finite = np.isfinite(value)
    selected = value[finite].astype(np.float64)
    return {'shape': list(value.shape), 'dtype': str(value.dtype), 'finite': bool(finite.all()),
        'nonfinite_count': int((~finite).sum()), 'nonzero_count': int(np.count_nonzero(value)),
        'max_abs_finite': float(np.abs(selected).max()) if len(selected) else None,
        'rms_finite': float(np.sqrt(np.mean(selected ** 2))) if len(selected) else None,
        'all_exact_zero': bool(finite.all() and not np.count_nonzero(value))}


def compare_arrays(diagnostics, first, second, first_mask, second_mask, dtypes):
    value = diagnostics.zero_offset_memory_diagnostics(first, second, first_mask, second_mask, dtypes=dtypes)
    value['offset_telemetry'] = 'Unavailable in uninstrumented route; instrumented probe offsets separately archived'
    return value


def read_arrays(out, artifact):
    import numpy as np
    if sha(out / artifact['path']) != artifact['sha256']:
        raise ValueError('changed tensor artifact')
    result = {}
    with np.load(out / artifact['path'], allow_pickle=False) as loaded:
        expected_keys = {key for name in artifact['tensors'] for key in (name, 'native_bytes__' + name)}
        if set(loaded.files) != expected_keys:
            raise ValueError('incomplete native/numeric tensor artifact')
        for name, meta in artifact['tensors'].items():
            value, raw = loaded[name], loaded['native_bytes__' + name]
            if (list(value.shape) != meta['shape'] or str(value.dtype) != meta['values_dtype']
                    or hashlib.sha256(value.tobytes()).hexdigest() != meta['values_sha256']
                    or hashlib.sha256(raw.tobytes()).hexdigest() != meta['native_bytes_sha256']):
                raise ValueError('changed tensor values/native bytes')
            raw = raw.reshape(-1)
            if meta['native_dtype'] == 'torch.bfloat16':
                recovered = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                dtype = {'torch.float32': np.float32, 'torch.float64': np.float64, 'torch.bool': np.bool_,
                    'torch.int64': np.int64, 'torch.int32': np.int32, 'torch.int16': np.int16, 'torch.uint8': np.uint8}.get(meta['native_dtype'])
                if dtype is None:
                    raise ValueError('unsupported native artifact dtype')
                recovered = raw.view(dtype)
            if not np.array_equal(recovered.reshape(value.shape), value, equal_nan=True):
                raise ValueError('native bytes differ from lossless numeric representation')
            result[name] = value
    return result


def replay_unmodified(out, artifacts, original_hashes, diagnostics):
    arrays = {name: read_arrays(out, artifacts[name]) for name in ('features', 'unmodified_U', 'unmodified_direct', 'unmodified_pooled')}
    features = arrays['features']
    hashes = {key: hashlib.sha256(features[key].tobytes()).hexdigest() for key in ('u', 'raw_condition', 'peak_states', 'peak_mask')}
    comparisons = {}
    for route in ('direct', 'pooled'):
        first, second = arrays['unmodified_U'], arrays['unmodified_' + route]
        first_meta, second_meta = artifacts['unmodified_U']['tensors'], artifacts['unmodified_' + route]['tensors']
        comparisons[route] = compare_arrays(diagnostics, first['memory'], second['memory'], first['mask'], second['mask'],
            {'original_memory': first_meta['memory']['native_dtype'], 'adapted_memory': second_meta['memory']['native_dtype'],
                'original_mask': first_meta['mask']['native_dtype'], 'adapted_mask': second_meta['mask']['native_dtype']})
        comparisons[route]['dtype_exact'] = (first_meta['memory']['native_dtype'] == second_meta['memory']['native_dtype']
            and first_meta['mask']['native_dtype'] == second_meta['mask']['native_dtype'])
    return {'input_hashes': hashes, 'original_feature_byte_matches': {key: hashes[key] == original_hashes[key] for key in hashes},
        'unmodified': comparisons, 'feature_stats': {key: array_stats(value) for key, value in features.items()}}


def replay(out, payload, diagnostics):
    """Pure CPU numerical replay; no source imports from the model namespace."""
    artifacts = payload['artifacts']
    arrays = {name: read_arrays(out, artifact) for name, artifact in artifacts.items()}
    features = arrays['features']
    condition_matches = {key: hashlib.sha256(arrays['condition_inputs'][key].tobytes()).hexdigest()
        == hashlib.sha256(features[key].tobytes()).hexdigest() for key in ('u', 'raw_condition', 'peak_states', 'peak_mask')}
    packed_hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays['packed'].items()}
    if packed_hashes != payload['packed_input_hashes']:
        raise ValueError('packed input keyset or byte hashes differ')
    if sha(out / 'parameter_audit.json') != payload['parameter_audit_sha256']:
        raise ValueError('initial parameter audit changed')
    parameter_audit = read(out / 'parameter_audit.json')
    initialization = {'copied_parameter_hashes_exact': parameter_audit['direct']['parameter_hashes'] == parameter_audit['pooled']['parameter_hashes'],
        'arms': {arm: {'wrapper_training': parameter_audit[arm]['training'],
            'generator_training': parameter_audit[arm]['generator_training'],
            'construction_flags_match_protocol': parameter_audit[arm]['training'] is True and parameter_audit[arm]['generator_training'] is False, 'zero_head': parameter_audit[arm]['zero_head'],
            'zero_head_finite_exact_zero': all(value['finite'] and value['all_exact_zero'] for value in parameter_audit[arm]['zero_head'].values())}
            for arm in ('direct', 'pooled')},
        'scope': 'Current construction evidence only; original parameter byte identity unattested'}
    feature_hashes = {key: hashlib.sha256(features[key].tobytes()).hexdigest() for key in ('u', 'raw_condition', 'peak_states', 'peak_mask')}
    input_matches = {key: value == payload['original_feature_hashes'][key] for key, value in feature_hashes.items()}
    def comparison(first_name, first_key, second_name, second_key):
        first, second = arrays[first_name], arrays[second_name]
        first_meta, second_meta = artifacts[first_name]['tensors'], artifacts[second_name]['tensors']
        return compare_arrays(diagnostics, first[first_key], second[second_key], first['mask'], second['mask'],
            {'original_memory': first_meta[first_key]['native_dtype'], 'adapted_memory': second_meta[second_key]['native_dtype'],
                'original_mask': first_meta['mask']['native_dtype'], 'adapted_mask': second_meta['mask']['native_dtype']})
    unmodified, equivalence, stages, offsets = {}, {}, {}, {}
    for route in ROUTES:
        own = comparison('unmodified_' + route, 'memory', 'probe_' + route, 'final')
        same_dtype = (own['dtypes']['original_memory'] == own['dtypes']['adapted_memory']
            and own['dtypes']['original_mask'] == own['dtypes']['adapted_mask'])
        equivalence[route] = {**own, 'dtype_exact': same_dtype,
            'qualified': own['gate_memory_exact'] and own['gate_mask_exact'] and same_dtype
                and own['finite']['original_memory'] and own['finite']['adapted_memory']}
        offsets[route] = array_stats(arrays['probe_' + route]['offsets'])
        if route != 'U':
            unmodified[route] = comparison('unmodified_U', 'memory', 'unmodified_' + route, 'memory')
            stage_names = list(STAGES)
            if set(arrays['probe_U']) != set(stage_names) | {'mask'} or set(arrays['probe_' + route]) != set(stage_names) | {'mask'}:
                raise ValueError('complete matched stage grid required')
            stages[route] = {stage: comparison('probe_U', stage, 'probe_' + route, stage) for stage in stage_names}
    qualified = {route: all(input_matches.values()) and all(condition_matches.values()) and equivalence['U']['qualified'] and equivalence[route]['qualified'] for route in ('direct', 'pooled')}
    return {'input_hashes': feature_hashes, 'packed_input_hashes': packed_hashes, 'initialization': initialization, 'original_feature_byte_matches': input_matches,
        'original_inputs_reproduced': all(input_matches.values()) and all(condition_matches.values()),
        'condition_feature_bytes_match_export': condition_matches,
        'condition_input_metadata': artifacts['condition_inputs']['tensors'],
        'feature_stats': {key: array_stats(value) for key, value in features.items()}, 'unmodified': unmodified,
        'probe_equivalence': equivalence, 'offsets': offsets, 'stage_comparisons': stages,
        'stage_interpretation_qualified': qualified,
        'first_observed_value_difference_in_declared_probe_order': {route: next((stage for stage, value in stages[route].items()
            if not value['gate_memory_exact']), None) if qualified[route] else None for route in stages},
        'first_observed_native_dtype_difference_in_declared_probe_order': {route: next((stage for stage, value in stages[route].items()
            if value['dtypes']['original_memory'] != value['dtypes']['adapted_memory']), None) if qualified[route] else None for route in stages},
        'scope': 'Conditional observed numerical boundaries only. Instrumentation can change compilation. No fusion-cause claim, scientific gate result or permission to retry.'}


def make_probe(torch, module, generator, wrapper=None):
    """Instrumentation mirrors source operation order; equivalence is measured, not assumed."""
    def probe(u, raw_condition, peak_states, peak_mask, heavy, hydrogen, mass):
        module.require_compiled_cuda_bf16(u)
        b = u.shape[0]
        c = generator.config
        if wrapper is None:
            h = torch.cat([heavy, hydrogen.reshape(b, 1)], dim=-1)
            formula = generator.formula(torch.cat([module.count_features(h), mass.reshape(b, 1).float() / 1000], -1))
            condition = generator.condition(u).view(b, c.cond_tokens, c.d)
            offsets = torch.zeros_like(condition)
            condition_plus_offsets = condition
        else:
            offsets = wrapper.connector(u, raw_condition, peak_states, peak_mask)
            condition = generator.condition(u).view(b, c.cond_tokens, c.d)
            condition_plus_offsets = condition + offsets
            h = torch.cat([heavy, hydrogen.reshape(b, 1)], dim=-1)
            formula = generator.formula(torch.cat([module.count_features(h), mass.reshape(b, 1).float() / 1000], -1))
        noise = u.new_zeros(b)
        noise_state = generator.noise(noise.reshape(b, 1).float())[:, None]
        condition_plus_noise = condition_plus_offsets + noise_state
        memory = torch.cat([condition_plus_noise, formula[:, None]], 1)
        mask = torch.ones(b, condition_plus_noise.shape[1] + 1, dtype=torch.bool, device=u.device)
        result = {'offsets': offsets, 'condition': condition, 'condition_plus_offsets': condition_plus_offsets,
            'formula': formula, 'noise_zero_input': noise, 'noise_state': noise_state,
            'condition_plus_noise': condition_plus_noise, 'preencoder': memory, 'mask': mask}
        for index, block in enumerate(generator.encoder):
            memory = block(memory, mask[:, None, None, :])
            result['encoder_' + str(index)] = memory
        result['final'] = generator.encoder_norm(memory)
        return result
    return probe


def execute(args):
    started = time.monotonic()
    request, old, plan, parent, original_features, qids, planner, runtime = preflight(args)
    root = args.source_root.resolve()
    authority_hash = sha(args.authorization_file)
    args.out.mkdir(parents=True, exist_ok=False)
    original = load(root, request['sources']['original_runtime'], '_zero_original_runtime')
    diagnostics = load(root, request['sources']['diagnostics'], '_zero_diagnostics')
    def phase(name):
        print(json.dumps({'phase': name, 'elapsed_seconds': time.monotonic() - started}), flush=True)
    phase('authority_and_full_plan_reconstruction_complete')
    sys.path.insert(0, str(runtime / 'src'))
    import torch

    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator
    from casmi.inverse.data import pack_spectra
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore

    initialize_cuda()
    torch._dynamo.config.suppress_errors = False
    verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
    module = load(root, request['sources']['model'], '_zero_connector_model')
    rows = plan['queries'][:64]
    store = SpectrumStore((root / plan['sources']['meta']['path']).parent)
    packed = pack_spectra(store, [r['spectrum_id'] for r in rows], 128, 136, rows=64)
    starts, locations, mask = original.peak_indices(packed, rows)
    packed_hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in packed.items()}
    inverse, _ = load_inverse(checked(root, plan['sources']['inverse_checkpoint']), 'cuda')
    inverse.requires_grad_(False)
    encode_inverse = torch.compile(inverse.spec.encode, **protocol()['inverse']['options'])
    batch = {name: torch.from_numpy(value).to('cuda') for name, value in packed.items()}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        u, states = encode_inverse(batch)
        valid = torch.as_tensor(mask, device='cuda')
        raw = states[torch.as_tensor(starts, device='cuda')].float()
        peaks = states[torch.as_tensor(locations, device='cuda')].float()
        peaks = torch.where(valid[..., None], peaks, 0)
        features = {'u': u.float(), 'raw_condition': raw, 'peak_states': peaks, 'peak_mask': valid}
    artifacts = {'features': save_arrays(args.out / 'features.npz', features),
        'packed': save_arrays(args.out / 'packed.npz', batch)}
    del inverse, encode_inverse, states, batch, store
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    phase('single_inverse_export_complete')
    generator, vocab, _ = load_generator(checked(root, plan['sources']['generator_checkpoint']),
        (root / parent['vocabulary']['source']['path']).parent)
    numerical = load(root, parent['sources']['numerical_consumer'], '_zero_numerical')
    helper = load(root, parent['sources']['likelihood_helper'], '_zero_helper')
    lineage = read(checked(root, parent['sources']['parent_request']))
    original.validate_generator_config(vars(generator.config), numerical.validate_lineage(root, lineage, helper))
    if list(vocab.tokens) != parent['vocabulary']['tokens'] or vocab.atoms().astype(int).tolist() != parent['vocabulary']['atoms']:
        raise ValueError('bound generator vocabulary differs')
    generator.requires_grad_(False).eval()
    torch.manual_seed(0)
    direct = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('direct')).to('cuda')
    pooled = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('pooled')).to('cuda')
    pooled.connector.load_state_dict(copy.deepcopy(direct.connector.state_dict()))
    wrappers = {'direct': direct, 'pooled': pooled}
    parameter_audit = {}
    for arm, wrapper in wrappers.items():
        parameter_audit[arm] = {'training': wrapper.training, 'generator_training': generator.training,
            'parameter_hashes': {name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for name, value in wrapper.connector.state_dict().items()},
            'zero_head': {name: array_stats(value.detach().cpu().numpy()) for name, value in wrapper.connector.output.state_dict().items()}}
    indices = torch.tensor(qids, device='cuda')
    donor_indices = torch.tensor(qids, device='cuda')
    condition = {key: value[donor_indices if key == 'peak_states' else indices] for key, value in features.items()}
    condition.update({'heavy': torch.tensor([r['graph']['heavy'] for r in rows], device='cuda', dtype=torch.float32)[indices],
        'hydrogen': torch.tensor([r['graph']['hydrogen'] for r in rows], device='cuda')[indices],
        'mass': torch.tensor([r['graph']['mass'] for r in rows], device='cuda')[indices]})
    artifacts['condition_inputs'] = save_arrays(args.out / 'condition_inputs.npz', condition)
    original.publish(args.out / 'parameter_audit.json', parameter_audit)
    calls = []
    unmodified = {'U': torch.compile(generator.encode, **original.OPTIONS),
        **{arm: torch.compile(wrapper.encode, **original.OPTIONS) for arm, wrapper in wrappers.items()}}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for route in ROUTES:
            if route == 'U':
                memory, memory_mask = unmodified[route](embedding=condition['u'], heavy=condition['heavy'], hydrogen=condition['hydrogen'], mass=condition['mass'])
            else:
                memory, memory_mask = unmodified[route](**condition)
            artifacts['unmodified_' + route] = save_arrays(args.out / ('unmodified_' + route + '.npz'), {'memory': memory, 'mask': memory_mask})
            calls.append('unmodified_' + route)
            phase('unmodified_' + route + '_saved')
        unmodified_audit = {'status': 'complete_unmodified_diagnostic_before_probes', 'artifacts': copy.deepcopy(artifacts),
            'request_file_sha256': args.request_sha256, 'source_bindings': request['sources'], 'qids': qids,
            'authority_source': {'path': str(args.authorization_file.resolve()), 'sha256': authority_hash},
            'queued_job_id': args.queued_job_id, 'packed_input_hashes': packed_hashes,
            'parameter_audit_sha256': sha(args.out / 'parameter_audit.json'),
            'original_feature_hashes': original_features[0]['feature_bytes_sha256'],
            'readout': replay_unmodified(args.out, artifacts, original_features[0]['feature_bytes_sha256'], diagnostics)}
        original.publish(args.out / 'unmodified-audit.json', unmodified_audit)
        phase('both_unmodified_comparisons_durable_before_probes')
        for route in ROUTES:
            probe = torch.compile(make_probe(torch, module, generator, wrappers.get(route)), **original.OPTIONS)
            stages = probe(**condition)
            artifacts['probe_' + route] = save_arrays(args.out / ('probe_' + route + '.npz'), stages)
            calls.append('probe_' + route)
            phase('probe_' + route + '_saved')
    payload = {'artifacts': artifacts, 'original_feature_hashes': original_features[0]['feature_bytes_sha256'],
        'packed_input_hashes': packed_hashes, 'parameter_audit_sha256': sha(args.out / 'parameter_audit.json')}
    result = replay(args.out, payload, diagnostics)
    planner.verify_sources(root, plan['sources'])
    for ref in request['sources'].values():
        checked(root, ref)
    verify_loaded_modules(runtime, parent['sources']['model']['runtime_sources'])
    if sha(args.request) != args.request_sha256 or sha(args.authorization_file) != authority_hash or sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('diagnostic authority/request/source changed during execution')
    receipt = {'status': 'complete_numerical_diagnostic', 'queued_job_id': args.queued_job_id,
        'request_file_sha256': args.request_sha256, 'source_bindings': request['sources'], 'qids': qids,
        'protocol': protocol(), 'environment': parent['environment'], 'byteorder': sys.byteorder,
        'checkpoint_bindings': {key: plan['sources'][key] for key in ('inverse_checkpoint', 'generator_checkpoint')},
        'runtime_inventory_sha256': digest(parent['sources']['model']['runtime_sources']),
        'authority_source': {'path': str(args.authorization_file.resolve()), 'sha256': authority_hash},
        'calls': ['inverse'] + calls, 'packed_input_hashes': packed_hashes,
        'original_parameter_identity': 'Unattested: original parameter byte hashes were not recorded; initialization procedure reproduced',
        'parameter_audit_sha256': sha(args.out / 'parameter_audit.json'),
        'unmodified_audit_sha256': sha(args.out / 'unmodified-audit.json'), 'elapsed_seconds': time.monotonic() - started,
        'fallback': 'forbidden', 'no_model_training': True,
        'reproduction_settings': {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'device': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
            'native_bf16_supported': torch.cuda.is_bf16_supported(including_emulation=False),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled(),
            'cache_environment': {name: os.environ.get(name) for name in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR',
                'TORCHINDUCTOR_FORCE_DISABLE_CACHES', 'TORCHINDUCTOR_FX_GRAPH_CACHE', 'TORCHINDUCTOR_COMPILE_THREADS')},
            'scope': 'Descriptive current settings; original kernel/cache identity unproven'}}
    original.publish(args.out / 'diagnostic_bundle.json', {**payload, 'receipt': receipt, 'readout': result})
    phase('complete_numerical_diagnostic')
    return receipt


def audit(args):
    fresh()
    if sha(args.request) != args.request_sha256:
        raise ValueError('exact diagnostic request SHA required')
    root, request = args.source_root.resolve(), read(args.request)
    _, plan, parent, original_features, qids = validate_original_bindings(root, request)
    if checked(root, request['sources']['consumer']).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('executing audit differs from frozen diagnostic consumer')
    diagnostics = load(root, request['sources']['diagnostics'], '_zero_audit_diagnostics')
    bundle = read(args.out / 'diagnostic_bundle.json')
    receipt = bundle['receipt']
    expected_calls = ['inverse'] + ['unmodified_' + route for route in ROUTES] + ['probe_' + route for route in ROUTES]
    if (receipt['status'] != 'complete_numerical_diagnostic' or receipt['calls'] != expected_calls
            or receipt['request_file_sha256'] != args.request_sha256 or receipt['source_bindings'] != request['sources']
            or receipt['protocol'] != protocol() or receipt['qids'] != qids or receipt['environment'] != parent['environment']
            or receipt['runtime_inventory_sha256'] != digest(parent['sources']['model']['runtime_sources'])
            or receipt['checkpoint_bindings'] != {key: plan['sources'][key] for key in ('inverse_checkpoint', 'generator_checkpoint')}
            or bundle['original_feature_hashes'] != original_features[0]['feature_bytes_sha256']
            or bundle['packed_input_hashes'] != receipt['packed_input_hashes']
            or bundle['parameter_audit_sha256'] != receipt['parameter_audit_sha256']
            or sha(args.out / 'parameter_audit.json') != receipt['parameter_audit_sha256']
            or sha(args.out / 'unmodified-audit.json') != receipt['unmodified_audit_sha256']
            or not 0 < receipt['elapsed_seconds'] < 300 or receipt['fallback'] != 'forbidden' or not receipt['no_model_training']):
        raise ValueError('diagnostic receipt bindings/accounting differ')
    if receipt['byteorder'] != sys.byteorder:
        raise ValueError('native byteorder differs')
    authority = read(checked(root, receipt['authority_source']))
    audit_args = argparse.Namespace(queued_job_id=receipt['queued_job_id'], request_sha256=args.request_sha256)
    validate_authority(authority, audit_args)
    if args.queued_job_id is not None and args.queued_job_id != receipt['queued_job_id']:
        raise ValueError('actual diagnostic job differs')
    unmodified_audit = read(args.out / 'unmodified-audit.json')
    if replay_unmodified(args.out, unmodified_audit['artifacts'], original_features[0]['feature_bytes_sha256'], diagnostics) != unmodified_audit['readout']:
        raise ValueError('pure CPU pre-probe audit replay differs')
    if replay(args.out, bundle, diagnostics) != bundle['readout']:
        raise ValueError('pure CPU numerical replay differs')
    fresh()
    result = {'status': 'CPU_diagnostic_replay_passed', 'queued_job_id': receipt['queued_job_id'], 'model_calls': 0,
        'bundle_sha256': sha(args.out / 'diagnostic_bundle.json')}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'request', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--authorization-file', type=Path)
    parser.add_argument('--queued-job-id', type=int)
    parser.add_argument('--execution-authorized', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.audit_only:
        audit(args)
    else:
        if args.authorization_file is None:
            parser.error('--authorization-file required')
        execute(args)


if __name__ == '__main__':
    main()
