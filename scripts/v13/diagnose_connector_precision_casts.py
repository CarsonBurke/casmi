#!/usr/bin/env python3
"""Distinct source-bound compiled precision-policy diagnostic on saved14112 inputs."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

SCHEMA = 'connector-precision-casts-diagnostic-v1'
ROUTES = ('U', 'direct', 'pooled')
PINS = {'parent_consumer': 'db34981ecdd19f83c47875d4c23501e6ed777be702d27f2970404459b574b4e1',
    'parent_request': 'be65ba17a8a20d2410a41b3e026346ea834b9ab30b4892038978df9cfc595624',
    'parent_bundle': '76f605adcb96504af8134bfc3aa5ef9c94bbbcb5192f68d1e5bc9abce83e3b13',
    'parent_terminal': 'e506ccd1a8ac7754dbec3b95f5d4693cceb9d392ecd6e4404c4706aa08533447',
    'parent_authority': '2854c44135aca583d353f0d962917bcf4cf848054e8b980ffce39fde951828b9',
    'parent_parameter_audit': '2339ed1f1a6061615082715d23a012f135950fb7ce4df093ae3824caebff6db5',
    'model': 'f297504b04f98e0e3813f46319cd18a4ed142141eac5c8213ef1f388aa935b99',
    'diagnostics': '92f5a7f71d20c19cef82c2c9b0ab73db1e00dd3f64ad9b7ae50f2d8a722346ba',
    'inductor_config': '9171c2ed249e13a19a2ae22dba0db14f3c4fe11762108f87c8a4e85f96945b0a',
    'inductor_triton': '7b924a88fe94374dc0dc33b5e6a592c52034f1180c85a9baf70c3e07d0cd0aaf',
    'generator_checkpoint': 'cd5fa83e414ada04a758c8465b3577c2209083f635056a180d004a20216fc9f3'}
CONTROLLED_SETTINGS = ('torch', 'cuda', 'device', 'capability', 'native_bf16_supported',
    'float32_matmul_precision', 'matmul_allow_tf32', 'cudnn_allow_tf32', 'deterministic_algorithms_enabled')
CACHE_ENVIRONMENT = ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_FORCE_DISABLE_CACHES',
    'TORCHINDUCTOR_FX_GRAPH_CACHE', 'TORCHINDUCTOR_COMPILE_THREADS')
PLAN_SHA = '91b52478c8f57587642b26948ffb99cf7e8509466169eaa37317a1734a311c12'
INPUTS = {'u': ('torch.float32', [64, 512]), 'raw_condition': ('torch.float32', [64, 384]),
    'peak_states': ('torch.float32', [64, 128, 384]), 'peak_mask': ('torch.bool', [64, 128]),
    'heavy': ('torch.float32', [64, 15]), 'hydrogen': ('torch.int64', [64]), 'mass': ('torch.float32', [64])}


def protocol():
    return {'schema': SCHEMA, 'parent': 'Completed14112 numerical diagnostic; failed14095 remains immutable',
        'inputs': 'Exactly all7 native condition_inputs arrays from14112, same64 train sanity queries; native bytes/dtype/shape/strides/storageoffset verified',
        'initialization': 'Original torch.manual_seed0; direct CPU constructor→CUDA then pooled CPU constructor→CUDA; copy direct state; both parameter digests MUST match14112; wrapper.trainingTrue/generator.eval/no_grad',
        'policy_snapshot_fields': ['emulate_precision_casts', 'eager_numerics_use_pytorch_libdevice'],
        'policy_snapshot_scope': 'Installed config metadata; eager_numerics.use_pytorch_libdevice is the explicit namespace field, not an attestation of generated kernels',
        'policy': {'emulate_precision_casts': True, 'scope': 'Per-process Inductor config.patch during compilation and all3calls; also changes libdevice and floating-point fusion policy, so no unique cast-elision causal claim'},
        'compilation': {'fullgraph': True, 'dynamic': True, 'backend': 'inductor', 'mode': 'default'},
        'precision': 'native CUDA BF16 autocast; no eager/CPU/alternate-precision fallback',
        'controlled_settings': list(CONTROLLED_SETTINGS),
        'settings_admission': 'All controlled settings equal recorded14112 values before encoder calls; cache environment descriptive only',
        'routes': list(ROUTES), 'explicit_encoder_entry_calls': 3,
        'count_scope': 'Internal compile/capture/warmup work charged to same finite cap',
        'forecast': 'BOTH strict direct and pooled memories exactly equal strictU, all native dtypes/masks equal and all memories finite',
        'old_policy_attestation': 'Installed default and new pre-patch value do not attest effective14112 policy or original kernels',
        'comparators': 'Each strict route versus its corresponding archived14112 uninstrumented route; strictU change is a production-reference change',
        'scope': 'A policy-bundle intervention only; no unique mechanism attribution, scientific scoring result, deployment proof, old-scorer restoration or permission to resume14095',
        'budget': {'total_wall_cap_seconds': 120, 'external_group_guard_seconds': 110, 'max_attempts': 1,
            'max_parallel_runs': 1, 'priority': 0, 'startup_failures_count': True, 'retry_or_budget_reset': False},
        'forbidden': ['inverse', 'source_census', 'new_queries', 'probes', 'backward', 'fit', 'decoder', 'optimizer', 'config_grid', 'retry']}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(root, ref):
    path = root / ref['path']
    if sha(path) != ref['sha256']:
        raise ValueError('changed bound source: ' + str(path))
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


def validate_authority(authority, args):
    if type(args.queued_job_id) is not int or args.queued_job_id <= 0 or args.queued_job_id in (13934, 14081, 14085, 14094, 14095, 14112, 14116):
        raise ValueError('distinct actual new precision diagnostic job required')
    expected = {'execution_request_file_sha256': args.request_sha256, 'plan_file_sha256': PLAN_SHA,
        'consumer_sha256': sha(Path(__file__)), 'queued_job_id': args.queued_job_id,
        **{k: v for k, v in protocol()['budget'].items() if k not in ('startup_failures_count', 'retry_or_budget_reset')},
        'execution_authorized': True, 'group_guard_admitted': True}
    if any(authority.get(k) != v or type(authority.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError('finite source-bound precision diagnostic authority differs')


def validate_input_layout(artifact, arrays):
    if set(artifact['tensors']) != set(INPUTS) or set(arrays) != set(INPUTS):
        raise ValueError('all7 saved condition inputs required')
    for name, (dtype, shape) in INPUTS.items():
        meta, value = artifact['tensors'][name], arrays[name]
        expected_strides, product = [], 1
        for dimension in reversed(shape):
            expected_strides.insert(0, product)
            product *= dimension
        if (meta['native_dtype'] != dtype or meta['shape'] != shape or list(value.shape) != shape
                or meta['source_strides'] != expected_strides or meta['source_storage_offset'] != 0
                or meta['source_contiguous'] is not True):
            raise ValueError('saved native input layout differs: ' + name)


def validate_controlled_settings(current, parent_settings):
    expected = {name: parent_settings[name] for name in CONTROLLED_SETTINGS}
    if current != expected or current.get('native_bf16_supported') is not True:
        raise ValueError('controlled runtime settings differ from recorded14112/nativeBF16')


def validate_parameter_identity(actual, parent):
    for arm in ('direct', 'pooled'):
        if (actual[arm]['parameter_hashes'] != parent[arm]['parameter_hashes']
                or actual[arm]['training'] is not True or actual[arm]['generator_training'] is not False):
            raise ValueError('initial connector bytes/construction flags differ from14112: ' + arm)


def parent_context(root, request):
    if request.get('schema') != SCHEMA or request.get('protocol') != protocol():
        raise ValueError('distinct frozen precision diagnostic protocol required')
    for name, pin in PINS.items():
        if request['sources'][name]['sha256'] != pin:
            raise ValueError('wrong completed14112/source policy binding: ' + name)
    for ref in request['sources'].values():
        checked(root, ref)
    parent = load(root, request['sources']['parent_consumer'], '_precision_parent')
    bundle = read(checked(root, request['sources']['parent_bundle']))
    old_request = read(checked(root, request['sources']['parent_request']))
    if (bundle['receipt']['queued_job_id'] != 14112 or bundle['receipt']['qids'] != list(range(64)) or old_request['sources']['consumer'] != request['sources']['parent_consumer']
            or old_request['sources']['model'] != request['sources']['model'] or old_request['sources']['diagnostics'] != request['sources']['diagnostics']
            or bundle['receipt']['authority_source']['sha256'] != request['sources']['parent_authority']['sha256']):
        raise ValueError('completed parent request/bundle/model/authority lineage differs')
    terminal = read(checked(root, request['sources']['parent_terminal']))
    if terminal['id'] != 14112 or terminal['state'] != 'succeeded' or terminal['attemptCount'] != 1 or terminal['attempts'][0]['exitCode'] != 0:
        raise ValueError('completed single-attempt14112 required')
    parent_plan = read(parent.checked(root, old_request['sources']['plan']))
    if request['sources']['generator_checkpoint'] != parent_plan['sources']['generator_checkpoint']:
        raise ValueError('loaded generator checkpoint binding differs from parent plan')
    parent_out = checked(root, request['sources']['parent_bundle']).parent
    parent.audit(argparse.Namespace(source_root=root, request=checked(root, request['sources']['parent_request']),
        request_sha256=PINS['parent_request'], out=parent_out, queued_job_id=14112))
    condition = parent.read_arrays(parent_out, bundle['artifacts']['condition_inputs'])
    validate_input_layout(bundle['artifacts']['condition_inputs'], condition)
    if sha(parent_out / 'parameter_audit.json') != request['sources']['parent_parameter_audit']['sha256']:
        raise ValueError('initial14112 parameter bytes audit differs')
    return parent, bundle, old_request, parent_out, condition


def preflight(args):
    fresh()
    if not sys.dont_write_bytecode or not args.execution_authorized or sha(args.request) != args.request_sha256:
        raise ValueError('python -B, frozen request and explicit authority required')
    root, request = args.source_root.resolve(), read(args.request)
    validate_authority(read(args.authorization_file), args)
    context = parent_context(root, request)
    if checked(root, request['sources']['consumer']).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('executing source differs from frozen consumer')
    protected = [args.request.parent.resolve()] + [checked(root, ref).parent.resolve() for ref in request['sources'].values()]
    if args.out.exists() or any(args.out.resolve().is_relative_to(path) for path in protected):
        raise ValueError('fresh output outside original source/result packets required')
    fresh()
    return request, context


def compare(parent, diagnostics, first_artifact, first_arrays, second_artifact, second_arrays):
    first_meta, second_meta = first_artifact['tensors'], second_artifact['tensors']
    value = parent.compare_arrays(diagnostics, first_arrays['memory'], second_arrays['memory'], first_arrays['mask'], second_arrays['mask'],
        {'original_memory': first_meta['memory']['native_dtype'], 'adapted_memory': second_meta['memory']['native_dtype'],
            'original_mask': first_meta['mask']['native_dtype'], 'adapted_mask': second_meta['mask']['native_dtype']})
    value['dtype_exact'] = value['dtypes']['original_memory'] == value['dtypes']['adapted_memory'] and value['dtypes']['original_mask'] == value['dtypes']['adapted_mask']
    value['finite_exact'] = value['gate_memory_exact'] and value['gate_mask_exact'] and value['dtype_exact'] and value['finite']['original_memory'] and value['finite']['adapted_memory']
    return value


def precision_policy_snapshot(config):
    """Read installed Inductor metadata without tensors, compilation or CUDA use."""
    value = {'emulate_precision_casts': config.emulate_precision_casts,
        'eager_numerics_use_pytorch_libdevice': config.eager_numerics.use_pytorch_libdevice}
    if any(type(setting) is not bool for setting in value.values()):
        raise ValueError('installed precision policy metadata must be boolean')
    return value


def qualify(args):
    """Exercise actual frozen entrypoint admission and installed API without a model."""
    preflight(args)
    import torch
    import torch._inductor.config as config

    if torch.cuda.is_initialized():
        raise ValueError('CPU qualification must not initialize CUDA')
    before = precision_policy_snapshot(config)
    with config.patch({'emulate_precision_casts': True}):
        active = precision_policy_snapshot(config)
        if active['emulate_precision_casts'] is not True:
            raise ValueError('installed policy patch failed')
    if precision_policy_snapshot(config) != before or torch.cuda.is_initialized():
        raise ValueError('installed policy restoration/no-CUDA contract failed')
    print(json.dumps({'status': 'CPU_actual_entrypoint_qualification_passed',
        'before': before, 'active': active, 'CUDA_initialized': False,
        'model_calls': 0, 'request_sha256': args.request_sha256}), flush=True)


def validate_policy_audit(policy, receipt):
    expected = {'before': receipt['policy_before'], 'active': receipt['policy_active'],
        'scope': protocol()['policy']['scope'], 'compilation': protocol()['compilation'],
        'controlled_settings': receipt['controlled_settings'], 'cache_environment': receipt['cache_environment']}
    fields = set(protocol()['policy_snapshot_fields'])
    if (policy != expected or any(set(policy[name]) != fields for name in ('before', 'active'))
            or policy['active'].get('emulate_precision_casts') is not True):
        raise ValueError('durable pre-model precision policy audit differs')


def replay(out, payload, parent, diagnostics, parent_out, parent_bundle):
    artifacts = payload['artifacts']
    if set(artifacts) != set(ROUTES):
        raise ValueError('exact3 strict encoder route artifacts required')
    arrays = {route: parent.read_arrays(out, artifact) for route, artifact in artifacts.items()}
    within, versus = {}, {}
    for route in ROUTES:
        if set(arrays[route]) != {'memory', 'mask'}:
            raise ValueError('complete memory/mask output required')
        old_artifact = parent_bundle['artifacts']['unmodified_' + route]
        old_arrays = parent.read_arrays(parent_out, old_artifact)
        versus[route] = compare(parent, diagnostics, old_artifact, old_arrays, artifacts[route], arrays[route])
        if route != 'U':
            within[route] = compare(parent, diagnostics, artifacts['U'], arrays['U'], artifacts[route], arrays[route])
    return {'within_strict': within, 'each_strict_versus_14112_native': versus,
        'forecast_both_strict_heads_finite_exact_equal_strict_U': all(v['finite_exact'] for v in within.values()),
        'strict_U_production_reference_changed': not versus['U']['finite_exact'],
        'scope': protocol()['scope'], 'policy_bundle': protocol()['policy']}


def execute(args):
    started = time.monotonic()
    request, context = preflight(args)
    parent, parent_bundle, parent_request, parent_out, arrays = context
    root = args.source_root.resolve()
    authority_sha = sha(args.authorization_file)
    original = parent.load(root, parent_request['sources']['original_runtime'], '_precision_original')
    diagnostics = load(root, request['sources']['diagnostics'], '_precision_diagnostics')
    args.out.mkdir(parents=True, exist_ok=False)
    original.publish(args.out / 'parent-admission.json', {'status': 'parent14112_CPU_audit_passed', 'parent_bundle_sha256': PINS['parent_bundle'],
        'request_file_sha256': args.request_sha256, 'queued_job_id': args.queued_job_id, 'elapsed_seconds': time.monotonic() - started})
    print(json.dumps({'phase': 'parent14112_CPU_audit_and_inputs_admitted', 'elapsed_seconds': time.monotonic() - started}), flush=True)
    lineage = read(parent.checked(root, parent_request['sources']['parent_request']))
    runtime = root / lineage['sources']['model']['runtime_root']
    sys.path.insert(0, str(runtime / 'src'))
    import torch
    import torch._inductor.config as inductor_config

    from casmi.denovo.alignment_packet import verify_loaded_modules
    from casmi.denovo.condition_factorial import initialize_cuda
    from casmi.denovo.evaluate import load_generator

    initialize_cuda()
    torch._dynamo.config.suppress_errors = False
    verify_loaded_modules(runtime, lineage['sources']['model']['runtime_sources'])
    module = load(root, request['sources']['model'], '_precision_connector_model')
    generator, vocab, _ = load_generator(checked(root, request['sources']['generator_checkpoint']),
        (root / lineage['vocabulary']['source']['path']).parent)
    numerical = parent.load(root, lineage['sources']['numerical_consumer'], '_precision_numerical')
    helper = parent.load(root, lineage['sources']['likelihood_helper'], '_precision_helper')
    original.validate_generator_config(vars(generator.config), numerical.validate_lineage(root,
        read(parent.checked(root, lineage['sources']['parent_request'])), helper))
    if list(vocab.tokens) != lineage['vocabulary']['tokens'] or vocab.atoms().astype(int).tolist() != lineage['vocabulary']['atoms']:
        raise ValueError('exact original generator vocabulary required')
    generator.requires_grad_(False).eval()
    torch.manual_seed(0)
    direct = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('direct')).to('cuda')
    pooled = module.FrozenGeneratorConnector(generator, module.ConnectorConfig('pooled')).to('cuda')
    pooled.connector.load_state_dict(copy.deepcopy(direct.connector.state_dict()))
    wrappers = {'direct': direct, 'pooled': pooled}
    parameters = {arm: {'parameter_hashes': {name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for name, value in wrapper.connector.state_dict().items()}, 'training': wrapper.training, 'generator_training': generator.training}
        for arm, wrapper in wrappers.items()}
    original.publish(args.out / 'parameter_audit.json', parameters)
    validate_parameter_identity(parameters, read(parent.checked(root, request['sources']['parent_parameter_audit'])))
    condition = {name: torch.from_numpy(value).to('cuda') for name, value in arrays.items()}
    for name, tensor in condition.items():
        meta = parent_bundle['artifacts']['condition_inputs']['tensors'][name]
        if (str(tensor.dtype) != meta['native_dtype'] or list(tensor.shape) != meta['shape']
                or list(tensor.stride()) != meta['source_strides'] or tensor.storage_offset() != meta['source_storage_offset']):
            raise ValueError('restored CUDA native input layout differs: ' + name)
    condition_artifact = parent.save_arrays(args.out / 'restored_condition_inputs.npz', condition)
    for name, meta in condition_artifact['tensors'].items():
        if meta != parent_bundle['artifacts']['condition_inputs']['tensors'][name]:
            raise ValueError('restored CUDA native input bytes/layout differ: ' + name)
    settings = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(),
        'capability': list(torch.cuda.get_device_capability()), 'native_bf16_supported': torch.cuda.is_bf16_supported(including_emulation=False),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled()}
    validate_controlled_settings(settings, parent_bundle['receipt']['reproduction_settings'])
    cache_environment = {name: os.environ.get(name) for name in CACHE_ENVIRONMENT}
    before = precision_policy_snapshot(inductor_config)
    artifacts, calls = {}, []
    with inductor_config.patch({'emulate_precision_casts': True}):
        active = precision_policy_snapshot(inductor_config)
        if active['emulate_precision_casts'] is not True:
            raise ValueError('strict process precision policy not active before lazy compilation')
        original.publish(args.out / 'active-policy-before-model.json', {'before': before, 'active': active,
            'scope': protocol()['policy']['scope'], 'compilation': protocol()['compilation'],
            'controlled_settings': settings, 'cache_environment': cache_environment})
        compiled = {'U': torch.compile(generator.encode, **protocol()['compilation']),
            **{arm: torch.compile(wrapper.encode, **protocol()['compilation']) for arm, wrapper in wrappers.items()}}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for route in ROUTES:
                if route == 'U':
                    memory, mask = compiled[route](embedding=condition['u'], heavy=condition['heavy'], hydrogen=condition['hydrogen'], mass=condition['mass'])
                else:
                    memory, mask = compiled[route](**condition)
                artifacts[route] = parent.save_arrays(args.out / ('strict_' + route + '.npz'), {'memory': memory, 'mask': mask})
                calls.append(route)
                original.publish(args.out / ('strict_' + route + '_artifact.json'), artifacts[route])
                print(json.dumps({'phase': 'strict_' + route + '_saved', 'elapsed_seconds': time.monotonic() - started}), flush=True)
    payload = {'artifacts': artifacts}
    result = replay(args.out, payload, parent, diagnostics, parent_out, parent_bundle)
    for ref in request['sources'].values():
        checked(root, ref)
    verify_loaded_modules(runtime, lineage['sources']['model']['runtime_sources'])
    if sha(args.request) != args.request_sha256 or sha(args.authorization_file) != authority_sha or sha(Path(__file__)) != request['sources']['consumer']['sha256']:
        raise ValueError('precision diagnostic request/source/authority changed')
    receipt = {'status': 'complete_precision_policy_diagnostic', 'queued_job_id': args.queued_job_id,
        'request_file_sha256': args.request_sha256, 'source_bindings': request['sources'], 'protocol': protocol(),
        'parent_bundle_sha256': PINS['parent_bundle'], 'qids': list(range(64)), 'calls': calls,
        'controlled_settings': settings, 'cache_environment': cache_environment, 'policy_before': before, 'policy_active': active,
        'condition_artifact': condition_artifact, 'initial_parameters_match14112': True,
        'parameter_audit_sha256': sha(args.out / 'parameter_audit.json'),
        'policy_audit_sha256': sha(args.out / 'active-policy-before-model.json'),
        'authority_source': {'path': str(args.authorization_file.resolve()), 'sha256': authority_sha},
        'elapsed_seconds': time.monotonic() - started, 'environment': lineage['environment'],
        'device': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'name': torch.cuda.get_device_name(),
            'capability': list(torch.cuda.get_device_capability()), 'native_bf16': torch.cuda.is_bf16_supported(including_emulation=False)},
        'fallback': 'forbidden', 'inverse_calls': 0, 'no_training': True}
    original.publish(args.out / 'precision_policy_bundle.json', {**payload, 'receipt': receipt, 'readout': result})
    return receipt


def audit(args):
    fresh()
    if sha(args.request) != args.request_sha256:
        raise ValueError('frozen precision diagnostic request SHA required')
    root, request = args.source_root.resolve(), read(args.request)
    parent, parent_bundle, _, parent_out, _ = parent_context(root, request)
    if checked(root, request['sources']['consumer']).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('audit source differs from frozen consumer')
    diagnostics = load(root, request['sources']['diagnostics'], '_precision_audit_diagnostics')
    payload = read(args.out / 'precision_policy_bundle.json')
    receipt = payload['receipt']
    expected = {'status': 'complete_precision_policy_diagnostic', 'request_file_sha256': args.request_sha256,
        'source_bindings': request['sources'], 'protocol': protocol(), 'parent_bundle_sha256': PINS['parent_bundle'],
        'calls': list(ROUTES), 'qids': list(range(64)), 'environment': parent_bundle['receipt']['environment'], 'initial_parameters_match14112': True, 'fallback': 'forbidden', 'inverse_calls': 0, 'no_training': True}
    if any(receipt.get(k) != value for k, value in expected.items()) or not 0 < receipt['elapsed_seconds'] < 120 or receipt['policy_active']['emulate_precision_casts'] is not True:
        raise ValueError('finite source-bound precision diagnostic receipt differs')
    validate_controlled_settings(receipt['controlled_settings'], parent_bundle['receipt']['reproduction_settings'])
    if receipt['device'].get('native_bf16') is not True:
        raise ValueError('native BF16 receipt admission missing')
    if args.queued_job_id is not None and args.queued_job_id != receipt['queued_job_id']:
        raise ValueError('actual precision diagnostic job differs')
    validate_authority(read(checked(root, receipt['authority_source'])), argparse.Namespace(queued_job_id=receipt['queued_job_id'], request_sha256=args.request_sha256))
    if sha(args.out / 'active-policy-before-model.json') != receipt['policy_audit_sha256']:
        raise ValueError('durable pre-model policy artifact changed')
    validate_policy_audit(read(args.out / 'active-policy-before-model.json'), receipt)
    restored = parent.read_arrays(args.out, receipt['condition_artifact'])
    validate_input_layout(receipt['condition_artifact'], restored)
    if receipt['condition_artifact']['tensors'] != parent_bundle['artifacts']['condition_inputs']['tensors']:
        raise ValueError('restored exact7 native inputs differ from parent')
    if sha(args.out / 'parameter_audit.json') != receipt['parameter_audit_sha256']:
        raise ValueError('parameter audit artifact changed')
    validate_parameter_identity(read(args.out / 'parameter_audit.json'), read(parent.checked(root, request['sources']['parent_parameter_audit'])))
    if replay(args.out, payload, parent, diagnostics, parent_out, parent_bundle) != payload['readout']:
        raise ValueError('pure CPU strict-policy readout differs')
    fresh()
    result = {'status': 'CPU_precision_policy_replay_passed', 'queued_job_id': receipt['queued_job_id'], 'model_calls': 0,
        'bundle_sha256': sha(args.out / 'precision_policy_bundle.json')}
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--qualify-only', action='store_true')
    args = parser.parse_args()
    if args.audit_only:
        audit(args)
    else:
        if args.authorization_file is None:
            parser.error('--authorization-file required')
        if args.qualify_only:
            qualify(args)
        else:
            execute(args)


if __name__ == '__main__':
    main()
