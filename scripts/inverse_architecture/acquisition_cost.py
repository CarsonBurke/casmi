"""Prospectively bound real-data acquisition readout cost windows, exclusively via mlq."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch

ARMS = ('set', 'independent', 'scalar')


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workflow_module():
    spec = importlib.util.spec_from_file_location('cost_workflow', Path(__file__).with_name('acquisitions.py'))
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    return workflow


def file_identity(evidence):
    result = {}
    for path in sorted(evidence.glob('*.npy')):
        stat = path.stat()
        result[path.name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
    return result


def binding(args, workflow):
    manifest = json.loads(args.manifest.read_text())
    return {'evidence': manifest['evidence_sha256'], 'recipe': digest(args.recipe),
            'manifest': digest(args.manifest), 'source': workflow.source_binding(),
            'resource_policy': manifest['resource_policy'], 'cost_protocol': digest(args.protocol)}


def group_record(group):
    qid, rows, split, cell, positive = group
    return {'qid': qid, 'rows': rows.tolist(), 'split': split, 'cell': cell, 'positive': positive.tolist()}


def prepare(args, workflow):
    started = time.monotonic()
    progress_path = args.out / 'prepare-progress.json'
    old = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    current_binding = binding(args, workflow)
    if old and old['binding'] != current_binding:
        raise ValueError('preparation source/input/protocol changed')
    result = {'complete': False, 'binding': current_binding, 'phase': 'full_evidence_validation',
              'normalization_cursor': old.get('normalization_cursor', 0),
              'seconds_total': old.get('seconds_total', 0.)}
    atomic(progress_path, result)
    original_file_identity = file_identity(args.evidence)
    data, groups, _ = workflow.load_evidence(args.evidence, args.manifest, True)
    result['phase'] = 'full_train_normalization'
    atomic(progress_path, result)
    train = [g for g in groups if g[2] == 'train']
    dev = [g for g in groups if g[2] == 'development']
    features = data['features']
    normalization_path = args.out / 'normalization-progress.npz'
    if normalization_path.exists():
        with np.load(normalization_path) as normalization:
            total, squares = normalization['total'], normalization['squares']
            count, cursor = int(normalization['count']), int(normalization['cursor'])
            if str(normalization['binding']) != json.dumps(current_binding, sort_keys=True):
                raise ValueError('normalization checkpoint source/input binding differs')
    else:
        total = np.zeros(features.shape[-1], np.float64)
        squares = np.zeros_like(total)
        count, cursor = 0, 0
    for index in range(cursor, len(train)):
        rows = train[index][1]
        acquisitions = int(data['valid'][rows[0]].sum())
        values = features.take(rows, acquisitions).reshape(-1, features.shape[-1]).astype(np.float64)
        total += values.sum(0)
        squares += np.square(values).sum(0)
        count += len(values)
        if (index + 1) % 5000 == 0 or index + 1 == len(train):
            temporary = normalization_path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez(stream, total=total, squares=squares, count=count, cursor=index + 1,
                         binding=json.dumps(current_binding, sort_keys=True))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(normalization_path)
            descriptor = os.open(normalization_path.parent, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            result['normalization_cursor'] = index + 1
            result['seconds_total'] = old.get('seconds_total', 0.) + time.monotonic() - started
            atomic(progress_path, result)
            if time.monotonic() - started > args.session_minutes * 60:
                print(json.dumps(result))
                return
    mean = (total / count).astype(np.float32)
    std = np.sqrt(np.maximum(squares / count - np.square(total / count), 0)).astype(np.float32)
    std[std == 0] = 1
    protocol = json.loads(args.protocol.read_text())
    recipe = json.loads(args.recipe.read_text())
    bq = recipe['batch_queries']
    if bq != protocol['train_batch_queries']:
        raise ValueError('cost batch query count differs from quality recipe')
    order = np.random.default_rng(2026).permutation(len(train))
    batches = [[group_record(train[i]) for i in order[start:start + bq]]
               for start in range(0, protocol['train_batches'] * bq, bq)]
    cells = sorted(recipe['selection_weights'])
    largest = max(dev, key=lambda g: (int(data['valid'][g[1][0]].sum()) if len(g[1]) else 0,
                                     len(g[1])))
    per_cell = {}
    for cell in cells:
        candidates = [g for g in dev if g[3] == cell]
        if largest[3] == cell:
            candidates = [largest] + [g for g in candidates if g[0] != largest[0]]
        per_cell[cell] = candidates[:protocol['evaluation_queries'] // len(cells)]
    evaluation = [group_record(per_cell[cell][index]) for index in range(8) for cell in cells]
    train_capacity = max(len(g[1]) for g in train)
    train_acquisitions = max(int(data['valid'][g[1][0]].sum()) for g in train)
    capacity = max(len(g[1]) for g in groups)
    if [bq * train_capacity, train_acquisitions, features.shape[-1]] != protocol['train_shape']:
        raise ValueError('real training shape differs from prospective contract')
    if [capacity, features.shape[1], features.shape[-1]] != protocol['evaluation_shape']:
        raise ValueError('real evaluation shape differs from prospective contract')
    if len({g['qid'] for batch in batches for g in batch}) != protocol['train_batches'] * bq:
        raise ValueError('training cost window repeats a query')
    if len(evaluation) != protocol['evaluation_queries'] or largest[0] not in {g['qid'] for g in evaluation}:
        raise ValueError('evaluation window incomplete or lacks largest query')
    prepared = {'binding': current_binding, 'file_identity': file_identity(args.evidence),
                'train': batches, 'evaluation': evaluation, 'mean': mean.tolist(), 'std': std.tolist(),
                'capacity': capacity, 'train_capacity': train_capacity, 'train_acquisitions': train_acquisitions,
                'evaluation_acquisitions': features.shape[1], 'steps_per_epoch': math.ceil(len(train) / bq),
                'prepare_seconds_total': old.get('seconds_total', 0.) + time.monotonic() - started,
                'largest_development_qid': largest[0], 'normalization_observations': count}
    if binding(args, workflow) != current_binding or file_identity(args.evidence) != original_file_identity:
        raise ValueError('preparation input/source changed while computing normalization')
    if args.reference_prepared is not None:
        reference_bytes = args.reference_prepared.read_bytes()
        reference_digest = hashlib.sha256(reference_bytes).hexdigest()
        if reference_digest != protocol['reference_prepared_sha256']:
            raise ValueError('reference preparation changed')
        reference = json.loads(reference_bytes)
        fields = ('train', 'evaluation', 'mean', 'std', 'capacity', 'train_capacity', 'train_acquisitions',
                  'evaluation_acquisitions', 'steps_per_epoch', 'largest_development_qid', 'normalization_observations')
        if any(prepared[field] != reference[field] for field in fields):
            raise ValueError('reconstructed full normalizer/window identities differ from original preparation')
        prepared['reconstruction_reference_sha256'] = reference_digest
    atomic(args.out / 'prepared.json', prepared)
    result.update(complete=True, phase='complete', seconds_total=prepared['prepare_seconds_total'])
    atomic(progress_path, result)
    print(json.dumps({'complete': True, 'seconds_total': prepared['prepare_seconds_total']}))


def profile(args, workflow):
    started = time.monotonic()
    result_path = args.out / (args.phase + '.json')
    prepared_path = args.out / 'prepared.json'
    prepared_bytes = prepared_path.read_bytes()
    prepared = json.loads(prepared_bytes)
    prepared_digest = hashlib.sha256(prepared_bytes).hexdigest()
    bound = binding(args, workflow)
    if prepared['binding'] != bound or file_identity(args.evidence) != prepared['file_identity']:
        raise ValueError('prepared cost data/source/evidence changed')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; no CPU model fallback')
    protocol = json.loads(args.protocol.read_text())
    recipe = json.loads(args.recipe.read_text())
    result = {'complete': False, 'phase': 'startup', 'profile_phase': args.phase, 'binding': bound,
              'prepared_sha256': prepared_digest, 'scope': protocol['scope'],
              'prepare_seconds_total': prepared['prepare_seconds_total'], 'arms': {},
              'warmup_method': protocol['warmup_method'],
              'window_orders': protocol['arm_orders'], 'quality_evidence': False}
    atomic(result_path, result)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    result['runtime'] = {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda, 'device': properties.name,
                         'total_device_memory': properties.total_memory, 'capability': [properties.major, properties.minor],
                         'compiler_threads': os.environ.get('TORCHINDUCTOR_COMPILE_THREADS')}
    features = workflow.PackedFeatures(args.evidence)
    valid = workflow.PackedValid(features)
    mean, std = np.asarray(prepared['mean'], np.float32), np.asarray(prepared['std'], np.float32)
    from casmi.inverse.acquisitions import AcquisitionConfig, AcquisitionReadout, shared_initialization
    torch.manual_seed(2026)
    models = {arm: AcquisitionReadout(AcquisitionConfig(294, width=recipe['width']), arm).cuda() for arm in ARMS}
    shared_initialization(models)
    initial = {arm: {key: value.detach().clone() for key, value in model.state_dict().items()} for arm, model in models.items()}
    compiled, optimizers = {}, {}
    bq = recipe['batch_queries'] if args.phase == 'train' else 1
    capacity = prepared['train_capacity'] if args.phase == 'train' else prepared['capacity']
    acquisitions = prepared['train_acquisitions'] if args.phase == 'train' else prepared['evaluation_acquisitions']
    groups = prepared['train'] if args.phase == 'train' else [[g] for g in prepared['evaluation']]
    keys = np.load(args.evidence / 'candidate_key.npy', mmap_mode='r', allow_pickle=False)
    scores = np.full(len(keys), -np.inf, np.float32)
    evaluation_groups = [(g['qid'], np.asarray(g['rows']), g['split'], g['cell'], np.asarray(g['positive'], bool))
                         for g in prepared['evaluation']]

    def pack(selected):
        row = np.zeros((bq, capacity), np.int64)
        keep = np.zeros_like(row, bool)
        positive = np.zeros_like(row, bool)
        for index, group in enumerate(selected):
            count = len(group['rows'])
            row[index, :count] = group['rows']
            keep[index, :count] = True
            positive[index, :count] = group['positive']
        values = features.take(row, acquisitions)
        vv = valid[row][..., :acquisitions]
        normalized = np.where(vv[..., None], (values - mean) / std, 0)
        x = torch.from_numpy(normalized).cuda(non_blocking=True).flatten(0, 1)
        validity = torch.from_numpy(np.array(vv)).cuda(non_blocking=True)
        keep_tensor = torch.from_numpy(keep).cuda()
        positive_tensor = torch.from_numpy(positive).cuda()
        mask = (validity & keep_tensor[..., None]).flatten(0, 1)
        return x, mask, keep_tensor, positive_tensor

    def iteration(arm, tensors, step):
        x, mask, keep, positive = tensors
        torch.compiler.cudagraph_mark_step_begin()
        if args.phase == 'train':
            opt = optimizers[arm]
            warmup_steps = recipe['warmup_epochs'] * prepared['steps_per_epoch']
            for group in opt.param_groups:
                group['lr'] = recipe['learning_rate'] * (step + 1) / warmup_steps
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = compiled[arm](x, mask).view(bq, capacity).float()
                live = keep.any(1)
                pad = ~live[:, None] & (torch.arange(capacity, device='cuda')[None] == 0)
                loss = ((logits.masked_fill(~(keep | pad), -torch.inf).logsumexp(1) -
                         logits.masked_fill(~(positive | pad), -torch.inf).logsumexp(1)) * live).sum() / live.sum()
            loss.backward()
            opt.step()
            return loss.detach()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            return compiled[arm](x, mask).view(bq, capacity).float()

    resident = pack(groups[0])
    for arm, model in models.items():
        result['phase'] = 'compile_warmup_' + arm
        atomic(result_path, result)
        model.train(args.phase == 'train')
        compiled[arm] = torch.compile(model, fullgraph=True, dynamic=False, mode='reduce-overhead')
        weights = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Linear)}
        optimizers[arm] = torch.optim.AdamW([
            {'params': [p for p in model.parameters() if id(p) in weights], 'weight_decay': recipe['weight_decay']},
            {'params': [p for p in model.parameters() if id(p) not in weights], 'weight_decay': 0.}],
            lr=recipe['learning_rate'], fused=True)
        for step in range(protocol['warmup_iterations']):
            iteration(arm, resident, step)
        torch.cuda.synchronize()
        if time.monotonic() - started > 90:
            return
        result['arms'][arm] = {'shape': [bq * capacity, acquisitions, 294], 'windows': []}
    from torch._dynamo.utils import counters

    def diagnostics():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {'counters': {f'{category}:{key}': int(value) for category, values in counters.items()
                             for key, value in values.items() if isinstance(value, int)},
                'minor_faults': usage.ru_minflt, 'major_faults': usage.ru_majflt}

    def diagnostic_delta(after, before):
        return {'counters': {key: after['counters'].get(key, 0) - before['counters'].get(key, 0)
                             for key in sorted(set(after['counters']) | set(before['counters']))
                             if after['counters'].get(key, 0) != before['counters'].get(key, 0)},
                'minor_faults': after['minor_faults'] - before['minor_faults'],
                'major_faults': after['major_faults'] - before['major_faults']}

    def reset(arm):
        reset_started = time.perf_counter()
        models[arm].load_state_dict(initial[arm])
        for state in optimizers[arm].state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()
        torch.cuda.synchronize()
        return time.perf_counter() - reset_started

    def window(arm):
        total_loss = torch.zeros((), device='cuda')
        torch.cuda.synchronize()
        before = diagnostics()
        begin = time.perf_counter()
        for step, selected in enumerate(groups):
            prediction = iteration(arm, pack(selected), step)
            if args.phase == 'train':
                total_loss.add_(prediction * len(selected))
            else:
                observed = prediction.cpu().numpy()[0]
                group = selected[0]
                if not np.isfinite(observed[:len(group['rows'])]).all():
                    raise FloatingPointError('nonfinite cost-window prediction')
                scores[group['rows']] = observed[:len(group['rows'])]
        if args.phase == 'evaluation':
            workflow.metrics(scores, evaluation_groups, recipe['selection_weights'], keys)
        torch.cuda.synchronize()
        duration = time.perf_counter() - begin
        after = diagnostics()
        finite = [torch.isfinite(p).all() for p in models[arm].parameters()]
        if args.phase == 'train':
            finite.append(torch.isfinite(total_loss))
            for parameter in models[arm].parameters():
                if parameter.grad is None:
                    raise ValueError('missing real training gradient')
                finite.append(torch.isfinite(parameter.grad).all())
        if not bool(torch.stack(finite).all()):
            raise FloatingPointError('nonfinite window loss/gradient/parameters')
        return {'seconds': duration, 'units': len(groups), 'diagnostics': diagnostic_delta(after, before)}

    result['compile_warmup_seconds'] = time.monotonic() - started
    result['optimizer_state_policy'] = 'allocated once during resident warmup/startup; weights and existing moment/step tensors reset outside each wall window'
    result['reset_seconds'] = 0.
    result['reset_seconds_scope'] = 'all resets; warmup resets also included in startup, so do not sum reset_seconds and startup_seconds as disjoint costs'
    result['fresh_input_warmup'] = {}
    for arm in ARMS:
        if time.monotonic() - started > 90:
            atomic(result_path, result)
            return
        result['phase'] = 'fresh_input_warmup_' + arm
        atomic(result_path, result)
        result['reset_seconds'] += reset(arm)
        result['fresh_input_warmup'][arm] = window(arm)
        atomic(result_path, result)
    result['startup_seconds'] = time.monotonic() - started
    for index, arm_order in enumerate(protocol['arm_orders']):
        for arm in arm_order:
            if time.monotonic() - started > 90:
                atomic(result_path, result)
                return
            result['phase'] = f'window_{index}_{arm}'
            atomic(result_path, result)
            result['reset_seconds'] += reset(arm)
            measurement = window(arm)
            measurement.update(window=index, order_index=arm_order.index(arm))
            result['arms'][arm]['windows'].append(measurement)
            atomic(result_path, result)
    result['phase'] = 'resident_diagnostic'
    atomic(result_path, result)
    for arm in ARMS:
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for step in range(20):
            iteration(arm, resident, step)
        end.record()
        torch.cuda.synchronize()
        measurement = result['arms'][arm]
        measurement['resident_seconds_per_iteration'] = begin.elapsed_time(end) / 20 / 1000
        if not math.isfinite(measurement['resident_seconds_per_iteration']) or measurement['resident_seconds_per_iteration'] <= 0:
            raise ValueError('invalid resident diagnostic timing')
        if not bool(torch.stack([torch.isfinite(p).all() for p in models[arm].parameters()]).all()):
            raise FloatingPointError('nonfinite final diagnostic parameters')
        measurement['wall_seconds_per_unit'] = sum(w['seconds'] for w in measurement['windows']) / (2 * len(groups))
        if not math.isfinite(measurement['wall_seconds_per_unit']) or measurement['wall_seconds_per_unit'] <= 0:
            raise ValueError('invalid completed wall timing')
    if (binding(args, workflow) != bound or file_identity(args.evidence) != prepared['file_identity'] or
            digest(prepared_path) != prepared_digest):
        raise ValueError('cost profile source/evidence/protocol changed during measurement')
    result['set_vs_independent_wall_ratio'] = result['arms']['set']['wall_seconds_per_unit'] / result['arms']['independent']['wall_seconds_per_unit']
    result['total_seconds'], result['complete'], result['phase'] = time.monotonic() - started, True, 'complete'
    atomic(result_path, result)
    print(json.dumps(result, indent=2))



def merge_profiles(profiles, protocol, expected_binding, prepared_sha256):
    """Reject partial/mismatched windows before cost evidence can authorize learning."""
    if set(profiles) != {'train', 'evaluation'}:
        raise ValueError('both complete real-data phases required')
    merged = {'complete': True, 'scope': protocol['scope'], 'binding': expected_binding,
              'prepared_sha256': prepared_sha256, 'arms': {arm: {} for arm in ARMS},
              'set_vs_independent_wall_ratio': {}, 'startup_seconds': {},
              'measurement_kind': 'complete real-data wall window average per training batch or evaluation query',
              'parts': profiles,
              'quality_evidence': False}
    for phase, profile in profiles.items():
        if (not profile.get('complete') or profile.get('profile_phase') != phase or
                profile.get('scope') != protocol['scope'] or profile.get('binding') != expected_binding or
                profile.get('prepared_sha256') != prepared_sha256 or set(profile.get('arms', {})) != set(ARMS) or
                profile.get('window_orders') != protocol['arm_orders'] or
                profile.get('warmup_method') != protocol['warmup_method'] or
                set(profile.get('fresh_input_warmup', {})) != set(ARMS)):
            raise ValueError('cost phase/source/window identity mismatch')
        expected_shape = protocol['train_shape'] if phase == 'train' else protocol['evaluation_shape']
        units = protocol['train_batches'] if phase == 'train' else protocol['evaluation_queries']
        for arm, measurement in profile['arms'].items():
            warmup = profile['fresh_input_warmup'][arm]
            warm_seconds = warmup.get('seconds')
            if (warmup.get('units') != units or type(warm_seconds) not in (int, float) or
                    not math.isfinite(warm_seconds) or warm_seconds <= 0):
                raise ValueError('fresh production-input warmup incomplete')
            windows = measurement.get('windows', [])
            if measurement.get('shape') != expected_shape or len(windows) != protocol['windows']:
                raise ValueError('cost phase shape/window count mismatch')
            for index, window in enumerate(windows):
                seconds = window.get('seconds')
                if (window.get('window') != index or window.get('units') != units or
                        window.get('order_index') != protocol['arm_orders'][index].index(arm) or
                        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
                    raise ValueError('incomplete/nonfinite/unbalanced cost window')
            seconds = sum(w['seconds'] for w in windows) / (protocol['windows'] * units)
            if not math.isclose(seconds, measurement['wall_seconds_per_unit'], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError('cost aggregate differs from complete windows')
            merged['arms'][arm][phase] = dict(measurement)
        ratio = merged['arms']['set'][phase]['wall_seconds_per_unit'] / merged['arms']['independent'][phase]['wall_seconds_per_unit']
        if not math.isfinite(ratio) or ratio <= 0 or ratio > protocol['gate'][phase]:
            raise ValueError(f'unchanged cost gate failed {phase}: {ratio}')
        if not math.isclose(ratio, profile['set_vs_independent_wall_ratio'], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError('reported cost ratio differs from window evidence')
        merged['set_vs_independent_wall_ratio'][phase] = ratio
        merged['startup_seconds'][phase] = profile['startup_seconds']
    return merged

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--phase', choices=('train', 'evaluation'))
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--session-minutes', type=float, default=1.5)
    parser.add_argument('--reference-prepared', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    workflow = workflow_module()
    if args.prepare:
        prepare(args, workflow)
    elif args.phase:
        profile(args, workflow)
    else:
        parser.error('choose --prepare or --phase')


if __name__ == '__main__':
    main()
