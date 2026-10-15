"""Exact NPY allocation plans and fail-closed acquisition storage lifecycle."""
from __future__ import annotations

import fcntl
import io
import json
import math
import mmap
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def array_spec(shape, dtype):
    dtype = np.dtype(dtype)
    shape = tuple(int(n) for n in shape)
    if dtype.hasobject or any(n < 0 for n in shape):
        raise ValueError('storage needs fixed nonnegative shapes and nonobject dtypes')
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'descr': np.lib.format.dtype_to_descr(dtype),
                                               'fortran_order': False, 'shape': shape})
    return {'shape': list(shape), 'dtype': dtype.str,
            'bytes': header.tell() + math.prod(shape) * dtype.itemsize}


def policy(budget_bytes=24 * 1024**3, reserve_bytes=8 * 1024**3,
           fit_artifact_bytes=1024**3, evidence_control_bytes=256 * 1024**2):
    result = dict(budget_bytes=budget_bytes, reserve_bytes=reserve_bytes,
                  fit_artifact_bytes=fit_artifact_bytes, evidence_control_bytes=evidence_control_bytes)
    if any(type(n) is not int or n < 0 for n in result.values()) or budget_bytes == 0:
        raise ValueError('resource policy must contain nonnegative integer bytes and positive budget')
    return result


def validate_policy(value):
    if set(value) != set(policy()):
        raise ValueError('resource policy fields differ')
    return policy(**value)


def resolve_policy(frozen, overrides):
    resources = validate_policy(frozen)
    for key, value in overrides.items():
        if value is not None and value != resources[key]:
            raise ValueError(f'run override conflicts with frozen resource policy: {key}')
    return resources


def validate_plan(plan):
    if not isinstance(plan.get('arrays'), dict) or not plan['arrays']:
        raise ValueError('storage plan needs arrays')
    for name, spec in plan['arrays'].items():
        if Path(name).name != name or not name.endswith('.npy'):
            raise ValueError('storage plan contains unsafe array path')
        if array_spec(spec['shape'], spec['dtype']) != spec:
            raise ValueError(f'inexact array storage spec: {name}')
    total = sum(spec['bytes'] for spec in plan['arrays'].values())
    if 'array_bytes' in plan and plan['array_bytes'] != total:
        raise ValueError('storage plan total differs from arrays')
    return total


def validate_array(path, spec, mode='r+'):
    array = np.load(path, mmap_mode=mode, allow_pickle=False)
    if list(array.shape) != spec['shape'] or array.dtype.str != spec['dtype'] or path.stat().st_size != spec['bytes']:
        raise ValueError(f'existing array shape/dtype/length differs: {path.name}')
    return array


def allocation(path):
    try:
        return path.stat().st_blocks * 512
    except FileNotFoundError:
        # Active worker publication may rename a temporary during inspection.
        return 0


def check_space(plan, evidence, fit_directory, resource_policy):
    """Count outstanding physical allocation on the evidence filesystem, including fit allowance."""
    resource_policy = validate_policy(resource_policy)
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    total = validate_plan(plan)
    lifecycle = evidence / 'extraction-binding.json'
    initializing = False
    if lifecycle.exists():
        initialization = json.loads(lifecycle.read_text())
        initializing = initialization.get('state') == 'initializing' and initialization.get('plan') == plan
    temporaries = {name: (evidence / name).with_suffix('.npy.initializing')
                   for name in plan['arrays']} if initializing else {}
    block_size = os.statvfs(evidence).f_frsize
    planned_allocation = {name: math.ceil(spec['bytes'] / block_size) * block_size
                          for name, spec in plan['arrays'].items()}
    physical_total = sum(planned_allocation.values())
    for name, spec in plan['arrays'].items():
        if (evidence / name).exists():
            validate_array(evidence / name, spec)
    required = physical_total + resource_policy['fit_artifact_bytes'] + resource_policy['evidence_control_bytes']
    if required > resource_policy['budget_bytes']:
        raise ValueError(f'exact array plan plus artifact allowances requires {required} bytes; '
                         f'budget is {resource_policy["budget_bytes"]}')
    # A bound temporary belongs to the same prospective file allocation.
    # Worker recovery reclaims it under its lock; an active worker may rename
    # it. Credit these existing blocks without modifying either file.
    remaining = sum(max(0, size - allocation(evidence / name) -
                        (allocation(temporaries[name]) if name in temporaries else 0))
                    for name, size in planned_allocation.items())
    array_names = set(plan['arrays']) | {p.name for p in temporaries.values()}
    control_used = sum(allocation(p) for p in evidence.iterdir() if p.is_file() and p.name not in array_names)
    remaining += max(0, resource_policy['evidence_control_bytes'] - control_used)
    if fit_directory is not None:
        fit_directory = Path(fit_directory)
        fit_directory.mkdir(parents=True, exist_ok=True)
        if fit_directory.stat().st_dev != evidence.stat().st_dev:
            raise ValueError('fit artifacts and evidence must use the same planned filesystem')
        fit_used = sum(allocation(p) for p in fit_directory.rglob('*') if p.is_file())
    else:
        fit_used = 0
    if fit_used > resource_policy['fit_artifact_bytes'] or control_used > resource_policy['evidence_control_bytes']:
        raise ValueError('artifact allocation exceeds frozen allowance')
    remaining += max(0, resource_policy['fit_artifact_bytes'] - fit_used)
    free = shutil.disk_usage(evidence).free
    if remaining + resource_policy['reserve_bytes'] > free:
        raise ValueError(f'evidence filesystem needs {remaining} remaining bytes plus '
                         f'{resource_policy["reserve_bytes"]} reserve; available {free}')
    return {'array_bytes': total, 'array_physical_bytes': physical_total, 'filesystem_block_bytes': block_size,
            'planned_bytes_with_allowances': required,
            'remaining_allocation_bytes': remaining, 'available_bytes': free,
            'filesystem_device': evidence.stat().st_dev}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_checkpoint(value, path):
    import torch

    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def evidence_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.extraction.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('evidence already has an active extraction worker') from error
        yield lock


def initialize_arrays(directory, binding, plan, lock=None):
    """Recover missing arrays after interrupted initialization; never recreate ready evidence."""
    directory = Path(directory)
    if lock is None:
        with evidence_lock(directory) as held_lock:
            return initialize_arrays(directory, binding, plan, held_lock)
    if lock.closed or Path(lock.name).resolve() != (directory / '.extraction.lock').resolve():
        raise ValueError('initialization requires this evidence directory lock')
    directory.mkdir(parents=True, exist_ok=True)
    validate_plan(plan)
    lifecycle = directory / 'extraction-binding.json'
    if lifecycle.exists():
        state = json.loads(lifecycle.read_text())
        if state.get('binding') != binding or state.get('plan') != plan or state.get('state') not in {'initializing', 'ready'}:
            raise ValueError('extraction storage binding or lifecycle differs')
    else:
        if any((directory / name).exists() or (directory / name).with_suffix('.npy.initializing').exists()
               for name in plan['arrays']):
            raise ValueError('existing extraction arrays lack a durable frozen binding')
        state = {'state': 'initializing', 'binding': binding, 'plan': plan}
        atomic_json(lifecycle, state)
    if state['state'] == 'initializing':
        for name in plan['arrays']:
            (directory / name).with_suffix('.npy.initializing').unlink(missing_ok=True)
    arrays = {}
    for name, spec in plan['arrays'].items():
        path = directory / name
        if path.exists():
            array = validate_array(path, spec)
        else:
            if state['state'] == 'ready':
                raise ValueError(f'ready evidence array missing: {name}')
            temporary = path.with_suffix('.npy.initializing')
            array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.dtype(spec['dtype']),
                                              shape=tuple(spec['shape']))
            if name == 'written.npy':
                array[:] = False
            array.flush()
            del array
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            temporary.replace(path)
            array = np.load(path, mmap_mode='r+')
        arrays[name] = array
    state.update({'state': 'ready', 'binding': binding, 'plan': plan})
    atomic_json(lifecycle, state)
    return arrays



def flush_rows(array, first, last):
    """Sync only pages covering the contiguous bounded CSR row range."""
    if isinstance(array, np.memmap):
        if not array.flags.c_contiguous or not 0 <= first < last <= len(array):
            raise ValueError('bounded flush requires a contiguous valid row range')
        row_bytes = array.dtype.itemsize * math.prod(array.shape[1:])
        # np.memmap maps from the preceding allocation-granularity boundary.
        data_offset = array.offset % mmap.ALLOCATIONGRANULARITY
        begin = data_offset + first * row_bytes
        end = data_offset + last * row_bytes
        page_begin = begin // mmap.PAGESIZE * mmap.PAGESIZE
        page_end = min(math.ceil(end / mmap.PAGESIZE) * mmap.PAGESIZE, len(array._mmap))
        array._mmap.flush(page_begin, page_end - page_begin)
    else:
        array.flush()

def commit_chunk(arrays, destinations):
    """Publish a bounded chunk only after all its evidence arrays are durable.

    A crash before publishing leaves rows uncommitted and safe to recompute. Data for
    published rows is never modified by ordinary resumed extraction.
    """
    destinations = np.asarray(destinations, dtype=np.int64)
    if not len(destinations):
        return
    first, last = int(destinations.min()), int(destinations.max()) + 1
    for name in ('scores.npy', 'states.npy', 'metadata.npy'):
        flush_rows(arrays[name], first, last)
        with Path(arrays[name].filename).open('rb') as stream:
            os.fsync(stream.fileno())
    arrays['written.npy'][destinations] = True
    flush_rows(arrays['written.npy'], first, last)
    with Path(arrays['written.npy'].filename).open('rb') as stream:
        os.fsync(stream.fileno())


def apply_execution_migration(directory, binding, proof_path, lock):
    """Authorize an execution-only change using a bound numerical and performance proof.

    Population/checkpoint/layout identities stay exact. Retain the original binding and
    every proof in an append-only transition history instead of relabeling old evidence.
    """
    import hashlib

    directory = Path(directory)
    if lock.closed or Path(lock.name).resolve() != (directory / '.extraction.lock').resolve():
        raise ValueError('execution migration requires the evidence lock')
    lifecycle = directory / 'extraction-binding.json'
    state = json.loads(lifecycle.read_text())
    proof = json.loads(Path(proof_path).read_text())
    old, new = proof.get('old_binding'), proof.get('new_binding')
    if not isinstance(old, dict) or not isinstance(new, dict):
        raise ValueError('migration proof lacks exact old/new bindings')
    if new != binding or {k: v for k, v in old.items() if k != 'source'} != {k: v for k, v in new.items() if k != 'source'}:
        raise ValueError('migration changes numerical population/checkpoint/storage policy')
    if not proof.get('passed') or not proof.get('independent_scorer_proof_sha256') or not proof.get('performance_passed'):
        raise ValueError('migration needs independent numerical and quantitative performance proof')
    independent = proof.get('independent_scorer_proof', {})
    if (not independent.get('passed') or not independent.get('performance_passed')
            or independent.get('old_source') != old['source'] or independent.get('new_source') != new['source']
            or any(independent.get(k) != new.get(k) for k in ('checkpoint', 'queries', 'candidates'))):
        raise ValueError('migration lacks preserved independent proof for these exact numerical inputs')
    if proof.get('compared_committed_pairs', 0) <= 0 or len(proof.get('committed_chunks', [])) < 3:
        raise ValueError('migration must compare three representative committed chunks')
    if state.get('binding') == new:
        if not any(m.get('proof_sha256') == hashlib.sha256(Path(proof_path).read_bytes()).hexdigest()
                   for m in state.get('execution_migrations', [])):
            raise ValueError('active binding lacks this exact migration provenance')
        return
    if state.get('binding') != old or state.get('state') != 'ready':
        raise ValueError('migration source binding/lifecycle differs')
    digest = hashlib.sha256(Path(proof_path).read_bytes()).hexdigest()
    record = directory / 'execution-migrations' / (digest + '.json')
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record, proof)
    state.setdefault('initial_binding', old)
    state.setdefault('execution_migrations', []).append({
        'old_binding': old, 'new_binding': new, 'proof_sha256': digest, 'proof_path': str(record.resolve())})
    state['binding'] = new
    atomic_json(lifecycle, state)


def stage_uncommitted_pairs(arrays, destinations, scores, states, metadata):
    """Stage a replayed batch while retaining every previously published payload."""
    destinations = np.asarray(destinations, dtype=np.int64)
    keep = ~arrays['written.npy'][destinations]
    pending = destinations[keep]
    for name, values in zip(('scores.npy', 'states.npy', 'metadata.npy'), (scores, states, metadata), strict=True):
        arrays[name][pending] = values[keep]
    return pending
