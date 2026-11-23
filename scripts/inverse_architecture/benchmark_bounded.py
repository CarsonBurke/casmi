"""Separate hash-bound CPU preparation and <=120-second full-shape GPU profiles.

`prepare` (CPU) fits the batch shape, collates four real epoch-0 training buffers on the host, plans the frozen
ranking and checks the run's batch stores are built (`python -m casmi.inverse.store --config ...`). `train` (GPU)
times the captured step on those resident buffers and on the production path of `casmi.inverse.train.main`: the
batch stores loaded to the GPU once, each batch planned on the host and collated on the GPU while the previous step
runs. `ranking` (GPU) times the frozen shortlist evaluation; `join` projects the full recipe from both.

Disposable optimizer updates measure execution; they are never quality runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import benchmark as core
import numpy as np
import polars as pl
import torch

from casmi.forward.ranking import resolve
from casmi.inverse.acquisition_storage import atomic_json
from casmi.inverse.collate import HostCollator
from casmi.inverse.data import InverseShape, fp_cache
from casmi.inverse.provenance import file_digest, file_stat, input_identifier
from casmi.inverse.ranking import CachedCandidates, ShortlistEval
from casmi.inverse.train import ContrastiveBatches, fit_capacity, make_shape, store_parts
from casmi.molgraph import GraphStore, graph_cache


def runtime_versions():
    import rdkit
    import triton
    return {'torch': torch.__version__, 'cuda': torch.version.cuda, 'triton': triton.__version__,
            'rdkit': rdkit.__version__, 'python': core.sys.version,
            'numpy': np.__version__, 'polars': pl.__version__}


def read_config(path):
    cfg = core.InverseTrainConfig()
    values = json.loads(path.read_text())
    values.pop('shape', None)
    core.apply_overrides(cfg, values)
    return cfg


def training_inputs(cfg):
    """The trainer's spectra, molecules and populations, and its contrastive batches (e180-only structures
    downsampled by `e180_share`) with the shape left for the caller to fit or restore."""
    spectra = core.SpectrumStore()
    mols, pop = core.populations(cfg, spectra)
    return spectra, mols, pop, ContrastiveBatches(pop.groups, mols, cfg, cfg.seed, downsampled=pop.e180_only)


def save_tensor(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary)
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def ranking_payload(ranking):
    """Persist only the exact row/slot plans and cache row IDs, never cache data (nor the host collator over it)."""
    return {'ranking': {k: v for k, v in ranking.__dict__.items() if k not in ('mols', 'spectra', 'collator')},
            'molecules': {k: v for k, v in ranking.mols.__dict__.items() if k not in ('fps', 'graphs')},
            'fp_cache_root': str(fp_cache().root), 'graph_cache_root': str(graph_cache().root)}


def restore_ranking(payload, spectra):
    if payload['fp_cache_root'] != str(fp_cache().root) or payload['graph_cache_root'] != str(graph_cache().root):
        raise ValueError('prepared ranking cache roots differ from executing roots')
    ranking = object.__new__(ShortlistEval)
    ranking.__dict__.update(payload['ranking'])
    ranking.spectra = spectra
    ranking.mols = object.__new__(CachedCandidates)
    ranking.mols.__dict__.update(payload['molecules'])
    # Import explicitly: benchmark's public imports do not include this store.
    from casmi.inverse.data import FingerprintStore
    ranking.mols.fps = FingerprintStore.cached(fp_cache())
    ranking.mols.graphs = GraphStore.cached(graph_cache())
    ranking.collator = HostCollator(ranking.shape, spectra, ranking.mols)  # as `ShortlistEval.__init__` sets it
    return ranking


def ranking_bindings(cfg):
    path = resolve(Path(cfg.ranking_manifest))
    protocol = json.loads(path.read_text())
    paths = [path, *(resolve(protocol['inputs'][name]['path']) for name in ('dev_queries', 'dev_candidates'))]
    values = {str(p): file_digest(p) for p in paths}
    for name in ('dev_queries', 'dev_candidates'):
        item = protocol['inputs'][name]
        if values[str(resolve(item['path']))] != item['sha256']:
            raise ValueError(f'development input differs from protocol: {name}')
    return values


def provenance(cfg, previous=None, on_record=None, check_budget=None):
    from casmi.inverse.train import TABLES
    cache_roots = {fp_cache().root, graph_cache().root}
    enabled = core.enabled_training_sources(cfg)
    fp_folders = ('data/corpus/fp', 'data/decoys/fp', 'data/decoys/foreign_fp', 'data/decoys/hard_fp')
    folders = [core.ROOT / 'data/corpus/spectra_store', core.ROOT / cfg.splits, *cache_roots,
               *(core.ROOT / fp_folders[source] for source in enabled)]
    files = {p for folder in folders for p in folder.rglob('*') if p.is_file() and p.suffix != '.lock'}
    files.update(core.ROOT / TABLES[source] for source in enabled)
    files.add(core.ROOT / 'data/corpus/structures.parquet')
    files.update(Path(path) for path in ranking_bindings(cfg))
    if cfg.negative_exclusions:
        manifest_path = core.ROOT / cfg.negative_exclusions
        files.add(manifest_path)
        exclusions = json.loads(manifest_path.read_text())
        files.update(core.ROOT / r['path'] for r in exclusions['corrected_splits'].values())
        names = {1: 'decoys', 2: 'foreign', 3: 'hard'}
        files.update(core.ROOT / exclusions['sources'][names[s]]['corrected_exclusion_mask']['path']
                     for s in enabled if s in names)
    previous = previous or {}
    inputs = {}
    for path in sorted(files):
        if check_budget is not None:
            check_budget()
        before = file_stat(path)
        prefix = path.parent in cache_roots and path.name in {'idx.bin', 'val.bin', 'off.bin'}
        identifier = input_identifier(core.ROOT, path)
        prior = previous.get(identifier)
        if prior is not None and prior['stat'] == before:
            digest = prior['sha256']
        else:
            if prior is not None and prefix:
                old = prior['stat']
                if old['inode'] != before['inode'] or before['size'] < old['size'] or file_digest(path, old['size']) != prior['sha256']:
                    raise ValueError(f'prepared cache prefix changed: {path}')
            digest = file_digest(path, before['size'] if prefix else None)
            if prior is not None and not prefix and digest != prior['sha256']:
                raise ValueError(f'prepared immutable data changed: {path}')
        after = file_stat(path)
        if before != after and not (prefix and before['inode'] == after['inode'] and after['size'] >= before['size']):
            raise ValueError(f'input changed during CPU preparation: {path}')
        inputs[identifier] = {'sha256': digest, 'stat': before,
                 'append_only_prefix': prefix,
                 'append_only_collection_part': any(path.is_relative_to(r / 'index') for r in cache_roots) and path.suffix == '.parquet',
                 'verify_hash_each_session': path.is_relative_to(core.ROOT / cfg.splits)}
        if on_record is not None:
            on_record(inputs, identifier)
    if set(previous)-set(inputs):
        raise ValueError('prepared data input disappeared')
    return inputs


def source_hashes():
    return {str(p.relative_to(core.ROOT)): file_digest(p)
            for folder in ('src', 'scripts') for p in sorted((core.ROOT / folder).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def buffer_coverage(buffers, shape):
    coverage = {'scope': 'four real epoch-zero full-shape training buffers', 'pairs': 0,
                'full_explanations': 0, 'retained_explanations': 0,
                'matched_queries': 0, 'fully_retained_queries': 0,
                'matched_pairs': 0, 'fully_retained_pairs': 0, 'fully_retained_all_pairs': 0}
    if shape.fragment_alternatives:
        for buf in buffers:
            views = shape.views(buf.numpy())
            full = views['x_alt_count'].astype(np.int64)
            retained = np.stack([(views['x_alt_query'] == q).sum(-1) for q in range(full.shape[-1])], -1)
            valid_pairs = views['mol_valid'][:-1].reshape(shape.spectra, shape.slots_per_spectrum)
            coverage['pairs'] += int(valid_pairs.sum())
            coverage['full_explanations'] += int(full[valid_pairs].sum())
            coverage['retained_explanations'] += int(retained[valid_pairs].sum())
            matched = (full > 0) & valid_pairs[..., None]
            coverage['matched_queries'] += int(matched.sum())
            coverage['fully_retained_queries'] += int(((retained == full) & matched).sum())
            matched_pair = matched.any(-1)
            coverage['matched_pairs'] += int(matched_pair.sum())
            coverage['fully_retained_pairs'] += int(((retained == full).all(-1) & matched_pair).sum())
            coverage['fully_retained_all_pairs'] += int(((retained == full).all(-1) & valid_pairs).sum())
        for name, numerator, denominator in (
                ('explanation_coverage', 'retained_explanations', 'full_explanations'),
                ('full_query_coverage', 'fully_retained_queries', 'matched_queries'),
                ('full_pair_coverage', 'fully_retained_all_pairs', 'pairs'),
                ('matched_pair_coverage', 'fully_retained_pairs', 'matched_pairs')):
            coverage[name] = coverage[numerator] / coverage[denominator] if coverage[denominator] else 1.0
    return coverage


def check_prepared_stats(manifest):
    # Expensive changed-prefix verification belongs to the CPU stage. Fail before
    # GPU allocation if any input changed while a queued profile waited.
    for identifier, record in manifest['data_inputs'].items():
        path = Path(identifier)
        if not path.is_absolute():
            path = core.ROOT / path
        if file_stat(path) != record['stat']:
            raise ValueError(f'input stat changed: rerun CPU preparation before GPU profile: {path}')


def prepare(args, cfg):
    started = time.monotonic()
    args.prepared.mkdir(parents=True, exist_ok=True)
    state_path = args.prepared / 'preparation_state.json'
    binding = {'config': asdict(cfg), 'config_sha256': file_digest(args.config),
               'source_hashes': source_hashes(), 'runtime_versions': runtime_versions(),
               'ranking_bindings': ranking_bindings(cfg)}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if any(state[k] != v for k, v in binding.items()):
            raise ValueError('cannot reuse preparation with different config/source')
    else:
        state = {**binding, 'artifacts': {}, 'preparation_attempt_seconds': [],
                 'interrupted_attempt_seconds_lower_bounds': []}
    if state.get('attempt_active', False):
        state['interrupted_attempt_seconds_lower_bounds'].append(state.get('elapsed_current_attempt_seconds', 0.))
    state['attempt_active'] = True
    def checkpoint():
        state['elapsed_current_attempt_seconds'] = time.monotonic()-started
        atomic_json(state_path, state)
    def budget(phase):
        checkpoint()
        core.progress(args.out, phase, started)
        if time.monotonic()-started >= args.soft_seconds:
            raise TimeoutError(f'CPU preparation budget exhausted before {phase}')
    def hash_budget():
        if time.monotonic()-started >= args.soft_seconds:
            raise TimeoutError('CPU hashing budget exhausted')
    def hash_checkpoint(partial, identifier):
        state['data_inputs'] = {**state.get('data_inputs', {}), **partial}
        state['hash_last_path'] = identifier
        checkpoint()
    try:
        budget('cpu_provenance')
        state['data_inputs'] = provenance(cfg, state.get('data_inputs'), hash_checkpoint, hash_budget)
        checkpoint()
        budget('cpu_loading')
        spectra, mols, pop, ds = training_inputs(cfg)
        shape = ds.shape = (InverseShape(**state['shape']) if 'shape' in state else
                            make_shape(cfg, *fit_capacity(ds, core.host_sizes(spectra, cfg))))
        state['shape'] = asdict(shape)
        checkpoint()
        budget('cpu_batch_stores')
        # The GPU phase collates from these: fail here, not after it is queued, if they are not built.
        spectrum_part, molecule_parts = store_parts(cfg, spectra, mols, pop)
        stores = {'spectra': str(spectrum_part.path),
                  'molecules': {str(source): str(part.path) for source, part in molecule_parts.items()}}
        del spectrum_part, molecule_parts
        # Saved and inspected as host tensors: the reference host collation.
        collator = HostCollator(shape, spectra, mols)
        buffers = []
        for i in range(4):
            budget(f'cpu_collating_{i}')
            path = args.prepared / f'buffer_{i}.pt'
            if path.name not in state['artifacts']:
                save_tensor(path, ds.build(collator, *ds.plan(i)))
                state['artifacts'][path.name] = file_digest(path)
                checkpoint()
            if file_digest(path) != state['artifacts'][path.name]:
                raise ValueError('saved preparation buffer changed')
            buffers.append(torch.load(path, map_location='cpu', weights_only=True))
        budget('cpu_ranking_plan')
        path = args.prepared / 'ranking.pt'
        if path.name not in state['artifacts']:
            ranking = ShortlistEval(Path(cfg.ranking_manifest), spectra, shape, cfg.workers)
            save_tensor(path, ranking_payload(ranking))
            state['artifacts'][path.name] = file_digest(path)
            checkpoint()
        if file_digest(path) != state['artifacts'][path.name]:
            raise ValueError('saved preparation ranking plan changed')
        budget('cpu_refresh_cache_bindings')
        state['data_inputs'] = provenance(cfg, state['data_inputs'], hash_checkpoint, hash_budget)
        checkpoint()
        budget('cpu_write_manifest')
        if ranking_bindings(cfg) != binding['ranking_bindings']:
            raise ValueError('development protocol changed during preparation')
        result = {**binding, 'status': 'complete', 'shape': asdict(shape),
                  'seen_libraries': np.unique(spectra.lib_id[pop.train]).tolist(),
                  'training_steps_per_epoch': len(ds), 'artifacts': state['artifacts'], 'batch_stores': stores,
                  'alternatives_coverage': buffer_coverage(buffers, shape), 'data_inputs': state['data_inputs'],
                  'protocol_sha256': file_digest(resolve(Path(cfg.ranking_manifest))),
                  'preparation_seconds': sum(state['preparation_attempt_seconds'])
                        +sum(state['interrupted_attempt_seconds_lower_bounds'])+time.monotonic()-started,
                  'preparation_time_scope': 'recorded attempt wall time plus checkpointed lower bounds for hard-killed attempts; '
                                            'uncheckpointed killed tails require mlq attempt-duration accounting',
                  'interrupted_attempt_seconds_lower_bounds': state['interrupted_attempt_seconds_lower_bounds'],
                  'host': core.host_usage()}
        check_prepared_stats(result)
        atomic_json(args.prepared / 'manifest.json', result)
        atomic_json(args.out, result)
    finally:
        state['attempt_active'] = False
        state['preparation_attempt_seconds'].append(time.monotonic()-started)
        checkpoint()


def load_prepared(args, cfg):
    manifest_path = args.prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['status'] != 'complete' or manifest['config'] != asdict(cfg) or manifest['config_sha256'] != file_digest(args.config):
        raise ValueError('prepared data does not bind the exact profile config')
    if manifest['source_hashes'] != source_hashes():
        raise ValueError('prepared source differs from executing immutable source')
    if manifest['ranking_bindings'] != ranking_bindings(cfg):
        raise ValueError('prepared development protocol/input differs from current profile')
    if manifest['runtime_versions'] != runtime_versions():
        raise ValueError('prepared runtime differs from executing profile runtime')
    check_prepared_stats(manifest)
    buffers = []
    for i in range(4):
        path = args.prepared / f'buffer_{i}.pt'
        if file_digest(path) != manifest['artifacts'][path.name]:
            raise ValueError('prepared training buffer changed')
        buffers.append(torch.load(path, map_location='cpu', weights_only=True))
    return manifest, buffers


def direct_children_rss():
    """(summed RSS, max RSS, count) of this process's direct children: the ranking's loader processes
    (`ranking_diagnostic.py`)."""
    children = Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()
    sizes = []
    for child in children:
        try:
            status = Path(f'/proc/{child}/status').read_text().splitlines()
            sizes.append(next(int(line.split()[1])*1024 for line in status if line.startswith('VmRSS:')))
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            continue
    return sum(sizes), max(sizes, default=0), len(sizes)


def gpu_profile(args, cfg):
    started = time.monotonic()
    def budget(phase):
        core.progress(args.out, phase, started)
        if time.monotonic()-started >= args.soft_seconds:
            raise TimeoutError(f'soft profile budget exhausted before {phase}')
    core.use_expandable_segments()
    torch._inductor.config.compile_threads = 2
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    torch.manual_seed(cfg.seed)
    budget('loading_prepared')
    manifest, buffers = load_prepared(args, cfg)
    shape = InverseShape(**manifest['shape'])
    if args.phase == 'train':
        spectra, mols, pop, ds = training_inputs(cfg)
        ds.shape = shape
        if args.iterations > len(ds):
            raise ValueError('profile exceeds distinct production batches')
    else:
        spectra = core.SpectrumStore()
    load_seconds = time.monotonic()-started
    device = torch.device('cuda')
    if args.phase == 'train':
        # As in training, the batch stores go to the GPU before the model: capture and step memory include them.
        budget('collator_startup')
        collator, collator_fields = core.device_collator(cfg, spectra, mols, pop, shape, device)
    model = core.InverseModel(cfg.model).to(device)
    model.spec.set_seen_libs(np.array(manifest['seen_libraries']))
    forward = core.compile_static(model, cfg.compile_mode)
    static = core.StaticBatch(shape, device)
    budget('compile_and_capture')
    tick = time.monotonic()
    if args.phase == 'train':
        opts = core.make_optimizers(model, core.hidden_matrices(model), cfg)
        ema = core.EMA(list(model.parameters()), core.ema_decay(cfg, len(ds))) if cfg.ema_epochs > 0 else None
        loss_fn = torch.compile(core.partial(core.contrastive_loss, cross_weight=cfg.cross_weight), dynamic=False)
        step = core.ContrastiveStep(model, forward, loss_fn, opts, ema, static, len(core.stats_names(True)))
        for i in range(step.warmup+1):
            step(buffers[i % len(buffers)])
        torch.cuda.synchronize()
        warmup = time.monotonic()-tick
        capture_peak_allocated = torch.cuda.max_memory_allocated()
        capture_peak_reserved = torch.cuda.max_memory_reserved()
        budget('resident_steps')
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        for i in range(args.iterations):
            if time.monotonic()-started >= args.soft_seconds:
                raise TimeoutError('resident timing incomplete')
            step(buffers[i % len(buffers)])
        torch.cuda.synchronize()
        resident_seconds = time.monotonic()-tick
        budget('production_device_collated_steps')
        def production_budget():
            if time.monotonic()-started >= args.soft_seconds:
                raise TimeoutError('production timing incomplete')
        fields = {'resident_wall_ms_per_step': resident_seconds/args.iterations*1000,
                  **collator_fields, **core.production_steps(ds, collator, step, args.iterations, production_budget),
                  'spectra_per_second': args.iterations*cfg.batch_mols/resident_seconds,
                  'finite_parameters': all(torch.isfinite(p).all().item() for p in model.parameters()),
                  'finite_train_statistics': bool(torch.isfinite(step.totals).all().item()),
                  'useful_gradients': bool(torch.isfinite(step.grad_norm).item() and step.grad_norm.item() > 0),
                  'finite_gradients': all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())}
    else:
        path = args.prepared / 'ranking.pt'
        if file_digest(path) != manifest['artifacts'][path.name]:
            raise ValueError('prepared ranking plan changed')
        ranking = restore_ranking(torch.load(path, map_location='cpu', weights_only=False), spectra)
        evaluation = core.GraphedForward(model, forward, static, torch.bfloat16)
        evaluation(buffers[0])
        torch.cuda.synchronize()
        warmup = time.monotonic()-tick
        capture_peak_allocated = torch.cuda.max_memory_allocated()
        capture_peak_reserved = torch.cuda.max_memory_reserved()
        times = []
        for i in range(2):
            budget(f'full_ranking_{i}')
            tick = time.monotonic()
            metrics = ranking(evaluation, model.scale().item(), device)
            torch.cuda.synchronize()
            times.append(time.monotonic()-tick)
            if i == 0:
                capture_peak_allocated = torch.cuda.max_memory_allocated()
                capture_peak_reserved = torch.cuda.max_memory_reserved()
        ema_seconds = 0.
        if cfg.ema_epochs > 0:
            budget('full_ema_ranking')
            ema = core.EMA(list(model.parameters()), core.ema_decay(cfg, manifest['training_steps_per_epoch']))
            tick = time.monotonic()
            with ema.applied():
                ranking(evaluation, model.scale().item(), device)
            torch.cuda.synchronize()
            ema_seconds = time.monotonic()-tick
        fields = {'ranking_steady_seconds': times[-1], 'ranking_ema_seconds': ema_seconds,
                  'ranking_metrics_diagnostic': metrics, 'ranking_queries': len(ranking.queries),
                  'ranking_candidates': len(ranking.candidates), 'ranking_pairs': len(ranking.owner)}
    budget('writing_complete_result')
    check_prepared_stats(manifest)
    if manifest['source_hashes'] != source_hashes():
        raise ValueError('executing source changed during GPU profile')
    result = {**fields, 'status': 'complete', 'phase': args.phase,
              'prepared_sha256': file_digest(args.prepared / 'manifest.json'),
              'config': asdict(cfg), 'shape': manifest['shape'], 'source_hashes': manifest['source_hashes'],
              'alternatives_coverage': manifest['alternatives_coverage'], 'ranking_bindings': manifest['ranking_bindings'],
              'data_inputs': manifest['data_inputs'], 'protocol_sha256': manifest['protocol_sha256'],
              'benchmark_sha256': file_digest(Path(__file__)),
              'warmup_seconds': warmup, 'input_preparation_seconds': manifest['preparation_seconds'],
              'profile_input_loading_seconds': load_seconds, 'profile_total_seconds': time.monotonic()-started,
              'batch_bytes': shape.layout()[1],
              'capture_peak_allocated_bytes': capture_peak_allocated, 'capture_peak_reserved_bytes': capture_peak_reserved,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'gpu_name': torch.cuda.get_device_name(),
              'runtime_versions': runtime_versions(),
              'scope': 'full-shape bounded execution diagnostic; no learned quality evidence'}
    atomic_json(args.out, result)


def projected_cost(train, ranking, prep):
    """The full recipe's cost from the measured profile, as `casmi.inverse.train.main` pays it: per session one
    collator startup (batch stores to the GPU, collator init) and one pipeline refill as its first batch is
    collated from an idle GPU; every step at the steady per-step wall; after each evaluation but the last another
    refill; and every raw/EMA ranking. Epoch boundaries cost nothing beyond their steps (no loader to restart).
    Sessions follow from `session_minutes` (0: one session); per-session compilation and capture are excluded, so
    they are a lower bound."""
    cfg = train['config']
    steps_per_epoch = prep['training_steps_per_epoch']
    for name, value in (('steps_per_epoch', steps_per_epoch), ('epochs', cfg['epochs']),
                        ('eval_every_epochs', cfg['eval_every_epochs'])):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'invalid projection input: {name}')
    session_minutes = cfg['session_minutes']
    if isinstance(session_minutes, bool) or not isinstance(session_minutes, (int, float)) \
            or not math.isfinite(session_minutes) or session_minutes < 0:
        raise ValueError('invalid projection input: session_minutes')
    costs = {name: train[name] for name in ('production_wall_ms_per_step', 'production_steady_ms_per_step',
                                           'resident_wall_ms_per_step', 'collator_startup_seconds',
                                           'first_batch_seconds')}
    costs.update({name: ranking[name] for name in ('ranking_steady_seconds', 'ranking_ema_seconds')})
    for name, value in costs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid measured cost: {name}')
        if value == 0 and name != 'ranking_ema_seconds':
            raise ValueError(f'empty measured cost: {name}')
    if not isinstance(steps_per_epoch, int):
        raise ValueError('steps_per_epoch must be an integer')
    total_steps = int(cfg['epochs']*steps_per_epoch)
    if total_steps <= 0:
        raise ValueError('full recipe must contain training steps')
    eval_steps = max(1, round(cfg['eval_every_epochs']*steps_per_epoch))
    evaluations = (total_steps+eval_steps-1)//eval_steps
    startup, refill = train['collator_startup_seconds'], train['first_batch_seconds']
    rank = (ranking['ranking_steady_seconds']+ranking['ranking_ema_seconds'])*evaluations
    # Work no matter how it is split into sessions; each session adds its startup and first refill.
    work = train['production_steady_ms_per_step']/1000*total_steps+refill*(evaluations-1)+rank
    sessions = 1
    if session_minutes > 0:
        available = 60*session_minutes-startup-refill
        if available <= 0:
            raise ValueError('a session is shorter than its measured collator startup')
        sessions = math.ceil(work/available)
    return {'training_total_steps': total_steps, 'ranking_evaluations': evaluations,
            'projected_sessions': sessions, 'projected_pipeline_refills': sessions+evaluations-1,
            'full_recipe_estimated_seconds': work+(startup+refill)*sessions,
            'full_recipe_conservative_projection_seconds':
                train['production_wall_ms_per_step']/1000*total_steps+startup*sessions+rank}


def join(args):
    train, ranking = (json.loads(p.read_text()) for p in (args.train_result, args.ranking_result))
    for field in ('status', 'prepared_sha256', 'config', 'shape', 'source_hashes', 'data_inputs',
                  'protocol_sha256', 'benchmark_sha256', 'runtime_versions', 'ranking_bindings', 'gpu_name'):
        if train[field] != ranking[field]:
            raise ValueError(f'profile phases disagree: {field}')
    if train['status'] != 'complete' or train['phase'] != 'train' or ranking['phase'] != 'ranking':
        raise ValueError('only complete training and ranking profiles may pass readiness')
    prep = json.loads((args.prepared/'manifest.json').read_text())
    if train['prepared_sha256'] != file_digest(args.prepared/'manifest.json'):
        raise ValueError('profile phases do not bind prepared manifest')
    projection = projected_cost(train, ranking, prep)
    result = {**train, **{k: v for k, v in ranking.items() if k.startswith('ranking_')},
              'training_steps_per_epoch': prep['training_steps_per_epoch'], **projection,
              **{'ranking_'+key: ranking[key] for key in ('warmup_seconds', 'profile_input_loading_seconds',
                   'profile_total_seconds', 'capture_peak_allocated_bytes', 'capture_peak_reserved_bytes',
                   'peak_allocated_bytes', 'peak_reserved_bytes') if key in ranking},
              'preparation_time_scope': prep.get('preparation_time_scope', 'recorded CPU preparation wall time'),
              'estimate_excludes': ['per-session compilation/capture and provenance revalidation'],
              'estimate_caveats': ['diagnostic projection: batches are planned on the host and collated on the GPU from '
                                   'resident batch stores, with no loader processes, so a session pays one collator '
                                   'startup and epoch boundaries cost nothing beyond their steps; the GPU idles for a '
                                   'pipeline refill (first batch collated) only at a session start and after each '
                                   'evaluation; realized full training remains unmeasured',
                                   'sessions are counted from session_minutes without per-session compilation/capture, '
                                   'so they and the startups charged for them are a lower bound',
                                   'steady per-step wall comes from production_benchmark_steps epoch-0 steps',
                                   'conservative projection charges every step the measured window wall, one pipeline '
                                   'refill per production_benchmark_steps steps'],
              'phase_inputs': {'train': {'path': str(args.train_result), 'sha256': file_digest(args.train_result)},
                               'ranking': {'path': str(args.ranking_result), 'sha256': file_digest(args.ranking_result)}}}
    atomic_json(args.out, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=('prepare', 'train', 'ranking', 'join'), required=True)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--prepared', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--iterations', type=int, default=20)
    ap.add_argument('--soft-seconds', type=float, default=110.)
    ap.add_argument('--train-result', type=Path)
    ap.add_argument('--ranking-result', type=Path)
    args = ap.parse_args()
    if not 10 <= args.iterations <= 100 or not 0 < args.soft_seconds <= 110:
        raise ValueError('require 10..100 measured steps and <=110s cooperative budget')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    core.job_scope()
    if args.phase == 'join':
        join(args)
        return
    cfg = read_config(args.config)
    try:
        prepare(args, cfg) if args.phase == 'prepare' else gpu_profile(args, cfg)
    except TimeoutError as error:
        atomic_json(args.out, {'status': 'incomplete', 'phase': args.phase, 'reason': str(error)})
        raise SystemExit(3) from error


if __name__ == '__main__':
    main()
