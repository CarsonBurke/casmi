"""Full production-shape compiled/captured training and resident shortlist cost.

Training steps are measured twice: on four resident host buffers, and on the production path of
`casmi.inverse.train.main` (batch stores loaded to the GPU, batches planned on the host and collated on the
GPU by `casmi.inverse.collate.DeviceCollator`, two in flight). The batch stores must be built beforehand
(`python -m casmi.inverse.store --config ...`, CPU).

Run each arm in a fresh mlq process. Disposable updates are implementation and
compute diagnostics, never shortened quality experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from dataclasses import asdict
from functools import cache, partial
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.inverse.collate import DeviceCollator, HostCollator
from casmi.inverse.data import spectrum_sizes
from casmi.inverse.model import InverseModel, hidden_matrices
from casmi.inverse.provenance import file_digest, file_stat, input_identifier
from casmi.inverse.ranking import ShortlistEval
from casmi.inverse.train import (
    ROOT,
    ContrastiveStep,
    InverseTrainConfig,
    batch_stores,
    contrastive_batches,
    contrastive_loss,
    enabled_training_sources,
    populations,
    stats_names,
)
from casmi.spectra import SpectrumStore
from casmi.training import EMA, ema_decay, make_optimizers
from casmi.usage import Scope, process


@cache
def job_scope() -> Scope:
    """The job's cgroup totals (the ranking's loader processes included), from the first call on: call it as the job
    starts."""
    return Scope()


def host_usage() -> dict:
    """This process's counters (`casmi.usage.process`), the job cgroup's (`casmi.usage.Scope`, which counts the
    ranking's loader processes whether or not they have been reaped); memory pressure is explicitly machine-wide."""
    return {'process': process(),
            'process_major_faults': resource.getrusage(resource.RUSAGE_SELF).ru_majflt,
            'scope': job_scope().report(),
            'machine_memory_pressure': Path('/proc/pressure/memory').read_text().strip()}


def progress(path: Path, phase: str, started: float) -> None:
    """Expose long CPU preparation and compilation separately from training."""
    value = {'phase': phase, 'elapsed_seconds': time.monotonic() - started,
             'host': host_usage()}
    temporary = path.with_suffix('.progress.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path.with_suffix('.progress.json'))
    print(json.dumps(value), flush=True)


def host_sizes(spectra, cfg):
    """Spectrum token counts read from the spectrum store on the host (`fit_capacity`'s `sizes`), for fitting the
    batch shape before anything is on the GPU."""
    return lambda ids, drop=None: spectrum_sizes(spectra, ids, cfg.max_peaks, drop)


def device_collator(cfg, spectra, mols, pop, shape, device):
    """The production collator (`casmi.inverse.train.main`): the run's batch stores loaded to `device` (spectra in
    pinned host memory with `spectra_on_host`) and a `DeviceCollator` over them, with what that startup costs. A
    training session pays it once."""
    tick = time.monotonic()
    side, store = batch_stores(cfg, spectra, mols, pop, device)
    collator = DeviceCollator(shape, spectra, side, store, device)  # waits for the stores' uploads
    return collator, {'collator_startup_seconds': time.monotonic() - tick,
                      'molecule_store_device_bytes': store.nbytes(), 'spectrum_store_bytes': side.nbytes(),
                      'spectrum_store_on_host': cfg.spectra_on_host, 'molecules_on_host': cfg.molecules_on_host}


def production_steps(ds, collator, step, iterations, check=None):
    """`iterations` training steps on epoch-0 batches as `casmi.inverse.train.main` feeds them: each planned and
    enqueued for collation on the host (`ds.build`) while the previous step runs. Starts from an idle GPU, as a
    session start or the end of an evaluation leaves it: `first_batch_seconds` is that pipeline refill (the first
    batch planned and collated before any step can run), the steady per-step wall is the rest. `check` runs before
    each later step (a time budget)."""
    torch.cuda.synchronize()
    host_before = host_usage()
    tick = time.monotonic()
    batches = ds.batches(collator, 0, iterations)  # as training plans them, each announced a batch ahead
    _, batch = next(batches)
    host_build_seconds = time.monotonic() - tick
    batch.ready.synchronize()
    first_batch_seconds = time.monotonic() - tick
    step(batch)
    for _ in range(1, iterations):
        if check is not None:
            check()
        build = time.monotonic()
        _, batch = next(batches)
        host_build_seconds += time.monotonic() - build
        step(batch)
    torch.cuda.synchronize()
    seconds = time.monotonic() - tick
    return {'production_wall_ms_per_step': seconds / iterations * 1000,
            'production_steady_ms_per_step': (seconds - first_batch_seconds) / iterations * 1000,
            'production_benchmark_steps': iterations,
            'first_batch_seconds': first_batch_seconds,
            'host_build_seconds': host_build_seconds,
            'host_build_ms_per_step': host_build_seconds / iterations * 1000,
            'host_build_fraction': host_build_seconds / seconds,
            'host_build_scope': 'host wall inside plan+build (planning and enqueueing collation), including any '
                                'wait for a free upload buffer while the GPU is behind: an upper bound on host work; '
                                'production vs resident per-step wall says whether the host limits training',
            'host_before_production': host_before, 'host_after_production': host_usage()}


def main():
    started = time.monotonic()
    job_scope()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--iterations', type=int, default=100)
    args = ap.parse_args()
    if args.iterations < 10:
        raise ValueError('profile requires at least 10 measured steps')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    progress(args.out, 'loading_inputs', started)
    use_expandable_segments()
    cfg = InverseTrainConfig()
    values = json.loads(args.config.read_text())
    values.pop('shape', None)
    apply_overrides(cfg, values)
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    torch.manual_seed(cfg.seed)
    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    # The trainer's populations, e180-only structures downsampled (`e180_share`); shape fitted on the host.
    mols, pop = populations(cfg, spectra)
    ds = contrastive_batches(cfg, mols, pop, host_sizes(spectra, cfg))
    shape = ds.shape
    if args.iterations > len(ds):
        raise ValueError('profile requires the requested number of distinct production batches')
    progress(args.out, 'collating_real_buffers', started)
    # Four distinct real full-size batches, not synthetic reduced shapes, collated on the host (inspected below).
    host_collator = HostCollator(shape, spectra, mols)
    buffers = [ds.build(host_collator, *ds.plan(i)) for i in range(4)]
    ranking = ShortlistEval(Path(cfg.ranking_manifest), spectra, shape, cfg.workers)
    input_preparation_seconds = time.monotonic() - started
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in ('src', 'scripts') for p in sorted((ROOT / folder).rglob('*'))
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    from casmi.inverse.data import fp_cache
    from casmi.molgraph import graph_cache
    data_inputs = {}
    cache_roots = {fp_cache().root, graph_cache().root}
    enabled = enabled_training_sources(cfg)
    fp_folders = ('data/corpus/fp', 'data/decoys/fp', 'data/decoys/foreign_fp', 'data/decoys/hard_fp')
    folders = [ROOT / 'data/corpus/spectra_store', ROOT / cfg.splits, fp_cache().root, graph_cache().root,
               *(ROOT / fp_folders[source] for source in enabled)]
    files = {p for folder in folders for p in folder.rglob('*') if p.is_file() and p.suffix != '.lock'}
    from casmi.inverse.train import TABLES
    files.update(ROOT / TABLES[source] for source in enabled)
    if cfg.negative_exclusions:
        manifest_path = ROOT / cfg.negative_exclusions
        files.add(manifest_path)
        exclusion = json.loads(manifest_path.read_text())
        files.update(ROOT / record['path'] for record in exclusion['corrected_splits'].values())
        negative_names = {1: 'decoys', 2: 'foreign', 3: 'hard'}
        files.update(ROOT / exclusion['sources'][negative_names[source]]['corrected_exclusion_mask']['path']
                     for source in enabled if source in negative_names)
    progress(args.out, 'hashing_provenance', started)
    hash_start = time.monotonic()
    for path in sorted(files):
        before = file_stat(path)
        prefix = path.parent in cache_roots and path.name in {'idx.bin', 'val.bin', 'off.bin'}
        digest = file_digest(path, before['size'] if prefix else None)
        after = file_stat(path)
        if before != after and not (prefix and before['inode'] == after['inode'] and after['size'] >= before['size']):
            raise ValueError(f'data input changed during hash: {path}')
        data_inputs[input_identifier(ROOT, path)] = {'sha256': digest, 'stat': before,
                                                  'append_only_prefix': prefix,
                                                  'append_only_collection_part': any(path.is_relative_to(r / 'index') for r in cache_roots) and path.suffix == '.parquet',
                                                  'verify_hash_each_session': path.is_relative_to(ROOT / cfg.splits)}
    provenance_seconds = time.monotonic() - hash_start
    coverage = {'scope': 'four real epoch-zero full-shape training buffers', 'pairs': 0,
                'full_explanations': 0, 'retained_explanations': 0,
                'matched_queries': 0, 'fully_retained_queries': 0,
                'matched_pairs': 0, 'fully_retained_pairs': 0, 'fully_retained_all_pairs': 0}
    if cfg.model.fragment_alternatives:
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
    progress(args.out, 'collator_startup', started)
    # Finish host preparation/provenance before allocating GPU memory; the batch stores go first, as in training.
    device = torch.device('cuda')
    collator, collator_fields = device_collator(cfg, spectra, mols, pop, shape, device)
    progress(args.out, 'compile_and_capture', started)
    model = InverseModel(cfg.model).to(device)
    model.spec.set_seen_libs(spectra.lib_id[pop.train])
    forward = compile_static(model, cfg.compile_mode)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, len(ds))) if cfg.ema_epochs > 0 else None
    static = StaticBatch(shape, device)
    loss_fn = torch.compile(partial(contrastive_loss, cross_weight=cfg.cross_weight), dynamic=False)
    step = ContrastiveStep(model, forward, loss_fn, opts, ema, static, len(stats_names(True)))
    evaluation = GraphedForward(model, forward, static, torch.bfloat16, pool=step.graph_pool)
    start = time.monotonic()
    evaluation(buffers[0])
    torch.cuda.empty_cache()
    for i in range(step.warmup + 1):
        step(buffers[i % len(buffers)])
    torch.cuda.synchronize()
    warmup = time.monotonic() - start
    progress(args.out, 'ranking', started)
    ranking_times = []
    for _ in range(2):
        tick = time.monotonic()
        metrics = ranking(evaluation, model.scale().item(), device)
        torch.cuda.synchronize()
        ranking_times.append(time.monotonic() - tick)
    ema_ranking_seconds = 0.
    if ema is not None:
        tick = time.monotonic()
        with ema.applied():
            ranking(evaluation, model.scale().item(), device)
        torch.cuda.synchronize()
        ema_ranking_seconds = time.monotonic() - tick
    progress(args.out, 'resident_steps', started)
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    for i in range(args.iterations):
        step(buffers[i % len(buffers)])
    torch.cuda.synchronize()
    seconds = time.monotonic() - tick
    progress(args.out, 'production_device_collated_steps', started)
    production = production_steps(ds, collator, step, args.iterations)
    progress(args.out, 'writing_result', started)
    for relative, expected in source_hashes.items():
        if file_digest(ROOT / relative) != expected:
            raise ValueError(f'executing source changed during benchmark: {relative}')
    import rdkit
    import triton
    total_steps = int(cfg.epochs * len(ds))
    evaluations = int(np.ceil(cfg.epochs / cfg.eval_every_epochs))
    # One session: one collator startup, every step at the steady wall, a pipeline refill at the start and after
    # every evaluation but the last, and every raw/EMA ranking.
    estimate = (collator_fields['collator_startup_seconds']
                + production['production_steady_ms_per_step'] / 1000 * total_steps
                + production['first_batch_seconds'] * evaluations
                + (ranking_times[-1] + ema_ranking_seconds) * evaluations)
    result = {'runtime_versions': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                   'triton': triton.__version__, 'rdkit': rdkit.__version__,
                                   'python': sys.version, 'numpy': np.__version__, 'polars': pl.__version__},
              'alternatives_coverage': coverage,
              'input_preparation_seconds': input_preparation_seconds,
              'provenance_seconds': provenance_seconds,
              **collator_fields, **production,
              'batch_bytes': shape.layout()[1],
              'full_recipe_estimated_seconds': estimate,
              'ranking_ema_seconds': ema_ranking_seconds,
              'training_steps_per_epoch': len(ds), 'training_total_steps': total_steps,
              'ranking_evaluations': evaluations,
              'source_hashes': source_hashes, 'data_inputs': data_inputs,
              'protocol_sha256': hashlib.sha256(Path(cfg.ranking_manifest).read_bytes()).hexdigest(),
              'benchmark_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'config': asdict(cfg), 'shape': asdict(shape), 'warmup_seconds': warmup,
              'resident_wall_ms_per_step': seconds / args.iterations * 1000,
              'estimate_excludes': ['session compilation/capture and per-session provenance revalidation; '
                                    'realized cost remains to measure'],
              'estimate_caveats': ['one session: a run split by session_minutes pays the collator startup, compilation '
                                   'and capture again per session',
                                   'batches are planned on the host and collated on the GPU with no loader processes, '
                                   'so epoch boundaries cost nothing beyond their steps; only a session start and the '
                                   'end of an evaluation leave the GPU idle for a pipeline refill'],
              'spectra_per_second': args.iterations * cfg.batch_mols / seconds,
              'ranking_steady_seconds': ranking_times[-1], 'ranking_metrics_diagnostic': metrics,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'finite_parameters': all(torch.isfinite(p).all().item() for p in model.parameters()),
              'finite_train_statistics': bool(torch.isfinite(step.totals).all().item()),
              'useful_gradients': bool(torch.isfinite(step.grad_norm).item() and step.grad_norm.item() > 0),
              'finite_gradients': all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
              'gpu_name': torch.cuda.get_device_name(), 'scope': 'full-shape compute diagnostic; no quality evidence'}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
