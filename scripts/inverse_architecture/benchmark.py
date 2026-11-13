"""Full production-shape compiled/captured training and resident shortlist cost.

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
from torch.utils.data import DataLoader

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.inverse.model import InverseModel, hidden_matrices
from casmi.inverse.provenance import file_digest, file_stat, input_identifier
from casmi.inverse.ranking import ShortlistEval
from casmi.inverse.train import (
    ROOT,
    ContrastiveBatches,
    ContrastiveStep,
    InverseTrainConfig,
    MoleculeData,
    contrastive_loss,
    enabled_training_sources,
    fit_capacity,
    make_shape,
    stats_names,
    usable_spectra,
)
from casmi.spectra import SpectrumStore
from casmi.training import EMA, ema_decay, group_by_mol, make_optimizers
from casmi.usage import Scope, process


@cache
def job_scope() -> Scope:
    """The job's cgroup totals (DataLoader workers included), from the first call on: call it as the job starts."""
    return Scope()


def host_usage() -> dict:
    """This process's counters (`casmi.usage.process`), the job cgroup's (`casmi.usage.Scope`, which counts the
    DataLoader workers whether or not they have been reaped); memory pressure is explicitly machine-wide."""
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
    if cfg.negative_exclusions:
        from casmi.inverse.provenance import verify_corrected_splits
        verify_corrected_splits(ROOT, Path(cfg.negative_exclusions), ROOT / cfg.splits)
    held = np.load(ROOT / cfg.splits / 'train_excluded_mols.npy')
    mols = MoleculeData(held, graphs=True, negative_exclusions=cfg.negative_exclusions,
                        enabled_sources=enabled_training_sources(cfg))
    train = usable_spectra(spectra, mols, cfg)
    train[np.isin(spectra.mol_id, held)] = False
    train[np.load(ROOT / cfg.splits / 'train_excluded_spectra.npy')] = False
    groups = group_by_mol(np.flatnonzero(train), spectra.mol_id)
    libs = pl.read_parquet(ROOT / 'data/corpus/structures.parquet', columns=['mol_id', 'libs'])
    down = libs.filter(pl.col('libs') == pl.lit(['enveda-180']))['mol_id'].to_numpy()
    ds = ContrastiveBatches(groups, mols, spectra, cfg, cfg.seed, downsampled=down)
    if args.iterations > len(ds):
        raise ValueError('profile requires the requested number of distinct production batches')
    shape = ds.shape = make_shape(cfg, *fit_capacity(ds))
    progress(args.out, 'collating_real_buffers', started)
    # Four distinct real full-size batches, not synthetic reduced shapes.
    buffers = [ds.build(*ds.plan(i)) for i in range(4)]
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
    progress(args.out, 'compile_and_capture', started)
    # Finish host preparation/provenance before allocating model/graph memory.
    device = torch.device('cuda')
    model = InverseModel(cfg.model).to(device)
    model.spec.set_seen_libs(spectra.lib_id[train])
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
    progress(args.out, 'production_loader_steps', started)
    host_before = host_usage()
    tick = time.monotonic()
    ds.stop = args.iterations
    loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=False,
                        **({'prefetch_factor': 2} if cfg.workers else {}))
    iterator = iter(loader)
    loader_wait_seconds = 0.
    for _ in range(args.iterations):
        wait_start = time.monotonic()
        item = next(iterator)
        loader_wait_seconds += time.monotonic() - wait_start
        step(item['buf'])
    # Consume StopIteration so worker teardown is part of production cost and
    # workers cannot prefetch batches beyond the measured population.
    wait_start = time.monotonic()
    if next(iterator, None) is not None:
        raise ValueError('production iterator exceeded its measured bound')
    loader_wait_seconds += time.monotonic() - wait_start
    torch.cuda.synchronize()
    production_seconds = time.monotonic() - tick
    del iterator, loader
    host_after = host_usage()
    progress(args.out, 'writing_result', started)
    for relative, expected in source_hashes.items():
        if file_digest(ROOT / relative) != expected:
            raise ValueError(f'executing source changed during benchmark: {relative}')
    import rdkit
    import triton
    result = {'runtime_versions': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                   'triton': triton.__version__, 'rdkit': rdkit.__version__,
                                   'python': sys.version, 'numpy': np.__version__, 'polars': pl.__version__},
              'alternatives_coverage': coverage,
              'input_preparation_seconds': input_preparation_seconds,
              'provenance_seconds': provenance_seconds,
              'loader_wait_seconds': loader_wait_seconds,
              'loader_wait_fraction': loader_wait_seconds / production_seconds,
              'host_before_production': host_before, 'host_after_production': host_after,
              'batch_bytes': shape.layout()[1],
              'prefetched_batch_bytes': shape.layout()[1] * cfg.workers * 2,
              'full_recipe_estimated_seconds': production_seconds / args.iterations * int(cfg.epochs * len(ds))
                  + (ranking_times[-1] + ema_ranking_seconds) * np.ceil(cfg.epochs / cfg.eval_every_epochs),
              'ranking_ema_seconds': ema_ranking_seconds,
              'training_steps_per_epoch': len(ds), 'training_total_steps': int(cfg.epochs * len(ds)),
              'ranking_evaluations': int(np.ceil(cfg.epochs / cfg.eval_every_epochs)),
              'source_hashes': source_hashes, 'data_inputs': data_inputs,
              'protocol_sha256': hashlib.sha256(Path(cfg.ranking_manifest).read_bytes()).hexdigest(),
              'benchmark_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'config': asdict(cfg), 'shape': asdict(shape), 'warmup_seconds': warmup,
              'resident_wall_ms_per_step': seconds / args.iterations * 1000,
              'production_wall_ms_per_step': production_seconds / args.iterations * 1000,
              'production_benchmark_steps': args.iterations,
              'estimate_excludes': ['session startup/compiler and per-session provenance revalidation; realized cost remains to measure'],
              'estimate_caveats': ['production step estimate includes a complete measured loader lifecycle; '
                                   'extrapolation conservatively repeats startup/teardown more often than long training intervals'],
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
