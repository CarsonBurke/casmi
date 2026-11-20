"""FCP diagnostic export preserving its frozen model and gate-free W1 peak semantics.

Execute this file with PYTHONPATH pointing at the frozen FCP source. No archived
model is loaded, and no training parameters or likelihood calculation are changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def peak_descriptors(mz, intensity, precursor_mz, tol_ppm, tol_abs):
    """Exact four-descriptor W1 contract, independent of the FCP data module."""
    tol = np.maximum(tol_ppm * 1e-6 * mz, tol_abs)
    iso = ((np.abs(mz[:, None] - mz[None, :] - 1.0033548) <= tol[:, None]) &
           (intensity[None, :] > intensity[:, None])).any(1)
    return np.stack([mz / precursor_mz, (precursor_mz - mz) / 100,
                     intensity / intensity.max(initial=0), iso], 1).astype(np.float32)


def gate_free_density(out, batch, model):
    """Density relative to uniform, excluding the learned noise gate (per spectrum, or a per-peak gate,
    whose `log_item` is already gate-free)."""
    from casmi.forward.likelihood import scatter_lse
    peak_spec = batch['peak_spec'].long()
    e_peak = batch['e_peak'].long()
    e_spec = peak_spec[e_peak]
    dom, mode = batch['domain_id'][e_spec].long(), batch['mode'][e_spec].long()
    mz = batch['e_mz']
    dmz = batch['e_dmz'] - model.offset_ppm[dom, mode] * mz * 1e-6
    var = (model.log_sigma_ppm[dom].exp() * mz * 1e-6).square() + model.log_sigma_abs.exp().square()
    gaussian = -.5 * dmz.square() / var - .5 * torch.log(2 * torch.pi * var)
    if 'peak_log_noise' in out:
        log_dist = out['log_item']
    else:
        # log_noise = log(sigmoid(t)); expm1 is stable over the bounded gate.
        gate = torch.log(-torch.expm1(out['log_noise']))
        log_dist = out['log_item'] - gate[batch['row_spec'].long(), None]
    edge = log_dist.reshape(-1)[batch['e_item'].long()] + gaussian
    return scatter_lse(edge, e_peak, len(peak_spec)) + batch['log_range'][peak_spec]


class PeakExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        out = self.model(batch)
        return {'spec_ll': out['spec_ll'], 'explained': out['explained'],
                'peak_dens': gate_free_density(out, batch, self.model)}


class PackedPeaks(IterableDataset):
    def __init__(self, store, collator, units, costs, bases, spectrum_positions, completed_parts=(), completed_groups=()):
        from casmi.forward.data import pack_greedy
        self.store, self.collator = store, collator
        ends = pack_greedy(costs, collator.shape.limits())
        self.parts = [(units[a:b], bases[a:b], spectrum_positions[a:b])
                      for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]
        self.completed_parts = set(completed_parts)
        self.completed_groups = set(completed_groups)

    def __iter__(self):
        from casmi.forward.data import MoleculeSource
        from casmi.forward.train import collate_fitting
        worker = get_worker_info()
        for i, (units, bases, spectrum_positions) in enumerate(self.parts):
            if worker is not None and i % worker.num_workers != worker.id:
                continue
            if i in self.completed_groups:
                continue
            owners = np.concatenate([np.full(len(specs), item) for item, _, specs in units])
            offsets = np.concatenate(bases)
            spectrum_positions = np.concatenate(spectrum_positions)
            parts = collate_fitting(self.collator, [(MoleculeSource(self.store, m), s) for _, m, s in units])
            for part_index, (_, batch) in enumerate(parts):
                n = batch['n_spectra']
                batch['owner'] = torch.from_numpy(owners[:n])
                batch['base'] = torch.from_numpy(offsets[:n])
                batch['spectrum_position'] = torch.from_numpy(spectrum_positions[:n])
                batch['part_key'] = f'{i}:{part_index}'
                batch['part_count'] = len(parts)
                owners, offsets, spectrum_positions = owners[n:], offsets[n:], spectrum_positions[n:]
                if batch['part_key'] not in self.completed_parts:
                    yield batch
            if len(owners):
                raise ValueError('collation lost spectra')


def peak_positions(slot: np.ndarray, bases: np.ndarray):
    """Map collated real peaks to their candidate-local export; padding is omitted."""
    real = slot < len(bases)
    slots = slot[real]
    padding_in_middle = (~real).any() and real[np.flatnonzero(~real)[0]:].any()
    if np.any(np.diff(slots) < 0) or padding_in_middle:
        raise ValueError('collated peaks are not contiguous by spectrum')
    count = np.bincount(slots, minlength=len(bases))
    first = np.cumsum(count) - count
    positions = bases[slots] + np.arange(len(slots)) - first[slots]
    return real, positions


def verify_candidate_cache(path):
    """Producer hashes bind immutable payload stats, checked without rereading giant arrays."""
    metadata = path / 'transfer_cache.json'
    if not (path / 'COMPLETED').exists() or not metadata.exists():
        raise ValueError('complete separately queued transfer candidate cache required')
    cache = json.loads(metadata.read_text())
    if cache.get('status') != 'complete' or (path / 'COMPLETED').read_text().strip() != file_hash(metadata):
        raise ValueError('transfer cache completion digest is invalid')
    if cache['smiles_sha256'] != file_hash(path / 'smiles.parquet'):
        raise ValueError('transfer cache SMILES mapping changed')
    for name, entry in cache['files'].items():
        stat = (path / name).stat()
        observed = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}
        if any(entry.get(key) != value for key, value in observed.items()):
            raise ValueError('transfer cache payload metadata changed: ' + name)
    return cache


def prepared_plan(args, cfg):
    """Full original shortlist and prepared fragments; no hidden cache build in a GPU lease."""
    from casmi.forward.data import item_costs
    from casmi.forward.train import fit_batch_shape, make_collator
    from casmi.molstore import MolStore
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    candidates = pl.read_parquet(args.candidates).select('qid', 'ik14', 'smiles').sort('qid', 'ik14')
    if candidates.select('qid', 'ik14').unique().height != candidates.height:
        raise ValueError('duplicate candidate keys')
    verify_candidate_cache(args.molstore)
    cached = pl.read_parquet(args.molstore / 'smiles.parquet')['smiles'].to_list()
    if cached != sorted(set(candidates['smiles'])):
        raise ValueError('prepared cache does not match the exact full shortlist SMILES')
    index = dict(zip(cached, range(len(cached)), strict=True))
    store, spectra = MolStore(args.molstore), SpectrumStore(args.spectra)
    if len(store) != len(cached):
        raise ValueError('prepared cache structure-count mismatch')
    queries = dict(read_queries(args.queries).select('qid', 'spectra').iter_rows())
    lengths = np.diff(spectra.peak_off)
    mols = np.array([index[s] for s in candidates['smiles']])
    ok = store.status[mols] != 2
    items = [(i, int(m), list(queries[q])) for i, (m, q, valid) in
             enumerate(zip(mols, candidates['qid'], ok, strict=True)) if valid]
    if not items:
        raise ValueError('no supported export candidates')
    counts, acquisition_counts = np.zeros(candidates.height, np.int64), np.zeros(candidates.height, np.int64)
    for i, _, specs in items:
        counts[i] = np.minimum(lengths[specs], cfg.max_peaks).sum()
        acquisition_counts[i] = len(specs)
    offsets, acquisition_offsets = np.r_[0, counts.cumsum()], np.r_[0, acquisition_counts.cumsum()]
    units, bases, spectrum_positions = [], [], []
    for i, m, specs in items:
        kept = np.minimum(lengths[specs], cfg.max_peaks)
        per_spec = offsets[i] + np.r_[0, kept.cumsum()[:-1]]
        for start in range(0, len(specs), cfg.spectra_per_mol):
            end = min(start + cfg.spectra_per_mol, len(specs))
            units.append((i, m, specs[start:end]))
            bases.append(per_spec[start:end])
            spectrum_positions.append(acquisition_offsets[i] + np.arange(start, end))
    costs = item_costs(store, lengths, [(m, s) for _, m, s in units], cfg.max_peaks)
    if cfg.architecture == 'rag':
        raise ValueError('transfer export does not bind retrieval neighbours for its spectra')
    # The recipe's shape and collator: per-peak noise models need the spectrum peak features.
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    collator = make_collator(spectra, shape, cfg)
    return dict(candidates=candidates, spectra=spectra, queries=queries, store=store, ok=ok, items=items,
                counts=counts, offsets=offsets, acquisition_counts=acquisition_counts,
                acquisition_offsets=acquisition_offsets, units=units, bases=bases,
                spectrum_positions=spectrum_positions, costs=costs, shape=shape, collator=collator)


def checkpoint_progress(path, arrays, completed, context, part_counts=None):
    # Per-acquisition scores and per-peak densities are assigned, never accumulated.
    # Repeating a partially published batch after interruption therefore cannot double count it.
    for array in arrays:
        array.flush()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'context': context, 'completed_parts': sorted(completed),
                                       'part_counts': part_counts or {}}, indent=2))
    temporary.replace(path)


def export(args):
    if not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        raise ValueError("session_minutes must be finite and positive")
    session_start = time.monotonic()
    spec = importlib.util.spec_from_file_location('fcp_frozen_coordinator', Path(__file__).with_name('coordinator.py'))
    coordinator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(coordinator)
    coordinator.verify_worker(args.manifest, 'fcp_source', Path(__file__))
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.device import amp_dtype
    from casmi.forward.score import load_model
    final_out = args.out
    verify_candidate_cache(args.molstore)
    expected_inputs = {str(p): file_hash(p) for p in
                       (args.checkpoint, args.candidates, args.queries, args.manifest, Path(__file__),
                        args.molstore / 'transfer_cache.json', args.molstore / 'COMPLETED')}
    if final_out.exists():
        completion = json.loads((final_out / 'complete.json').read_text())
        if completion.get('inputs') != expected_inputs:
            raise ValueError('completed export belongs to different execution inputs')
        for name, expected in completion['outputs'].items():
            if file_hash(final_out / name) != expected:
                raise ValueError('completed export payload changed: ' + name)
        for name in ('written.npy', 'spec_ll.npy', 'spec_explained.npy', 'progress.json'):
            (final_out / name).unlink(missing_ok=True)
        return
    args.out = final_out.with_name(final_out.name + '.partial')
    use_expandable_segments()
    device = torch.device('cuda')
    if amp_dtype() != torch.bfloat16:
        raise ValueError('transfer requires BF16')
    model, cfg = load_model(args.checkpoint, device)
    plan = prepared_plan(args, cfg)
    candidates, spectra, queries = plan['candidates'], plan['spectra'], plan['queries']
    offsets, counts, ok = plan['offsets'], plan['counts'], plan['ok']
    collator, shape = plan['collator'], plan['shape']
    context = {'inputs': expected_inputs, 'shape': shape.__dict__, 'workers': args.workers,
               'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda}}
    progress = args.out / 'progress.json'
    completed, part_counts = set(), {}
    if args.out.exists():
        if not progress.exists():
            raise ValueError('unpublished export lacks resumable progress; inspect rather than delete')
        previous = json.loads(progress.read_text())
        if previous['context'] != context:
            raise ValueError('export resume inputs/configuration changed')
        completed = set(previous['completed_parts'])
        part_counts = previous.get('part_counts', {})
    else:
        args.out.mkdir(parents=True)
    shapes = {'dens.npy': (int(offsets[-1]),), 'written.npy': (int(offsets[-1]),),
              'spec_ll.npy': (int(plan['acquisition_offsets'][-1]),),
              'spec_explained.npy': (int(plan['acquisition_offsets'][-1]),)}
    arrays = {}
    for name, array_shape in shapes.items():
        path = args.out / name
        if path.exists():
            arrays[name] = np.load(path, mmap_mode='r+')
            if arrays[name].shape != array_shape:
                raise ValueError('export resume array shape changed: ' + name)
        else:
            dtype = np.bool_ if name == 'written.npy' else (np.float16 if name == 'dens.npy' else np.float64)
            arrays[name] = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=array_shape)
            arrays[name][:] = False if name == 'written.npy' else np.nan
    density, written = arrays['dens.npy'], arrays['written.npy']
    spec_ll, spec_explained = arrays['spec_ll.npy'], arrays['spec_explained.npy']
    if not progress.exists():
        checkpoint_progress(progress, arrays.values(), completed, context, part_counts)
    completed_groups = {int(group) for group, n in part_counts.items()
                        if all(f'{group}:{part}' in completed for part in range(n))}
    dataset = PackedPeaks(plan['store'], collator, plan['units'], plan['costs'], plan['bases'],
                          plan['spectrum_positions'], completed, completed_groups)
    loader_kwargs = {'num_workers': args.workers, 'pin_memory': False}
    if args.workers:
        loader_kwargs['prefetch_factor'] = 2
    loader = DataLoader(dataset, batch_size=None, **loader_kwargs)
    wrapper = PeakExport(model).eval()
    compiled = GraphedForward(wrapper, compile_static(wrapper, cfg.compile_mode), StaticBatch(shape, device), amp_dtype())
    last_checkpoint = time.monotonic()
    for batch in loader:
        out = compiled(batch['buf'])
        n = batch['n_spectra']
        spec_pos = batch['spectrum_position'].numpy()
        # Assignment is idempotent even if a process dies after these writes and before progress rename.
        spec_ll[spec_pos] = out['spec_ll'][:n].double().cpu().numpy()
        spec_explained[spec_pos] = out['explained'][:n].double().cpu().numpy()
        slot = shape.views(batch['buf'].numpy())['peak_spec']
        real, pos = peak_positions(slot, batch['base'].numpy())
        density[pos] = out['peak_dens'].cpu().numpy()[real].astype(np.float16)
        written[pos] = True
        completed.add(batch['part_key'])
        part_counts[batch['part_key'].split(':', 1)[0]] = batch['part_count']
        now = time.monotonic()
        if now - last_checkpoint >= 120 or now - session_start >= args.session_minutes * 60:
            checkpoint_progress(progress, arrays.values(), completed, context, part_counts)
            last_checkpoint = now
            if now - session_start >= args.session_minutes * 60:
                print(f'export session saved {len(completed)} packed parts', flush=True)
                raise SystemExit(75)
    checkpoint_progress(progress, arrays.values(), completed, context, part_counts)
    verify_candidate_cache(args.molstore)
    if not written.all() or np.isnan(density).any() or not np.isfinite(spec_ll).all() or not np.isfinite(spec_explained).all():
        raise ValueError('incomplete/nonfinite peak export')
    # reduceat repeats empty rows; cumulative sums preserve zero-acquisition failures explicitly.
    aoff = plan['acquisition_offsets']
    ll = np.diff(np.r_[0., np.cumsum(spec_ll)][aoff])
    explained = np.diff(np.r_[0., np.cumsum(spec_explained)][aoff])
    qrows, descriptors, weights, qoff = [], [], [], 0
    for qid in candidates['qid'].unique().sort():
        before = qoff
        for sid in queries[qid]:
            mz, intensity = collator.peaks(sid)
            if not len(mz):
                continue
            weight = intensity.astype(np.float64) ** cfg.intensity_power
            descriptors.append(peak_descriptors(mz, intensity, float(spectra.precursor_mz[sid]), collator.tol_ppm, collator.tol_abs))
            weights.append((weight / weight.sum()).astype(np.float32))
            qoff += len(mz)
        qrows.append({'qid': qid, 'peak_off': before, 'n_peaks': qoff - before})
    pl.DataFrame(qrows).write_parquet(args.out / 'queries.parquet')
    np.save(args.out / 'desc.npy', np.concatenate(descriptors) if descriptors else np.zeros((0, 4), np.float32))
    np.save(args.out / 'w.npy', np.concatenate(weights) if weights else np.zeros(0, np.float32))
    candidates.select('qid', 'ik14').with_columns(pl.Series('peak_off', offsets[:-1]), pl.Series('n_peaks', counts)).with_columns(
        pl.when(pl.col('n_peaks') > 0).then(pl.col(c)).alias(c) for c in ('peak_off', 'n_peaks')).write_parquet(args.out / 'cands.parquet')
    ns = np.array([len(queries[q]) for q in candidates['qid']])
    supported = ok & (ns > 0)
    ll[~supported], explained[~supported] = np.nan, np.nan
    mean_explained = np.divide(explained, ns, out=np.full_like(explained, np.nan), where=ns > 0)
    candidates.select('qid', 'ik14').with_columns(pl.Series('fwd_ll', ll, nan_to_null=True),
        pl.Series('fwd_explained', mean_explained, nan_to_null=True)).write_parquet(args.out / 'scores.parquet')
    (args.out / 'max_peaks.txt').write_text(str(cfg.max_peaks))
    # Publish final outputs before deleting resume state. A crash during cleanup
    # leaves a valid completion marker whose public payload can still be verified.
    public = ('dens.npy', 'queries.parquet', 'desc.npy', 'w.npy', 'cands.parquet', 'scores.parquet', 'max_peaks.txt')
    temporary = args.out / 'complete.tmp'
    temporary.write_text(json.dumps({'shape': shape.__dict__, 'candidates': candidates.height,
        'peaks': int(offsets[-1]), 'semantics': 'gate-free item density + log_range', 'packed_parts': len(completed),
        'inputs': expected_inputs, 'outputs': {name: file_hash(args.out / name) for name in public}}, indent=2))
    temporary.replace(args.out / 'complete.json')
    args.out.rename(final_out)
    del arrays, written, spec_ll, spec_explained, density
    for name in ('written.npy', 'spec_ll.npy', 'spec_explained.npy', 'progress.json'):
        (final_out / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--spectra', type=Path, required=True)
    parser.add_argument('--molstore', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--session-minutes', type=float, default=25.)
    parser.add_argument('--manifest', type=Path, required=True)
    export(parser.parse_args())


if __name__ == '__main__':
    main()
