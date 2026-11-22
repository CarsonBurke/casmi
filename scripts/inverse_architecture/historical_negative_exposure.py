"""Conditional historical negative replay. Run the full CPU audit only inside mlq.

No model executes. Saved recipes/shapes and today's bound input/source bytes are
replayed; absent historical source/input provenance prevents an actual-gradient claim.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

import casmi
from casmi.config import apply_overrides
from casmi.inverse.collate import HostCollator
from casmi.inverse.data import InverseShape
from casmi.inverse.provenance import file_digest
from casmi.inverse.train import (
    DECOY,
    ContrastiveBatches,
    InverseTrainConfig,
    MoleculeData,
    group_by_mol,
    usable_spectra,
)
from casmi.spectra import SpectrumStore


def loss_exposure(views, slot: int, cross_weight: float) -> dict:
    """Mirror contrastive_loss's validity/hash exclusion, without a model forward."""
    def array(value):
        return value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    valid = array(views['mol_valid'])
    hashes = array(views['mol_hash'])
    targets = array(views['target_hash'])
    batch = len(targets)
    candidates = (len(valid) - 1) // batch
    counted = array(views['spec_valid']) & valid[np.arange(batch) * candidates]
    retrieval = counted & (targets != hashes[slot]) & bool(valid[slot])
    owner = slot // candidates
    cross = bool(valid[slot] and counted[owner] and slot % candidates and cross_weight > 0)
    return {'collated': bool(valid[slot]), 'retrieval_negative_queries': int(retrieval.sum()),
            'cross_negative_queries': int(cross), 'counted_queries': int(counted.sum())}


def checkpoint_metadata(path: Path) -> dict:
    state = torch.load(path, map_location='cpu', weights_only=False)
    fields = ('step', 'epoch', 'in_epoch', 'best', 'weights')
    result = {key: state[key] for key in fields if key in state}
    result['top_level_keys'] = sorted(state)
    result['rng_fields'] = [key for key in state if 'rng' in key.lower()]
    return result


def reachable_batches(order, batch_size: int, reachable_owners) -> np.ndarray:
    """All full batches that could draw a conflict; discarded tail has no optimizer step."""
    full = len(order) // batch_size
    chunks = np.asarray(order)[:full * batch_size].reshape(full, batch_size)
    return np.flatnonzero(np.isin(chunks, np.asarray(sorted(reachable_owners))).any(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('runs/inverse/v3_frag'))
    parser.add_argument('--conflicts', type=Path, default=Path('data/tmp/inverse_architecture/decoys_heldout_negative_conflicts.parquet'))
    parser.add_argument('--queries', type=Path, nargs='+', default=[Path('data/tmp/fcp/dev_queries.parquet'), Path('data/tmp/fcp/outer_queries.parquet')])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--submission-manifest', type=Path)
    args = parser.parse_args()
    if args.submission_manifest:
        submitted = json.loads(args.submission_manifest.read_text())
        for path, expected in submitted['file_sha256'].items():
            if file_digest(Path(path)) != expected:
                raise ValueError(f'queued bound source/input changed: {path}')
    if args.out.exists():
        raise ValueError('preserve existing audit output; choose a new directory')
    args.out.mkdir(parents=True)
    values = json.loads((args.baseline / 'config.json').read_text())
    shape_values = values.pop('shape')
    cfg = InverseTrainConfig()
    apply_overrides(cfg, values)
    if cfg.negative_exclusions or cfg.foreign or cfg.hard:
        raise ValueError('protocol requires historical ordinary-decoy-only stored-key exclusion')
    shape = InverseShape(**shape_values)
    sources = [Path(__file__).resolve(), *Path(casmi.__file__).resolve().parent.rglob('*.py')]
    inputs = [args.baseline / 'config.json', args.baseline / 'best.pt', args.baseline / 'last.pt',
              args.conflicts, *args.queries, *Path(cfg.splits).glob('*'), Path('data/corpus/structures.parquet')]
    inputs += [Path('data/decoys') / f'{name}.parquet' for name in ('decoys', 'foreign', 'hard')]
    inputs += list(Path('data/corpus/spectra_store').glob('*'))
    for folder in ('data/corpus/fp', 'data/decoys/fp'):
        inputs += list(Path(folder).glob('*'))
    # MoleculeData constructs lengths for every source, but foreign/hard payloads
    # never enter this ordinary-only recipe's plans or collator.
    for folder in ('data/decoys/foreign_fp', 'data/decoys/hard_fp'):
        inputs.append(Path(folder) / 'off.npy')
    run_state = args.baseline / 'run_state.json'
    if run_state.exists():
        inputs.append(run_state)
    # Exact graph-cache prefixes are bound after resolving today's source rows.
    before = {str(p): file_digest(p) for p in inputs + sources if p.is_file()}
    checkpoints = {name: checkpoint_metadata(args.baseline / f'{name}.pt') for name in ('best', 'last')}
    conflicts = pl.read_parquet(args.conflicts)
    conflict_rows = set(conflicts['row'].to_list())
    held = np.load(Path(cfg.splits) / 'train_excluded_mols.npy')
    spectra = SpectrumStore()
    mols = MoleculeData(held, graphs=True)  # Intentionally original stored-key exclusion.
    from casmi.molgraph import graph_cache
    cache = graph_cache()
    cache_inputs = {str(path): {'bytes': path.stat().st_size, 'sha256': file_digest(path)}
                    for path in cache.root.rglob('*') if path.is_file() and path.suffix in {'.bin', '.parquet'}}
    eligible = usable_spectra(spectra, mols, cfg)
    eligible[np.isin(spectra.mol_id, held)] = False
    eligible[np.load(Path(cfg.splits) / 'train_excluded_spectra.npy')] = False
    groups = group_by_mol(np.flatnonzero(eligible), spectra.mol_id)
    structures = pl.read_parquet('data/corpus/structures.parquet', columns=['mol_id', 'libs'])
    down = structures.filter(pl.col('libs') == pl.lit(['enveda-180']))['mol_id'].to_numpy()
    ds = ContrastiveBatches(groups, mols, cfg, cfg.seed, downsampled=down)
    ds.shape = shape
    collator = HostCollator(shape, spectra, mols)
    total = int(cfg.epochs * len(ds))
    # Last and selected checkpoints may contain distinct completed exposure counts.
    last_step = checkpoints['last'].get('step')
    best_step = checkpoints['best'].get('step')
    reachable = {}
    owners = np.asarray(sorted(groups), dtype=np.int64)
    for row in conflict_rows:
        if mols.decoy_ok[row]:
            # Exactly decoy_rows' range, graph usability, historical held-out
            # mask and owner hash exclusion, without enumerating every decoy.
            possible = ((mols.lo[owners] <= row) & (row < mols.hi[owners]) &
                        (mols.hashes[DECOY][row] != mols.hashes[0][owners]))
            if possible.any():
                reachable[row] = owners[possible].tolist()
    records = []
    reachable_owners = {owner for owners in reachable.values() for owner in owners}
    covered_steps = exact_plans = collated_plans = 0
    epoch_coverage = []
    for epoch in range(int(np.ceil(cfg.epochs))):
        ds.epoch = epoch
        remaining = min(len(ds), total - epoch * len(ds))
        possible = reachable_batches(ds.order(), cfg.batch_mols, reachable_owners)
        possible = possible[possible < remaining]
        covered_steps += remaining
        exact_plans += len(possible)
        epoch_coverage.append({'epoch': epoch, 'covered_steps': remaining,
                               'exact_planned_batches': len(possible),
                               'owner_proven_skipped_batches': remaining - len(possible)})
        # Batch RNG is keyed by seed/epoch/batch. Planning an earlier batch cannot
        # affect a later draw, so owner-based pruning preserves the full recipe.
        for batch_index in possible:
            batch_index = int(batch_index)
            step = epoch * len(ds) + batch_index
            plan = ds.plan(batch_index)
            chunk, spec, src, rows, slots, _ = plan
            hit = [i for i, (source, row) in enumerate(zip(src, rows, strict=True))
                   if source == DECOY and int(row) in conflict_rows]
            if hit:
                packed = ds.shape.views(ds.build(collator, *plan))
                collated_plans += 1
                for index in hit:
                    slot = int(slots[index])
                    records.append({'step': step + 1, 'epoch': epoch, 'batch': batch_index,
                                    'row': int(rows[index]), 'slot': slot,
                                    'owner': int(chunk[slot // shape.slots_per_spectrum]),
                                    'spectrum': int(spec[slot // shape.slots_per_spectrum]),
                                    'within_last_saved_steps': step < last_step if last_step is not None else None,
                                    'within_selected_saved_steps': step < best_step if best_step is not None else None,
                                    **loss_exposure(packed, slot, cfg.cross_weight)})
        print(json.dumps({**epoch_coverage[-1], 'conflict_draws': len(records)}), flush=True)
    if covered_steps != total:
        raise ValueError('full recipe coverage accounting failed')
    query_frames = [pl.read_parquet(path).with_columns(pl.lit(str(path)).alias('query_source')) for path in args.queries]
    keys = set(conflicts['metric_key'].to_list())
    query_matches = pl.concat(query_frames, how='diagonal_relaxed').filter(pl.col('metric_key').is_in(sorted(keys)))
    query_matches.write_parquet(args.out / 'affected_queries.parquet')
    conflicts.with_columns(pl.col('row').map_elements(lambda row: len(reachable.get(row, [])), return_dtype=pl.Int64)
                           .alias('reachable_eligible_owners')).write_parquet(args.out / 'potential_conflicts.parquet')
    if records:
        pl.DataFrame(records).write_parquet(args.out / 'replayed_draws.parquet')
    def summarize(selected):
        return {'draws': len(selected), 'collated': sum(r['collated'] for r in selected),
                'retrieval_negative_queries': sum(r['retrieval_negative_queries'] for r in selected),
                'cross_negative_queries': sum(r['cross_negative_queries'] for r in selected)}
    for path, expected in before.items():
        if file_digest(Path(path)) != expected:
            raise ValueError(f'bound input/source changed during replay: {path}')
    for path, expected in cache_inputs.items():
        if file_digest(Path(path), expected['bytes']) != expected['sha256']:
            raise ValueError(f'bound graph-cache prefix changed during replay: {path}')
    report = {'status': 'conditional_replay_complete', 'recipe': asdict(cfg), 'saved_shape': shape_values,
              'checkpoints': checkpoints, 'planned_steps': total, 'eligible_owners': len(groups),
              'covered_steps': covered_steps, 'exact_planned_batches': exact_plans,
              'owner_proven_skipped_batches': covered_steps - exact_plans,
              'actually_collated_batches': collated_plans, 'epoch_coverage': epoch_coverage,
              'potential_conflict_rows': len(conflict_rows), 'reachable_conflict_rows': len(reachable),
              'reachable_owners_by_row': reachable, 'full_recipe': summarize(records),
              'last_saved_exposure': summarize([r for r in records if r['within_last_saved_steps']]) if last_step is not None else None,
              'selected_saved_exposure': summarize([r for r in records if r['within_selected_saved_steps']]) if best_step is not None else None,
              'affected_queries': query_matches.select([c for c in ('qid', 'pool', 'cls', 'metric_key', 'query_source') if c in query_matches.columns]).to_dicts(),
              'file_sha256': before, 'graph_cache_prefixes': cache_inputs,
              'recorded_run_state': json.loads(run_state.read_text()) if run_state.exists() else None,
              'limitations': ['Conditional replay using current bound code/data and saved recipe/shape; historical source/input bytes were not recovered.',
                              'Saved step/RNG metadata bounds replay exposure but does not prove historical candidate draws or gradients.',
                              'No model forward/backward; reported supervision follows replayed collator validity and loss masks.',
                              'Foreign/hard are not trained by this saved recipe; this script audits ordinary decoy conflicts only.']}
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
