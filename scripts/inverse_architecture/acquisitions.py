#!/usr/bin/env python3
"""Matched frozen-state acquisition contrast. Run GPU commands exclusively through mlq.

Evidence NPZ: features[N,A,D], valid[N,A], qid[N], candidate_key[N], truth_key[N],
split[N] (train/development/outer), cell[N]. All string fields are Unicode arrays.
Manifest JSON: feature_names, baseline_training_keys (JSON file of metric-equivalence keys),
baseline_heldout_keys (same), checkpoint_sha256, candidate_sha256, source_sha256,
protocol_sha256, evidence_sha256, metric_equivalence, clean_dependencies.
No held-out equivalent may supervise readout training, and no baseline training equivalent
may occur in development/outer. Historical contaminated evidence is rejected for this contrast.

Recipe JSON: epochs, batch_queries, learning_rate, weight_decay, selection_weights {cell:weight}.
Checkpoint selection is development weighted MRR@25; outer is read only after all arm fits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from casmi.inverse.acquisition_storage import (
    apply_execution_migration,
    array_spec,
    atomic_checkpoint,
    atomic_json,
    check_space,
    commit_chunk,
    evidence_lock,
    initialize_arrays,
    policy,
    stage_uncommitted_pairs,
    validate_array,
)
from casmi.inverse.acquisition_storage import resolve_policy as resolve_policy
from casmi.inverse.acquisitions import AcquisitionConfig, AcquisitionReadout, shared_initialization

ARMS = ('set', 'independent', 'scalar')


class PredictionSessionComplete(Exception):
    """Durable prediction progress reached this lease's session budget."""


def extraction_chunks(queries, candidate_counts, max_spectra=2048, max_candidates=16384):
    """Bound live frozen-tower state by whole real query groups, with no population sampling."""
    chunks, pending, spectra, candidates = [], [], 0, 0
    for qid, acquisition_count in queries:
        count = candidate_counts.get(qid, 0)
        if not count:
            continue
        if acquisition_count > max_spectra or count > max_candidates:
            raise ValueError(f'query {qid} exceeds declared extraction shape budgets; widen prospectively')
        if pending and (spectra + acquisition_count > max_spectra or candidates + count > max_candidates):
            chunks.append(pending)
            pending, spectra, candidates = [], 0, 0
        pending.append(qid)
        spectra += acquisition_count
        candidates += count
    if pending:
        chunks.append(pending)
    return chunks


def source_binding():
    paths = [Path(__file__).resolve()]
    root = paths[0].parents[2]
    paths += list((root / 'src/casmi').rglob('*.py'))
    paths += list((root / 'scripts/inverse_architecture').glob('*.py'))
    paths += [root / 'tests/test_inverse_acquisitions.py', root / 'tests/test_inverse_acquisition_storage.py', root / 'tests/test_inverse_scoring_context.py', root / 'configs/inverse_architecture/acquisitions.json']
    return {str(path.relative_to(root)): sha256(path) for path in sorted(set(paths))}


def storage_plan(queries, candidates, pairs, graph_dim, metadata_dim):
    """Scan every frozen identity, retaining fixed-width lossless Unicode arrays."""
    import polars as pl

    if candidates['qid'].null_count() or queries['qid'].null_count():
        raise ValueError('null frozen query identity')
    joined = candidates.select('qid').join(queries.select('qid', 'metric_key', 'split', 'cell'),
                                           on='qid', how='left', maintain_order='left')
    fields = {'qid': candidates['qid'].cast(pl.String), 'candidate_key': candidates['metric_key'],
              'truth_key': joined['metric_key'], 'split': joined['split'], 'cell': joined['cell']}
    if 'formula' in queries.columns:
        formulas = candidates.select('qid').join(queries.select('qid', 'formula'),
                                                 on='qid', how='left', maintain_order='left')
        fields.update(candidate_formula=candidates['formula'], truth_formula=formulas['formula'])
    arrays = {'scores.npy': array_spec((pairs, 3), np.float32),
              'states.npy': array_spec((pairs, graph_dim), np.float16),
              'metadata.npy': array_spec((pairs, metadata_dim), np.float32),
              'written.npy': array_spec((pairs,), bool),
              'offsets.npy': array_spec((candidates.height + 1,), np.int64)}
    for name, values in fields.items():
        # NumPy's existing object-array astype(str) spells nulls 'None'.
        # Preserve invalid candidate rows and the exact lossless export.
        width = max(1, int(values.cast(pl.String).fill_null('None').str.len_chars().max()))
        arrays[name + '.npy'] = array_spec((candidates.height,), f'U{width}')
    return {'version': 1, 'arrays': arrays, 'array_bytes': sum(a['bytes'] for a in arrays.values()),
            'candidate_rows': candidates.height, 'acquisition_pairs': int(pairs),
            'scope': 'all frozen rows/acquisitions; FP32 scores/metadata, F16 states, lossless Unicode identities'}


def resource_policy(args):
    return policy(args.disk_budget_bytes, args.disk_reserve_bytes, args.fit_artifact_bytes)


def concat_population_tables(frames):
    """Normalize to the supervised population schema without changing rows or tie order."""
    import polars as pl

    schema = frames[0].schema
    return pl.concat([frame.cast(schema, strict=True) for frame in frames]).sort('qid', maintain_order=True)


def prepare(args):
    """Freeze complete baseline-eligible training groups and real held-out lists before extraction."""
    import polars as pl

    from casmi.eval.candidates import metric_keys
    from casmi.inverse.train import InverseTrainConfig, MoleculeData, usable_spectra
    from casmi.spectra import SpectrumStore
    from casmi.training import group_by_mol

    if args.evidence.exists():
        raise ValueError('refusing to overwrite frozen population')
    args.evidence.mkdir(parents=True)
    configuration = json.loads(args.baseline_config.read_text())
    cfg = InverseTrainConfig()
    for key in ('splits', 'min_peaks', 'max_abs_ppm', 'high_res_only'):
        setattr(cfg, key, configuration[key])
    spectra = SpectrumStore(args.spectra)
    splits = Path(cfg.splits)
    heldout = np.load(splits / 'train_excluded_mols.npy')
    mols = MoleculeData(heldout, graphs=True)
    eligible = usable_spectra(spectra, mols, cfg).copy()
    eligible[np.isin(spectra.mol_id, heldout)] = False
    eligible[np.load(splits / 'train_excluded_spectra.npy')] = False
    groups = group_by_mol(np.flatnonzero(eligible), spectra.mol_id)
    structures = pl.read_parquet('data/corpus/structures.parquet')
    corpus_keys = metric_keys(structures['smiles'].to_list(), args.workers).rename({'key': 'metric_key'})
    structures = structures.join(corpus_keys, on='smiles', how='left', maintain_order='left')
    baseline_train_keys = set(structures[np.unique(spectra.mol_id[np.flatnonzero(eligible)])]['metric_key'])
    heldout_keys = set(structures[heldout]['metric_key'])
    if None in baseline_train_keys or None in heldout_keys or baseline_train_keys & heldout_keys:
        raise ValueError('baseline eligible supervision has unavailable or held-out equivalent keys')
    queries, candidates = [], []
    decoys = pl.read_parquet('data/decoys/decoys.parquet')
    # Freeze the normal baseline same-formula support. Lexical key/SMILES ordering is label independent.
    chosen = {}
    decoy_identifiers = decoys['key'].to_numpy()
    for mol_id, _ids in sorted(groups.items()):
        rows = mols.decoy_rows(mol_id)
        ordering = np.argsort(decoy_identifiers[rows], kind='stable')
        chosen[mol_id] = rows[ordering[:args.training_decoys]]
    selected = np.unique(np.concatenate(list(chosen.values())))
    decoy_keys = metric_keys(decoys[selected]['smiles'].to_list(), args.workers).rename({'key': 'metric_key'})
    lookup = dict(decoy_keys.iter_rows())
    qid = 1_000_000
    for mol_id, ids in sorted(groups.items()):
        truth = structures.row(mol_id, named=True)
        truth_key = truth['metric_key']
        # Cover distinct known acquisition conditions before repeats, deterministically.
        by_condition = {}
        for spectrum in ids:
            ce = tuple(np.nan_to_num(spectra.ce[spectrum], nan=-1).tolist())
            condition = (int(spectra.adduct_id[spectrum]), int(spectra.domain_id[spectrum]), ce)
            by_condition.setdefault(condition, []).append(int(spectrum))
        ordered = [values[0] for _, values in sorted(by_condition.items())]
        ordered += sorted(set(ids.tolist()) - set(ordered))
        acquisitions = ordered[:args.training_acquisitions]
        negatives = []
        seen = {truth_key}
        for row in chosen[mol_id]:
            decoy = decoys.row(int(row), named=True)
            key = lookup[decoy['smiles']]
            if key is None or key in seen or key in heldout_keys:
                continue
            seen.add(key)
            negatives.append({'qid': qid, 'ik14': decoy['key'], 'smiles': decoy['smiles'],
                              'formula': decoy['formula'], 'metric_key': key})
        if not negatives:
            continue
        queries.append({'qid': qid, 'mol_id': mol_id, 'smiles': truth['smiles'], 'formula': truth['formula'],
                        'spectra': acquisitions, 'metric_key': truth_key, 'cell': 'train', 'split': 'train'})
        candidates.append({'qid': qid, 'ik14': truth['key'], 'smiles': truth['smiles'],
                           'formula': truth['formula'], 'metric_key': truth_key})
        candidates.extend(negatives)
        qid += 1
    train_queries = pl.DataFrame(queries)
    train_candidates = pl.DataFrame(candidates)
    populations, lists = [train_queries], [train_candidates]
    from casmi.queries import read_queries
    for split, query_path, candidate_path in (
            ('development', args.development_queries, args.development_candidates),
            ('outer', args.outer_queries, args.outer_candidates)):
        population = read_queries(query_path).filter(pl.col('cls').is_in(['C2', 'C3']))
        if set(population['metric_key']) & baseline_train_keys:
            raise ValueError(f'baseline supervised equivalent occurs in {split}')
        population = population.with_columns(pl.lit(split).alias('split')).select(train_queries.columns)
        fixed = pl.read_parquet(candidate_path).join(population.select('qid'), on='qid', how='semi')
        if 'metric_key' not in fixed.columns:
            keyed = metric_keys(fixed['smiles'].to_list(), args.workers).rename({'key': 'metric_key'})
            fixed = fixed.join(keyed, on='smiles', how='left', maintain_order='left')
        populations.append(population)
        lists.append(fixed.select(train_candidates.columns))
    query_table = concat_population_tables(populations)
    candidate_table = concat_population_tables(lists)
    query_table.write_parquet(args.evidence / 'queries.parquet')
    candidate_table.write_parquet(args.evidence / 'candidates.parquet')
    for name, keys in (('baseline_training_keys', baseline_train_keys), ('baseline_heldout_keys', heldout_keys)):
        (args.evidence / f'{name}.json').write_text(json.dumps(sorted(keys)))
    ce_dim = 5 + len(spectra.adducts) + 8
    pairs = candidate_table.select('qid').join(query_table.select('qid', pl.col('spectra').list.len().alias('count')),
                                               on='qid')['count'].sum()
    plan = storage_plan(query_table, candidate_table, int(pairs), configuration['model']['graph_d'], ce_dim)
    manifest = {'metric_equivalence': 'casmi.chem.metric_key stereo-free tautomer-canonical InChIKey14',
                'baseline_training_keys': 'baseline_training_keys.json', 'baseline_heldout_keys': 'baseline_heldout_keys.json',
                'baseline_training_keys_scope': 'eligible positive owners; historical negative supervision not certified',
                'clean_dependencies': False,
                'residual_contamination': ('historical W1 guided candidate dependencies; '
                                           'unresolved historical decoy-equivalent exposure'),
                'baseline_training_state': 'frozen baseline in-sample evidence for readout train only',
                'source_sha256': hashlib.sha256(json.dumps(source_binding(), sort_keys=True).encode()).hexdigest(),
                'source_files': source_binding(), 'protocol_sha256': sha256(args.baseline_config),
                'population_sources': {str(path): sha256(path) for path in
                    (args.baseline_config, args.development_queries, args.development_candidates,
                     args.outer_queries, args.outer_candidates, splits / 'train_excluded_mols.npy',
                     splits / 'train_excluded_spectra.npy')},
                'group_counts': {s: population.height for s, population in zip(
                    ('train', 'development', 'outer'), populations, strict=True)},
                'training_decoys': args.training_decoys, 'training_acquisitions': args.training_acquisitions,
                'candidate_rows': candidate_table.height, 'acquisition_pairs': int(pairs), 'packed_storage_estimate_bytes': plan['array_bytes'], 'storage_plan': plan}
    realized_counts = train_candidates.group_by('qid').len()['len'].to_numpy() - 1
    manifest['realized_training_negatives'] = {'min': int(realized_counts.min()), 'max': int(realized_counts.max()),
                                              'median': float(np.median(realized_counts)),
                                              'groups_skipped_no_negative': len(groups) - train_queries.height}
    for name in ('baseline_training_keys', 'baseline_heldout_keys'):
        manifest[name + '_sha256'] = sha256(args.evidence / f'{name}.json')
    atomic_json(args.evidence / 'population.json', manifest)
    print(json.dumps(manifest, indent=2))


class PackedFeatures:
    """Disk-backed CSR storage; only selected static batches materialize padded features."""
    def __init__(self, directory):
        self.offsets = np.load(directory / 'offsets.npy', mmap_mode='r')
        self.scores = np.load(directory / 'scores.npy', mmap_mode='r')
        self.states = np.load(directory / 'states.npy', mmap_mode='r')
        self.metadata = np.load(directory / 'metadata.npy', mmap_mode='r')
        lengths = np.diff(self.offsets)
        self.shape = (len(lengths), int(lengths.max()),
                      self.scores.shape[1] + self.states.shape[1] + self.metadata.shape[1])
        self.ndim = 3

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        return self.take(item, self.shape[1])

    def take(self, item, max_acquisitions):
        if isinstance(item, slice):
            item = np.arange(*item.indices(len(self)))
        rows = np.asarray(item)
        positions = np.arange(max_acquisitions)
        lengths = self.offsets[rows + 1] - self.offsets[rows]
        valid = positions < lengths[..., None]
        pairs = np.minimum(self.offsets[rows][..., None] + positions, len(self.scores) - 1)
        result = np.concatenate((self.scores[pairs], self.states[pairs].astype(np.float32), self.metadata[pairs]), -1)
        return np.where(valid[..., None], result, 0)


class PackedValid:
    def __init__(self, features):
        self.features = features
        self.shape = features.shape[:2]
        self.dtype = np.dtype(bool)

    def __getitem__(self, item):
        if isinstance(item, slice):
            item = np.arange(*item.indices(self.shape[0]))
        rows = np.asarray(item)
        lengths = self.features.offsets[rows + 1] - self.features.offsets[rows]
        return np.arange(self.shape[1]) < lengths[..., None]



def acquisition_metadata(spectra, ids, adducts, domains):
    """Compute immutable acquisition covariates once per bounded query chunk."""
    ce = spectra.ce[ids]
    known = np.isfinite(ce)
    count = known.sum(1)
    ce_mean = np.where(known, ce, 0).sum(1) / np.maximum(count, 1)
    ce_max = np.where(known, ce, -np.inf).max(1)
    ce_min = np.where(known, ce, np.inf).min(1)
    ce_range = np.zeros(len(ids))
    observed = count > 0
    ce_range[observed] = ce_max[observed] - ce_min[observed]
    metadata = np.zeros((len(ids), 5 + adducts + domains), np.float32)
    metadata[:, :5] = np.column_stack((spectra.precursor_mz[ids] / 1000, observed,
                                      ce_mean / 100, ce_range / 100, count))
    metadata[np.arange(len(ids)), 5 + spectra.adduct_id[ids]] = 1
    metadata[np.arange(len(ids)), 5 + adducts + spectra.domain_id[ids]] = 1
    return metadata


class ChunkAcquisitionLookup:
    """Vectorized candidate/spectrum to CSR slots; lookup size equals actual chunk spectra."""
    def __init__(self, queries, spectrum_count):
        self.spectrum_count = spectrum_count
        keys, positions, spectra = [], [], []
        for qid, ids in queries.select('qid', 'spectra').iter_rows():
            keys.extend(int(qid) * spectrum_count + int(s) for s in ids)
            positions.extend(range(len(ids)))
            spectra.extend(ids)
        order = np.argsort(keys)
        self.keys = np.asarray(keys, np.int64)[order]
        self.positions = np.asarray(positions, np.int64)[order]
        if len(self.keys) > 1 and (self.keys[1:] == self.keys[:-1]).any():
            raise ValueError('duplicate acquisition identities in bounded chunk')
        self.spectra = np.unique(spectra)

    def slots(self, qids, ids):
        keys = qids.astype(np.int64) * self.spectrum_count + ids
        positions = np.searchsorted(self.keys, keys)
        if (positions == len(self.keys)).any() or not np.array_equal(self.keys[positions], keys):
            raise ValueError('scorer emitted an acquisition outside its frozen query')
        return self.positions[positions]

def extract(args):
    with evidence_lock(args.evidence) as lock:
        return _extract(args, lock)


def _extract(args, lock):
    """Stream scorer pairs into disk-backed arrays, preserving genuine candidate lists."""
    started = time.monotonic()
    import polars as pl

    from casmi.data.domains import DOMAINS
    from casmi.inverse.score import JointScoringContext, load_inverse
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    if not torch.cuda.is_available():
        raise RuntimeError('queued GPU extraction required')
    population_manifest = json.loads(args.manifest.read_text())
    resources = resource_policy(args)
    check_space(population_manifest['storage_plan'], args.evidence, args.out, resources)
    if (args.evidence / 'manifest.json').exists():
        completed = json.loads((args.evidence / 'manifest.json').read_text())
        if completed.get('resource_policy') != resources or completed.get('storage_plan') != population_manifest['storage_plan']:
            raise ValueError('completed extraction policy/storage plan differs')
        print('frozen extraction already complete')
        return
    queries = read_queries(args.queries).sort('qid', maintain_order=True)
    required = {'qid', 'spectra', 'metric_key', 'cell'}
    if not required.issubset(queries.columns):
        raise ValueError(f'query table must carry frozen {required}')
    if 'split' not in queries.columns:
        if args.split is None:
            raise ValueError('query table needs frozen split or explicit --split')
        queries = queries.with_columns(pl.lit(args.split).alias('split'))
    cands = pl.read_parquet(args.candidates).sort('qid', maintain_order=True)
    if 'metric_key' not in cands.columns:
        raise ValueError('freeze metric-equivalent candidate keys before GPU extraction')
    per_cand = cands.select('qid').join(queries.select('qid', 'metric_key', 'split', 'cell', 'spectra'),
                                       on='qid', how='left', maintain_order='left')
    if per_cand['spectra'].null_count():
        raise ValueError('candidate queries missing frozen acquisitions')
    # Canonical static shape uses actual maximum group size, without dropping acquisitions.
    counts = queries['spectra'].list.len()
    if counts.min() < 1:
        raise ValueError('every query needs at least one acquisition')
    if (queries['spectra'].list.n_unique() != counts).any():
        raise ValueError('duplicate acquisition IDs in population; audit repeats explicitly')
    spectra = SpectrumStore(args.spectra)
    atomic_json(args.evidence / 'execution-progress.json', {'phase': 'loading_model', 'source': source_binding(),
                                                          'validation_only': args.validate_migration})
    model, cfg = load_inverse(args.ckpt, torch.device('cuda'))
    if model.cross is None:
        raise ValueError('candidate-conditioned cross states require the cross head')
    adducts = len(spectra.adducts.names)
    metadata_names = ['precursor_mz_kda', 'ce_known', 'ce_mean_scaled', 'ce_range_scaled',
                      'ce_count'] + [f'adduct_{a}' for a in range(adducts)] + [f'domain_{d}' for d in DOMAINS]
    names = ['inv', 'xe', 'joint'] + [f'cross_state_{i}' for i in range(model.cfg.graph_d)] + metadata_names
    args.evidence.mkdir(parents=True, exist_ok=True)
    n, maximum = cands.height, int(counts.max())
    lengths = per_cand['spectra'].list.len().to_numpy()
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    pairs = int(offsets[-1])
    plan = storage_plan(queries, cands, pairs, model.cfg.graph_d, len(metadata_names))
    if population_manifest.get('storage_plan') != plan:
        raise ValueError('queued full-population storage plan differs; regenerate frozen population plan')
    storage_bytes = plan['array_bytes']
    check_space(plan, args.evidence, args.out, resources)
    binding = {'checkpoint': sha256(args.ckpt), 'queries': sha256(args.queries), 'candidates': sha256(args.candidates),
               'manifest': sha256(args.manifest), 'source': source_binding(), 'shape': [pairs, len(names)],
               'chunk_spectra': args.extraction_spectra, 'chunk_candidates': args.extraction_candidates,
               'resource_policy': resources, 'storage_plan': plan}
    old_binding = None
    if args.validate_migration:
        lifecycle = json.loads((args.evidence / 'extraction-binding.json').read_text())
        old_binding = lifecycle['binding']
        if {k: v for k, v in old_binding.items() if k != 'source'} != {k: v for k, v in binding.items() if k != 'source'}:
            raise ValueError('migration validation changes frozen numerical inputs or layout')
        arrays = {name: validate_array(args.evidence / name, spec, mode='r') for name, spec in plan['arrays'].items()}
        if not np.array_equal(arrays['offsets.npy'], offsets):
            raise ValueError('migration candidate acquisition offsets differ')
    else:
        if args.migration_proof:
            apply_execution_migration(args.evidence, binding, args.migration_proof, lock)
        arrays = initialize_arrays(args.evidence, binding, plan, lock)
        arrays['offsets.npy'][:] = offsets
        arrays['offsets.npy'].flush()
    scores_array, states_array = arrays['scores.npy'], arrays['states.npy']
    metadata_array, written = arrays['metadata.npy'], arrays['written.npy']
    class SessionComplete(Exception):
        pass
    candidate_qids = cands['qid'].to_numpy()
    local_to_global = None
    chunk_lookup, chunk_metadata = None, None
    pending_destinations = []
    compared_pairs = 0
    comparison_errors = {'scores': 0., 'states': 0., 'metadata': 0.}
    def sink(dest, spec_ids, scores, state):
        nonlocal compared_pairs
        rows, ids = local_to_global[dest.cpu().numpy()], spec_ids.cpu().numpy()
        destinations = offsets[rows] + chunk_lookup.slots(candidate_qids[rows], ids)
        if args.validate_migration:
            keep = written[destinations]
            selected = destinations[keep]
            observed = (torch.stack([scores[k].float() for k in ('inv', 'xe', 'joint')], -1).cpu().numpy()[keep],
                        state.float().cpu().numpy()[keep].astype(np.float16),
                        chunk_metadata[np.searchsorted(chunk_lookup.spectra, ids[keep])])
            for name, current, stored in zip(('scores', 'states', 'metadata'), observed,
                                              (scores_array[selected], states_array[selected], metadata_array[selected]), strict=True):
                if current.size:
                    error = float(np.max(np.abs(current.astype(np.float32) - stored.astype(np.float32))))
                    comparison_errors[name] = max(comparison_errors[name], error)
                    if not np.array_equal(current, stored):
                        raise ValueError(f'optimized execution differs from durable {name}: max_abs={error}')
            compared_pairs += len(selected)
            return
        # Already-published pairs remain immutable even when a partly completed scoring batch is replayed.
        keep = ~written[destinations]
        destinations = destinations[keep]
        if not len(destinations):
            return
        score_values = torch.stack([scores[k].float() for k in ('inv', 'xe', 'joint')], -1).cpu().numpy()[keep]
        state_values = state.float().cpu().numpy()[keep]
        metadata = chunk_metadata[np.searchsorted(chunk_lookup.spectra, ids[keep])]
        if not all(np.isfinite(v).all() for v in (score_values, state_values, metadata)):
            raise ValueError('nonfinite frozen acquisition evidence')
        pending_destinations.append(stage_uncommitted_pairs(arrays, destinations, score_values, state_values, metadata))
    def skip(item, spec_ids):
        rows = local_to_global[item['cand'].numpy()[item['pair_cand'].numpy()]]
        ids = spec_ids[item['pair_spec'].numpy()]
        return bool(written[offsets[rows] + chunk_lookup.slots(candidate_qids[rows], ids)].all())
    try:
        candidate_counts = dict(cands.group_by('qid').len().iter_rows())
        chunks = extraction_chunks(queries.select('qid', pl.col('spectra').list.len()).iter_rows(), candidate_counts,
                                   args.extraction_spectra, args.extraction_candidates)
        query_rows = {qid: i for i, qid in enumerate(queries['qid'])}
        candidate_bounds = cands.group_by('qid', maintain_order=True).len().with_columns(
            pl.col('len').cum_sum().alias('end'))
        bounds = {qid: (end - count, end) for qid, count, end in candidate_bounds.iter_rows()}
        def chunk_tables(qids):
            begin, end = bounds[qids[0]][0], bounds[qids[-1]][1]
            return cands.slice(begin, end - begin), queries[[query_rows[q] for q in qids]], np.arange(begin, end)
        if args.profile:
            pressure = []
            for index, qids in enumerate(chunks):
                _, part, _ = chunk_tables(qids)
                acquisition_counts = dict(part.select('qid', pl.col('spectra').list.len()).iter_rows())
                pressure.append((index, sum(acquisition_counts.values()), sum(candidate_counts[q] for q in qids),
                                 sum(candidate_counts[q] * acquisition_counts[q] for q in qids)))
            profile_chunks = {max(pressure, key=lambda row: row[column])[0] for column in (1, 2, 3)}
            committed_chunks = []
            if args.validate_migration:
                completed = []
                for index, qids in enumerate(chunks):
                    _, _, rows = chunk_tables(qids)
                    if written[offsets[rows[0]]:offsets[rows[-1] + 1]].all():
                        completed.append(index)
                if len(completed) < 3:
                    raise ValueError('execution migration requires at least three fully committed chunks')
                committed_chunks = [completed[0], completed[len(completed) // 2], completed[-1]]
                profile_chunks.update(committed_chunks)
        else:
            profile_path = args.evidence / 'extraction-profile.json'
            if not profile_path.exists() or json.loads(profile_path.read_text()).get('binding') != binding:
                raise ValueError('queue --extract --profile on frozen largest chunks before full extraction')
            profile_chunks = None
        profile_records = []
        selected_chunks = []
        for index, qids in enumerate(chunks):
            if profile_chunks is not None and index not in profile_chunks:
                continue
            _, _, rows = chunk_tables(qids)
            if not args.profile and written[offsets[rows[0]]:offsets[rows[-1] + 1]].all():
                continue
            selected_chunks.append(index)
        conservative_chunk_seconds = 60.
        if not args.profile:
            previous_profile = json.loads(profile_path.read_text())
            conservative_chunk_seconds = max(conservative_chunk_seconds, 1.5 * max(r['seconds'] for r in previous_profile['chunks']))
        mapped_rows = None
        if args.score_cache:
            cache_progress = json.loads((args.score_cache / 'progress.json').read_text())
            if not cache_progress.get('complete') or cache_progress['binding'] != {'candidates': binding['candidates'], 'rows': cands.height}:
                raise ValueError('population score cache incomplete or differs')
            from casmi.inverse.provenance import verify_data_inputs
            verify_data_inputs(Path(__file__).resolve().parents[2], cache_progress['cache_inputs'])
            mapped_rows = tuple(np.load(args.score_cache / name, mmap_mode='r') for name in ('fp_rows.npy', 'graph_rows.npy'))
        atomic_json(args.evidence / 'execution-progress.json', {'phase': 'context_setup', 'source': source_binding(),
                                                              'validation_only': args.validate_migration})
        with JointScoringContext(model, cfg, cands, spectra, torch.device('cuda'), args.workers,
                                 capture=True, mapped_rows=mapped_rows,
                                 max_candidates=args.extraction_candidates, max_spectra=args.extraction_spectra) as context:
            next_prepared = None
            for position, chunk_index in enumerate(selected_chunks):
                if (args.session_minutes
                        and time.monotonic() - started + (10. if args.profile else conservative_chunk_seconds) >= 60 * args.session_minutes):
                    raise SessionComplete
                qids = chunks[chunk_index]
                chunk_cands, chunk_queries, local_to_global = chunk_tables(qids)
                atomic_json(args.evidence / 'execution-progress.json', {'phase': 'chunk_start', 'chunk': chunk_index,
                                                                      'validation_only': args.validate_migration})
                torch.cuda.reset_peak_memory_stats()
                chunk_start = time.monotonic()
                chunk_lookup = ChunkAcquisitionLookup(chunk_queries, len(spectra.precursor_mz))
                chunk_metadata = acquisition_metadata(spectra, chunk_lookup.spectra, adducts, len(DOMAINS))
                pending_destinations = []
                prepared = next_prepared if next_prepared is not None else context.prepare(local_to_global, chunk_queries)
                next_prepared = None
                if position + 1 < len(selected_chunks):
                    _, next_queries, next_rows = chunk_tables(chunks[selected_chunks[position + 1]])
                    next_prepared = context.prepare(next_rows, next_queries)
                context.score(prepared, pair_sink=sink, pair_skip=None if args.profile else skip, reduce=False)
                torch.cuda.synchronize()
                commit_start = time.monotonic()
                if not args.validate_migration:
                    commit_chunk(arrays, np.concatenate(pending_destinations) if pending_destinations else [])
                commit_seconds = time.monotonic() - commit_start
                profile_records.append({'query_chunk': chunk_index, 'seconds': time.monotonic() - chunk_start,
                                        'spectra': int(chunk_queries['spectra'].list.len().sum()),
                                        'candidates': chunk_cands.height,
                                        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                        'commit_seconds': commit_seconds, 'scorer_timings': context.last_timings,
                                        'context_setup_seconds': context.setup_seconds})
                print(json.dumps({'completed_query_chunk': chunk_index + 1, 'query_chunks': len(chunks),
                                  'chunk_spectra': int(chunk_queries['spectra'].list.len().sum()),
                                  'chunk_candidates': chunk_cands.height,
                                  'seconds': profile_records[-1]['seconds'], 'commit_seconds': commit_seconds}), flush=True)
                if args.session_minutes and time.monotonic() - started > 60 * args.session_minutes:
                    raise SessionComplete
    except SessionComplete:
        atomic_json(args.evidence / 'execution-progress.json', {'phase': 'session_complete',
                                                              'validation_only': args.validate_migration,
                                                              'completed_pairs': int(written.sum())})
        print(json.dumps({'status': 'resumable', 'completed_pairs': int(written.sum()), 'pairs': pairs}))
        return
    if args.validate_migration:
        independent = json.loads(args.scorer_proof.read_text())
        if (not independent.get('passed') or not independent.get('performance_passed')
                or independent.get('old_source') != old_binding['source']
                or independent.get('new_source') != binding['source']
                or any(independent.get(k) != binding[k] for k in ('checkpoint', 'queries', 'candidates'))):
            raise ValueError('independent scorer parity/performance proof does not bind this execution migration')
        proof = {'old_binding': old_binding, 'new_binding': binding, 'passed': True,
                 'performance_passed': True, 'comparison': 'bitwise exported FP32 scores/metadata and FP16 states',
                 'compared_committed_pairs': compared_pairs, 'committed_chunks': committed_chunks,
                 'max_absolute_errors': comparison_errors, 'profile_chunks': profile_records,
                 'independent_scorer_proof_sha256': sha256(args.scorer_proof),
                 'independent_scorer_proof': independent}
        atomic_json(args.evidence / 'execution-migration-proof.json', proof)
        print(json.dumps({'status': 'migration_validated', 'compared_committed_pairs': compared_pairs}))
        return
    if args.profile:
        atomic_json(args.evidence / 'extraction-profile.json', {
            'binding': binding, 'scope': 'largest spectra/candidate/pair chunks; all real frozen evidence',
            'chunks': profile_records})
        return
    if not written.all():
        raise ValueError('frozen acquisition evidence coverage incomplete')
    for array in (scores_array, states_array, metadata_array, written):
        array.flush()
    fields = {'qid': candidate_qids.astype(str), 'candidate_key': cands['metric_key'].to_numpy().astype(str),
              'truth_key': per_cand['metric_key'].to_numpy().astype(str),
              'split': per_cand['split'].to_numpy().astype(str), 'cell': per_cand['cell'].to_numpy().astype(str)}
    if 'formula' in queries.columns:
        formulas = cands.select('qid').join(queries.select('qid', 'formula'), on='qid', how='left', maintain_order='left')
        fields['candidate_formula'] = cands['formula'].to_numpy().astype(str)
        fields['truth_formula'] = formulas['formula'].to_numpy().astype(str)
    for key, array in fields.items():
        target = arrays[f'{key}.npy']
        target[:] = array
        target.flush()
    manifest = json.loads(args.manifest.read_text())
    for field in ('baseline_training_keys', 'baseline_heldout_keys'):
        if field in manifest:
            manifest[field] = str((args.manifest.parent / manifest[field]).resolve())
    manifest.update({'feature_names': names, 'evidence_sha256': sha256(args.evidence),
                     'checkpoint_sha256': sha256(args.ckpt), 'candidate_sha256': sha256(args.candidates),
                     'queries_sha256': sha256(args.queries), 'storage_bytes': storage_bytes,
                     'storage_plan': plan, 'resource_policy': resources,
                     'storage': 'CSR scores/metadata float32; normalized cross states quantized to float16',
                     'conditioning': 'all libraries unseen/unknown', 'state': 'post-LayerNorm pre-score'})
    manifest['query_population'] = [
        {'qid': str(qid), 'truth_key': key, 'split': split, 'cell': cell, 'acquisitions': len(acquisitions)}
        for qid, key, split, cell, acquisitions in queries.select('qid', 'metric_key', 'split', 'cell', 'spectra').iter_rows()]
    manifest['source_files'] = source_binding()
    manifest['source_sha256'] = hashlib.sha256(json.dumps(manifest['source_files'], sort_keys=True).encode()).hexdigest()
    # Keep identity file paths relative to the supplied manifest, which also records its source snapshot.
    atomic_json(args.evidence / 'manifest.json', manifest)
    print(json.dumps({'shape': [n, maximum, len(names)], 'pairs': pairs, 'bytes': storage_bytes,
                      'manifest': str(args.evidence / 'manifest.json')}))


def sha256(path: Path) -> str:
    if path.is_dir():
        digest = hashlib.sha256()
        for field in sorted(path.glob('*.npy')):
            digest.update(field.name.encode())
            digest.update(sha256(field).encode())
        return digest.hexdigest()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_evidence(path: Path, manifest_path: Path, allow_contaminated: bool = False):
    manifest = json.loads(manifest_path.read_text())
    for key in ('checkpoint_sha256', 'candidate_sha256', 'source_sha256', 'protocol_sha256',
                'metric_equivalence', 'feature_names', 'baseline_training_keys', 'baseline_heldout_keys'):
        if not manifest.get(key):
            raise ValueError(f'missing frozen evidence manifest field: {key}')
    if manifest.get('clean_dependencies') is not True and not allow_contaminated:
        raise ValueError('nested clean dependencies must be explicitly audited before this contrast')
    if sha256(path) != manifest['evidence_sha256']:
        raise ValueError('evidence hash differs from frozen manifest')
    fields = ('features', 'valid', 'qid', 'candidate_key', 'truth_key', 'split', 'cell')
    if path.is_dir():
        if (path / 'offsets.npy').exists():
            packed = PackedFeatures(path)
            data = {'features': packed, 'valid': PackedValid(packed)}
            data.update({k: np.load(path / f'{k}.npy', mmap_mode='r', allow_pickle=False) for k in fields[2:]})
        else:
            data = {k: np.load(path / f'{k}.npy', mmap_mode='r', allow_pickle=False) for k in fields}
    else:
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in fields}
    x, valid = data['features'], data['valid']
    if x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != np.bool_ or x.shape[1] == 0:
        raise ValueError('expected fixed padded candidate/acquisition/feature evidence and bool validity')
    if len(manifest['feature_names']) != x.shape[2] or manifest['feature_names'][:3] != ['inv', 'xe', 'joint']:
        raise ValueError('feature names must declare all columns with inv/xe/joint first')
    if isinstance(x, PackedFeatures):
        lengths = np.diff(x.offsets)
        if x.offsets[0] != 0 or not (lengths > 0).all():
            raise ValueError('every real candidate requires a positive contiguous acquisition span')
        for values in (x.scores, x.states, x.metadata):
            if values.ndim != 2 or len(values) != x.offsets[-1]:
                raise ValueError('CSR evidence arrays disagree with acquisition offsets')
            for start in range(0, len(values), 65536):
                if not np.isfinite(values[start:start + 65536]).all():
                    raise ValueError('every real candidate must have finite acquisition evidence')
    else:
        for start in range(0, len(x), 4096):
            xv, vv = x[start:start + 4096], valid[start:start + 4096]
            if not np.isfinite(xv[vv]).all() or not vv.any(1).all():
                raise ValueError('every real candidate must have finite evidence and at least one acquisition')
            if not np.array_equal(vv, np.arange(vv.shape[1])[None] < vv.sum(1, keepdims=True)):
                raise ValueError('evidence acquisition validity must be a contiguous prefix for bounded shape packing')
    n = len(x)
    if any(data[k].shape != (n,) for k in ('qid', 'candidate_key', 'truth_key', 'split', 'cell')):
        raise ValueError('identity arrays must match candidate rows')
    declared_splits = set(data['split']) | {q['split'] for q in manifest.get('query_population', [])}
    if declared_splits != {'train', 'development', 'outer'}:
        raise ValueError('freeze nonempty train/development/outer populations')
    groups = []
    seen_keys: dict[str, str] = {}
    order = np.argsort(data['qid'], kind='stable')
    cuts = np.r_[0, np.flatnonzero(data['qid'][order][1:] != data['qid'][order][:-1]) + 1, n]
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        rows = order[lo:hi]
        qid = data['qid'][rows[0]]
        metadata = {k: set(data[k][rows]) for k in ('truth_key', 'split', 'cell')}
        if any(len(v) != 1 for v in metadata.values()):
            raise ValueError(f'inconsistent group identities: {qid}')
        truth, split = next(iter(metadata['truth_key'])), next(iter(metadata['split']))
        if truth in seen_keys and seen_keys[truth] != split:
            raise ValueError(f'metric-equivalent truth crosses splits: {truth}')
        seen_keys[truth] = split
        # Candidate lists/acquisition masks must remain identical between arms.
        availability_equal = ((lengths[rows] == lengths[rows[0]]).all() if isinstance(x, PackedFeatures)
                              else (valid[rows] == valid[rows[0]]).all())
        if not availability_equal:
            raise ValueError(f'acquisition availability differs across candidates: {qid}')
        positive = data['candidate_key'][rows] == truth
        if split == 'train' and not positive.any():
            raise ValueError(f'train truth absent; regenerate genuine lists, never insert truth: {qid}')
        groups.append((str(qid), rows, split, str(next(iter(metadata['cell']))), positive))
    present = {g[0]: g for g in groups}
    present_ids = set(present)
    query_population = manifest.get('query_population', [])
    declared_ids = [q['qid'] for q in query_population]
    if len(declared_ids) != len(set(declared_ids)):
        raise ValueError('duplicate query identities in frozen population manifest')
    if query_population and present_ids - set(declared_ids):
        raise ValueError('candidate evidence query absent from frozen population manifest')
    for query in manifest.get('query_population', []):
        qid, truth, split = query['qid'], query['truth_key'], query['split']
        if qid in present:
            group = present[qid]
            if (split, query['cell']) != (group[2], group[3]) or not (data['truth_key'][group[1]] == truth).all():
                raise ValueError(f'query population metadata disagrees with candidate evidence: {qid}')
            if query['acquisitions'] != int(valid[group[1][0]].sum()):
                raise ValueError(f'query acquisition count disagrees with frozen evidence: {qid}')
        if truth in seen_keys and seen_keys[truth] != split:
            raise ValueError(f'metric-equivalent query truth crosses splits: {truth}')
        seen_keys[truth] = split
        if qid not in present_ids:
            if split == 'train':
                raise ValueError(f'train query without candidates: {qid}')
            groups.append((qid, np.empty(0, np.int64), split, query['cell'], np.empty(0, bool)))
    train_keys = {k for k, s in seen_keys.items() if s == 'train'}
    eval_keys = {k for k, s in seen_keys.items() if s != 'train'}
    def keys(field):
        source = (manifest_path.parent / manifest[field]).resolve()
        expected = manifest.get(field + '_sha256')
        if not expected or sha256(source) != expected:
            raise ValueError(f'missing or incorrect audited identity hash: {field}')
        return set(json.loads(source.read_text()))
    baseline_train, baseline_heldout = keys('baseline_training_keys'), keys('baseline_heldout_keys')
    if train_keys & baseline_heldout or eval_keys & baseline_train:
        raise ValueError('readout/base supervision violates held-out metric-equivalence separation')
    return data, groups, manifest


def valid_metric_key(key):
    return key is not None and str(key).strip().lower() not in {'', 'none', 'null', 'nan'}


def metrics(scores, groups, weights, candidate_keys=None):
    records, by_cell = [], {}
    for qid, rows, _, cell, positive in groups:
        order = np.argsort(-scores[rows], kind='stable')
        order = order[np.isfinite(scores[rows][order])]
        # Score all frozen rows; deduplicate metric identities only after descending scores.
        # Stable ties keep original incoming candidate order.
        if candidate_keys is not None:
            seen = set()
            unique = []
            for j in order:
                key = candidate_keys[rows[j]]
                if valid_metric_key(key) and key not in seen:
                    seen.add(key)
                    unique.append(j)
            order = unique
        rank = next((i + 1 for i, j in enumerate(order) if positive[j]), None)
        rr = 1. / rank if rank is not None and rank <= 25 else 0.
        records.append({'qid': qid, 'cell': cell, 'rank': rank, 'mrr25': rr,
                        'top1': rank == 1, 'truth_present': bool(positive.any())})
        by_cell.setdefault(cell, []).append(rr)
    if set(weights) - set(by_cell):
        raise ValueError('selection weights reference cells absent from population')
    weighted = sum(weights[c] * np.mean(by_cell[c]) for c in weights) / sum(weights.values())
    return float(weighted), records, {c: float(np.mean(v)) for c, v in by_cell.items()}


def paired_report(treatment, control, weights):
    """Query-paired cell-stratified uncertainty; conditional on this fitted readout/list chain."""
    control_by_id = {r['qid']: r for r in control}
    cells = {}
    rescues, losses = [], []
    for result in treatment:
        baseline = control_by_id[result['qid']]
        cells.setdefault(result['cell'], []).append(result['mrr25'] - baseline['mrr25'])
        if result['top1'] and not baseline['top1']:
            rescues.append(result['qid'])
        if baseline['top1'] and not result['top1']:
            losses.append(result['qid'])
    rng = np.random.default_rng(2026)
    bootstrap = np.zeros(2000)
    delta = 0.
    for cell, weight in weights.items():
        changes = np.asarray(cells[cell])
        bootstrap += weight * changes[rng.integers(len(changes), size=(2000, len(changes)))].mean(1)
        delta += weight * changes.mean()
    bootstrap /= sum(weights.values())
    return {'weighted_mrr25_delta': float(delta / sum(weights.values())),
            'paired_90_interval': np.quantile(bootstrap, [.05, .95]).tolist(),
            'top1_rescues': rescues, 'top1_losses': losses,
            'scope': 'fixed frozen lists and fitted readouts; historical guided dependency caveat remains'}


def run(args):
    session_start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; no CPU training fallback')
    data, groups, manifest = load_evidence(args.evidence, args.manifest, args.allow_upstream_contamination)
    resources = resource_policy(args)
    if manifest.get('resource_policy') != resources:
        raise ValueError('fit resource policy differs from frozen evidence')
    check_space(manifest['storage_plan'], args.evidence, args.out, resources)
    recipe = json.loads(args.recipe.read_text())
    for field in ('epochs', 'batch_queries', 'learning_rate', 'weight_decay', 'selection_weights',
                  'warmup_epochs', 'min_lr_fraction'):
        if field not in recipe:
            raise ValueError(f'preregister complete recipe field: {field}')
    if recipe['epochs'] < 1 or recipe['batch_queries'] < 1:
        raise ValueError('epochs and query batch size must be positive')
    if not 0 < recipe['warmup_epochs'] < recipe['epochs'] or not 0 <= recipe['min_lr_fraction'] <= 1:
        raise ValueError('require positive warmup below full budget and valid final learning rate fraction')
    if not recipe['selection_weights'] or any(v <= 0 for v in recipe['selection_weights'].values()):
        raise ValueError('selection cell weights must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'report.json').exists():
        print('matched readout contrast already complete')
        return
    resume_path = args.out / 'last.pt'
    resume = torch.load(resume_path, weights_only=False) if resume_path.exists() else None
    binding = {'evidence': manifest['evidence_sha256'], 'recipe': sha256(args.recipe),
               'manifest': sha256(args.manifest), 'source': source_binding(), 'resource_policy': resources}
    if args.cost_protocol is not None:
        binding['cost_protocol'] = sha256(args.cost_protocol)
    if resume is not None and resume['binding'] != binding:
        raise ValueError('resumed readout recipe/evidence/source differs')
    train = [g for g in groups if g[2] == 'train']
    dev = [g for g in groups if g[2] == 'development']
    outer = [g for g in groups if g[2] == 'outer']
    # Fit normalization on train acquisitions alone; avoid counting candidates as extra groups.
    total = np.zeros(data['features'].shape[-1], np.float64)
    squares = np.zeros_like(total)
    count = 0
    for g in train:
        max_acquisitions = int(data['valid'][g[1][0]].sum())
        values = (data['features'].take(g[1], max_acquisitions) if isinstance(data['features'], PackedFeatures)
                  else data['features'][g[1]][:, :max_acquisitions])
        observed = values.reshape(-1, values.shape[-1]).astype(np.float64)
        total += observed.sum(0)
        squares += np.square(observed).sum(0)
        count += len(observed)
    mean = (total / count).astype(np.float32)
    std = np.sqrt(np.maximum(squares / count - np.square(total / count), 0)).astype(np.float32)
    std[std == 0] = 1
    width = recipe.get('width', 128)
    cfg = AcquisitionConfig(data['features'].shape[-1], width=width)
    torch.manual_seed(2026)  # Single deterministic recipe; shared tensors transferred below.
    models = {arm: AcquisitionReadout(cfg, arm).cuda() for arm in ARMS}
    shared_initialization(models)
    if resume is not None:
        for arm, model in models.items():
            model.load_state_dict(resume['models'][arm])
    parameter_counts = {arm: sum(p.numel() for p in m.parameters()) for arm, m in models.items()}
    capacity = max(len(g[1]) for g in groups)
    train_capacity = max(len(g[1]) for g in train)
    train_acquisitions = max(int(data['valid'][g[1][0]].sum()) for g in train)
    bq = recipe['batch_queries']
    def batch(selected, queries=bq, candidates=capacity, acquisitions=data['features'].shape[1]):
        row = np.zeros((queries, candidates), np.int64)
        keep = np.zeros_like(row, bool)
        positive = np.zeros_like(row, bool)
        for i, g in enumerate(selected):
            row[i, :len(g[1])] = g[1]
            keep[i, :len(g[1])] = True
            positive[i, :len(g[1])] = g[4]
        values = (data['features'].take(row, acquisitions) if isinstance(data['features'], PackedFeatures)
                  else data['features'][row][..., :acquisitions, :])
        valid_array = data['valid'][row][..., :acquisitions]
        feature_array = np.where(valid_array[..., None], (values - mean) / std, 0)
        features = torch.from_numpy(feature_array).cuda(non_blocking=True)
        validity = torch.from_numpy(np.array(valid_array)).cuda(non_blocking=True)
        keep = torch.from_numpy(keep).cuda()
        positive = torch.from_numpy(positive).cuda()
        return features.flatten(0, 1), (validity & keep[..., None]).flatten(0, 1), keep, positive
    def predict(model, population, variant=None, checkpoint_tag=None):
        scores = np.full(len(data['qid']), -np.inf, np.float32)
        cursor = 0
        cache = cursor_path = None
        if checkpoint_tag is not None:
            directory = args.out / 'prediction_progress'
            directory.mkdir(exist_ok=True)
            cursor_path = directory / f'{checkpoint_tag}.json'
            score_path = directory / f'{checkpoint_tag}.npy'
            identity = {'binding': binding, 'variant': variant, 'population': [g[0] for g in population]}
            offsets = np.r_[0, np.cumsum([len(g[1]) for g in population])]
            if cursor_path.exists():
                progress = json.loads(cursor_path.read_text())
                if progress['identity'] != identity:
                    raise ValueError('resumed prediction identity differs from frozen selection/report')
                cursor = progress['completed_queries']
                cache = np.lib.format.open_memmap(score_path, mode='r+')
                for i, group in enumerate(population[:cursor]):
                    scores[group[1]] = cache[offsets[i]:offsets[i + 1]]
            else:
                cache = np.lib.format.open_memmap(score_path, mode='w+', dtype=np.float32, shape=(int(offsets[-1]),))
                atomic_json(cursor_path, {'identity': identity, 'completed_queries': 0})
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            evaluation_bq = recipe.get('evaluation_batch_queries', 1)
            for start in range(cursor, len(population), evaluation_bq):
                if checkpoint_tag is not None and args.session_minutes and time.monotonic() - session_start > 60 * args.session_minutes:
                    raise PredictionSessionComplete
                part = population[start:start + evaluation_bq]
                x, mask, _, _ = batch(part, evaluation_bq)
                if variant == 'duplicate':
                    x, mask = x.repeat_interleave(2, 1), mask.repeat_interleave(2, 1)
                elif variant == 'one':
                    mask = mask & (torch.arange(mask.shape[1], device='cuda')[None] == 0)
                torch.compiler.cudagraph_mark_step_begin()
                result = model(x, mask).view(evaluation_bq, capacity).float().cpu().numpy()
                for i, g in enumerate(part):
                    if not np.isfinite(result[i, :len(g[1])]).all():
                        raise FloatingPointError(f'nonfinite acquisition readout predictions for {g[0]}')
                    scores[g[1]] = result[i, :len(g[1])]
                    if cache is not None:
                        position = start + i
                        cache[offsets[position]:offsets[position + 1]] = scores[g[1]]
                if cache is not None:
                    cache.flush()
                    atomic_json(cursor_path, {'identity': identity, 'completed_queries': start + len(part)})
        return scores
    if args.profile:
        profile = {'scope': 'correctness/cost only, no ranking-quality evidence', 'arms': {}, 'binding': binding}
        train_batch = batch(train[:bq], candidates=train_capacity, acquisitions=train_acquisitions)
        evaluation_bq = recipe.get('evaluation_batch_queries', 1)
        largest = sorted(dev + outer, key=lambda g: int(data['valid'][g[1][0]].sum()) if len(g[1]) else 0,
                         reverse=True)[:evaluation_bq]
        eval_batch = batch(largest, evaluation_bq)
        for arm, original in models.items():
            compiled = torch.compile(original, fullgraph=True, dynamic=False, mode='reduce-overhead')
            opt = torch.optim.AdamW(original.parameters(), lr=recipe['learning_rate'], fused=True)
            results = {}
            for phase, tensors in (('train', train_batch), ('evaluation', eval_batch)):
                x, mask, keep, positive = tensors
                original.train(phase == 'train')
                def iteration(phase=phase, opt=opt, compiled=compiled, x=x, mask=mask, keep=keep, positive=positive):
                    torch.compiler.cudagraph_mark_step_begin()
                    if phase == 'train':
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            logits = compiled(x, mask).view(bq, train_capacity).float()
                            loss = (logits.masked_fill(~keep, -torch.inf).logsumexp(1) -
                                    logits.masked_fill(~positive, -torch.inf).logsumexp(1)).mean()
                        loss.backward()
                        opt.step()
                    else:
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            compiled(x, mask)
                for _ in range(5):
                    iteration()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(50):
                    iteration()
                end.record()
                torch.cuda.synchronize()
                seconds = begin.elapsed_time(end) / 50 / 1000
                results[phase] = {'seconds_per_iteration': seconds, 'shape': list(x.shape),
                                  'candidate_pairs_per_second': x.shape[0] / seconds,
                                  'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
            profile['arms'][arm] = results
        profile['set_vs_independent_time_ratio'] = {
            phase: profile['arms']['set'][phase]['seconds_per_iteration'] /
            profile['arms']['independent'][phase]['seconds_per_iteration'] for phase in ('train', 'evaluation')}
        atomic_json(args.out / 'profile.json', profile)
        print(json.dumps(profile, indent=2))
        return
    profile_path = args.out / 'profile.json'
    if not profile_path.exists():
        raise ValueError('queue --profile on real frozen shapes before decisive fitting')
    profile = json.loads(profile_path.read_text())
    if profile.get('binding') != binding:
        raise ValueError('cost profile source/evidence/recipe differs from fitting snapshot')
    if args.cost_protocol is not None:
        protocol = json.loads(args.cost_protocol.read_text())
        if profile.get('scope') != protocol['scope'] or not profile.get('complete'):
            raise ValueError('require completed prospectively amended end-to-end cost profile')
        limits = protocol['gate']
    else:
        limits = {'train': 1.5, 'evaluation': 1.5}
    ratios = profile.get('set_vs_independent_wall_ratio' if args.cost_protocol is not None else
                         'set_vs_independent_time_ratio', {})
    if set(ratios) != set(limits) or any(type(r) not in (int, float) or not math.isfinite(r) or r <= 0 or
                                       r > limits[phase] for phase, r in ratios.items()):
        raise ValueError('cost gate fails: redesign or prospectively amend protocol before fitting')
    log = resume['log'] if resume is not None else []
    cost_seconds = resume.get('cost_seconds', {}) if resume is not None else {}
    clock = [time.monotonic(), None]
    def save_progress(arm_index, epoch, batch_start, opt, best, total_loss):
        now = time.monotonic()
        if clock[1] is not None:
            cost_seconds[clock[1]] = cost_seconds.get(clock[1], 0.) + now - clock[0]
        clock[0] = now
        atomic_checkpoint({'binding': binding, 'models': {a: m.state_dict() for a, m in models.items()},
                    'optimizer': opt.state_dict() if opt is not None else None, 'arm_index': arm_index,
                    'epoch': epoch, 'batch_start': batch_start, 'best': best, 'total_loss': float(total_loss),
                    'log': log, 'rng_cuda': torch.cuda.get_rng_state(), 'cost_seconds': cost_seconds},
                   resume_path)
    for arm_index, (arm, original) in enumerate(models.items()):
        if resume is not None and arm_index < resume['arm_index']:
            continue
        model = torch.compile(original, fullgraph=True, dynamic=False, mode='reduce-overhead')
        clock[:] = [time.monotonic(), arm]
        matrix_weights = {id(module.weight) for module in original.modules() if isinstance(module, torch.nn.Linear)}
        opt = torch.optim.AdamW([
            {'params': [p for p in original.parameters() if id(p) in matrix_weights],
             'weight_decay': recipe['weight_decay']},
            {'params': [p for p in original.parameters() if id(p) not in matrix_weights], 'weight_decay': 0.}],
            lr=recipe['learning_rate'], fused=True)
        current_resume = resume if resume is not None and arm_index == resume['arm_index'] else None
        if current_resume is not None and current_resume['optimizer'] is not None:
            opt.load_state_dict(current_resume['optimizer'])
            torch.cuda.set_rng_state(current_resume['rng_cuda'])
        best = current_resume['best'] if current_resume is not None else -np.inf
        torch.cuda.reset_peak_memory_stats()
        start_event, stop_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        first_epoch = current_resume['epoch'] if current_resume is not None else 0
        last_saved = time.monotonic()
        epoch = first_epoch - 1
        cull = any(r.get('stop_reason') for r in log if r['arm'] == arm)
        for epoch in range(first_epoch, recipe['epochs']):
            if cull:
                epoch = first_epoch - 1
                break
            model.train()
            order = np.random.default_rng(2026 + epoch).permutation(len(train))
            continuing = current_resume is not None and epoch == first_epoch
            total_loss = torch.tensor(current_resume['total_loss'] if continuing else 0., device='cuda')
            first_batch = current_resume['batch_start'] if continuing else 0
            steps_per_epoch = math.ceil(len(train) / bq)
            for start in range(first_batch, len(order), bq):
                selected = [train[i] for i in order[start:start + bq]]
                x, mask, keep, positive = batch(selected, candidates=train_capacity, acquisitions=train_acquisitions)
                step = epoch * steps_per_epoch + start // bq
                total_steps = recipe['epochs'] * steps_per_epoch
                warmup_steps = recipe['warmup_epochs'] * steps_per_epoch
                fraction = ((step + 1) / warmup_steps if step < warmup_steps else
                            recipe['min_lr_fraction'] + (1 - recipe['min_lr_fraction']) * .5 *
                            (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps))))
                for group in opt.param_groups:
                    group['lr'] = recipe['learning_rate'] * fraction
                opt.zero_grad(set_to_none=True)
                torch.compiler.cudagraph_mark_step_begin()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x, mask).view(bq, train_capacity).float()
                    # Ignore padded query slots in the final static batch without NaN rows.
                    live = keep.any(1)
                    pad = ~live[:, None] & (torch.arange(train_capacity, device='cuda')[None] == 0)
                    denominator = logits.masked_fill(~(keep | pad), -torch.inf).logsumexp(1)
                    numerator = logits.masked_fill(~(positive | pad), -torch.inf).logsumexp(1)
                    loss = ((denominator - numerator) * live).sum() / live.sum()
                loss.backward()
                opt.step()
                total_loss.add_(loss.detach() * len(selected))
                expired = args.session_minutes and time.monotonic() - session_start > 60 * args.session_minutes
                if expired or time.monotonic() - last_saved > 120:
                    save_progress(arm_index, epoch, start + bq, opt, best, total_loss)
                    last_saved = time.monotonic()
                if expired:
                    print(json.dumps({'status': 'resumable', 'arm': arm, 'epoch': epoch + 1,
                                      'batch_start': start + bq, 'full_epochs': recipe['epochs']}))
                    return
            save_progress(arm_index, epoch, len(order), opt, best, total_loss)
            try:
                scores = predict(model, dev, checkpoint_tag=f'{arm}-development-{epoch + 1}')
            except PredictionSessionComplete:
                print(json.dumps({'status': 'resumable', 'phase': 'development', 'arm': arm, 'epoch': epoch + 1}))
                return
            selection, _, cells = metrics(scores, dev, recipe['selection_weights'], data['candidate_key'])
            log.append({'arm': arm, 'epoch': epoch + 1, 'loss': float(total_loss / len(train)),
                        'development_mrr25': selection, 'cells': cells})
            if selection > best:
                best = selection
                atomic_checkpoint({'model': original.state_dict(), 'config': asdict(cfg), 'arm': arm,
                            'mean': mean, 'std': std, 'epoch': epoch + 1,
                            'evidence_sha256': manifest['evidence_sha256'],
                            'recipe_sha256': sha256(args.recipe)}, args.out / f'{arm}.pt')
            atomic_json(args.out / 'training.json', log)
            eligible_log = [r for r in log if r['arm'] == arm and r['epoch'] > recipe.get('cull_warmup', 6)]
            patience = recipe.get('cull_patience', 8)
            cull = False
            if len(eligible_log) > patience:
                prior_best = max(r['development_mrr25'] for r in eligible_log[:-patience])
                recent_best = max(r['development_mrr25'] for r in eligible_log[-patience:])
                cull = recent_best < prior_best + recipe.get('cull_min_delta', .003)
            if cull:
                log[-1]['stop_reason'] = 'preregistered development plateau cull'
                atomic_json(args.out / 'training.json', log)
            # Cull eligibility and epoch completion are persisted atomically together.
            save_progress(arm_index, epoch + 1, 0, opt, best, 0.)
            if cull:
                break
        stop_event.record()
        torch.cuda.synchronize()
        # Account time, then durably write cost before advancing the completed-arm cursor.
        save_progress(arm_index, epoch + 1, 0, opt, best, 0.)
        atomic_json(args.out / f'{arm}-cost.json', {
            'training_seconds': cost_seconds[arm],
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'parameters': parameter_counts[arm],
            'query_exposures': (epoch + 1) * len(train), 'completed_epochs': epoch + 1,
            'maximum_epochs': recipe['epochs'], 'stop_reason': 'development plateau' if cull else 'full budget',
            'capacity': capacity,
            'acquisitions': data['features'].shape[1]})
        save_progress(arm_index + 1, 0, 0, None, -np.inf, 0.)
    # Outer selection never feeds optimization or checkpoint choice.
    report = {'manifest': manifest, 'recipe': recipe, 'parameter_counts': parameter_counts, 'arms': {},
              'adoption': 'inconclusive; full nested chain required',
              'upstream_contamination_acknowledged': args.allow_upstream_contamination}
    for arm, original in models.items():
        checkpoint = torch.load(args.out / f'{arm}.pt', weights_only=False)
        original.load_state_dict(checkpoint['model'])
        compiled = torch.compile(original, fullgraph=True, dynamic=False, mode='reduce-overhead')
        tag = f'{arm}-outer-{sha256(args.out / f"{arm}.pt")[:12]}'
        try:
            scores = predict(compiled, outer, checkpoint_tag=tag)
        except PredictionSessionComplete:
            print(json.dumps({'status': 'resumable', 'phase': 'outer', 'arm': arm}))
            return
        value, records, cells = metrics(scores, outer, recipe['selection_weights'], data['candidate_key'])
        group_map = {g[0]: g for g in outer}
        formulas_available = args.evidence.is_dir() and (args.evidence / 'candidate_formula.npy').exists()
        candidate_formula = np.load(args.evidence / 'candidate_formula.npy', mmap_mode='r') if formulas_available else None
        truth_formula = np.load(args.evidence / 'truth_formula.npy', mmap_mode='r') if formulas_available else None
        for record in records:
            group = group_map[record['qid']]
            rows, positive = group[1], group[4]
            record['acquisitions'] = (int(data['valid'][rows[0]].sum()) if len(rows) else
                                     next(q['acquisitions'] for q in manifest['query_population'] if q['qid'] == record['qid']))
            if formulas_available and positive.any():
                eligible = np.array([valid_metric_key(k) for k in data['candidate_key'][rows]])
                competing = (candidate_formula[rows] == truth_formula[rows[0]]) & ~positive & eligible
                record['same_formula_margin'] = (float(scores[rows[positive]].max() - scores[rows[competing]].max())
                                                  if competing.any() else None)
        report['arms'][arm] = {'outer_mrr25': value, 'cells': cells, 'queries': records}
        cost_path = args.out / f'{arm}-cost.json'
        if cost_path.exists():
            report['arms'][arm]['cost'] = json.loads(cost_path.read_text())
        try:
            duplicated = predict(compiled, outer, 'duplicate', checkpoint_tag=tag + '-duplicate')
        except PredictionSessionComplete:
            print(json.dumps({'status': 'resumable', 'phase': 'duplication', 'arm': arm}))
            return
        duplicate_mrr, duplicate_records, _ = metrics(duplicated, outer, recipe['selection_weights'], data['candidate_key'])
        populated_rows = np.concatenate([g[1] for g in outer if len(g[1])])
        rank_by_id = {r['qid']: r['rank'] for r in records}
        report['arms'][arm]['duplication_sensitivity'] = {
            'method': 'repeat every retained acquisition exactly twice; no new measurement evidence',
            'weighted_mrr25_delta': duplicate_mrr - value,
            'changed_truth_ranks': sum(r['rank'] != rank_by_id[r['qid']] for r in duplicate_records),
            'mean_absolute_logit_change': float(np.abs(duplicated[populated_rows] - scores[populated_rows]).mean())}
        try:
            one_scores = predict(compiled, outer, 'one', checkpoint_tag=tag + '-one')
        except PredictionSessionComplete:
            print(json.dumps({'status': 'resumable', 'phase': 'one-acquisition', 'arm': arm}))
            return
        one_mrr, _, _ = metrics(one_scores, outer, recipe['selection_weights'], data['candidate_key'])
        report['arms'][arm]['one_acquisition_subset'] = {
            'method': 'first frozen incoming acquisition per query, candidate independent', 'weighted_mrr25': one_mrr}
        strata = {}
        for record in records:
            count = record['acquisitions']
            stratum = str(count) if count <= 2 else ('3-4' if count <= 4 else '5+')
            strata.setdefault(stratum, []).append(record['mrr25'])
        report['arms'][arm]['acquisition_count_strata'] = {
            s: {'queries': len(values), 'unweighted_mrr25': float(np.mean(values))} for s, values in strata.items()}
        np.save(args.out / f'{arm}-outer-scores.npy', scores)
    report['paired'] = {control: paired_report(report['arms']['set']['queries'], report['arms'][control]['queries'],
                                              recipe['selection_weights']) for control in ('independent', 'scalar')}
    exposures = [report['arms'][arm].get('cost', {}).get('query_exposures') for arm in ARMS]
    report['equal_realized_exposure'] = len(set(exposures)) == 1 and exposures[0] is not None
    atomic_json(args.out / 'report.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cost-protocol', type=Path)
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--profile', action='store_true', help='real train and largest evaluation shapes; cost only')
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--validate-migration', action='store_true', help='read-only payload comparison; requires --extract --profile')
    parser.add_argument('--scorer-proof', type=Path, help='independent fullshape numerical and performance proof')
    parser.add_argument('--score-cache', type=Path, help='full-population immutable precomputed row mapping')
    parser.add_argument('--migration-proof', type=Path, help='explicit bound execution transition preserving durable evidence')
    parser.add_argument('--queries', type=Path)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--ckpt', type=Path)
    parser.add_argument('--spectra', type=Path, default=Path('data/corpus/spectra_store'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--split', choices=('train', 'development', 'outer'))
    parser.add_argument('--disk-budget-bytes', type=int, default=24 * 1024**3)
    parser.add_argument('--disk-reserve-bytes', type=int, default=8 * 1024**3)
    parser.add_argument('--fit-artifact-bytes', type=int, default=1024**3)
    parser.add_argument('--extraction-spectra', type=int, default=2048)
    parser.add_argument('--extraction-candidates', type=int, default=16384)
    parser.add_argument('--allow-upstream-contamination', action='store_true',
                        help='engineering evaluation only; acknowledge historical W1 guided dependencies')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--baseline-config', type=Path, default=Path('runs/inverse/v3_frag/config.json'))
    parser.add_argument('--training-decoys', type=int, default=31)
    parser.add_argument('--training-acquisitions', type=int, default=4)
    parser.add_argument('--session-minutes', type=float, default=25.)
    parser.add_argument('--development-queries', type=Path, default=Path('data/tmp/fcp/dev_queries.parquet'))
    parser.add_argument('--development-candidates', type=Path,
                        default=Path('data/eval_v2g/shortlist_v3_frag_nosid_f.parquet'))
    parser.add_argument('--outer-queries', type=Path, default=Path('data/tmp/fcp/outer_queries.parquet'))
    parser.add_argument('--outer-candidates', type=Path,
                        default=Path('data/eval_v2g/shortlist_v3_frag_nosid_f.parquet'))
    args = parser.parse_args()
    if args.validate_migration and (not args.extract or not args.profile or args.scorer_proof is None):
        parser.error('--validate-migration requires --extract --profile --scorer-proof')
    if args.prepare:
        prepare(args)
    elif args.extract:
        if any(x is None for x in (args.queries, args.candidates, args.ckpt)):
            parser.error('--extract requires --queries, --candidates and --ckpt')
        extract(args)
    elif args.audit_only:
        data, groups, _ = load_evidence(args.evidence, args.manifest)
        print(json.dumps({'candidates': len(data['qid']), 'groups': len(groups),
                          'shape': list(data['features'].shape),
                          'groups_by_split': {s: sum(g[2] == s for g in groups)
                                             for s in ('train', 'development', 'outer')}}, indent=2))
    else:
        if args.recipe is None or args.out is None:
            parser.error('--recipe and --out required for training')
        run(args)


if __name__ == '__main__':
    main()
