"""Finite, model-free observed-spelling pruning; baseline parity precedes expansion.

Each invocation writes a NEW immutable result directory. Baseline and strengthened
are separate finite phases; strengthened requires an independently bound successful
baseline receipt. Never creates jobs, runs models, or changes the validation archive.
"""
from __future__ import annotations

# ruff: noqa: E402
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[name] = '1'

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import rdBase

import casmi.chem as chemistry
import casmi.denovo.alignment_selection as selection
import casmi.denovo.alignment_spelling as spelling
from casmi.denovo.alignment_selection import file_digest, load_contract, verify_sources

PACKET = Path('data/tmp/intellectual_execution_20261012/measured_alignment_v1')
BENCH = Path('data/tmp/v13/execution_root_v4/bench')
CONDITIONS = Path('data/tmp/v13/execution_root_v4/conditions')
TOTAL_VARIANTS = 267645


def read_bound(path, digest):
    if not isinstance(digest, str) or len(digest) != 64 or file_digest(path) != digest:
        raise ValueError('independently bound receipt digest differs')
    return json.loads(path.read_text())


def validated_universe(folder, discovery_digest, validation_digest, *, expected_count=TOTAL_VARIANTS):
    """Validate exact complete row universe, all shard bytes and FP shape before use."""
    discovery = read_bound(folder / 'discovery.json', discovery_digest)
    receipt = read_bound(folder / 'validation.json', validation_digest)
    variants = pl.read_parquet(folder / 'variants.parquet')
    if (receipt['status'] != 'all_declared_spellings_validated' or
            receipt['discovery_sha256'] != discovery_digest or
            receipt['validated_variants'] != expected_count or receipt['total_variants'] != expected_count or
            discovery['counts']['variants'] != expected_count or len(variants) != expected_count or
            variants['variant_id'].to_list() != list(range(expected_count)) or
            variants.select('metric_key', 'smiles').n_unique() != expected_count):
        raise ValueError('complete exact observed spelling universe required')
    verify_sources(folder, discovery['outputs_sha256'])
    shard_folder = folder / 'validated'
    expected_names = {f'{i:09d}{suffix}' for i in range(0, expected_count, 512)
                      for suffix in ('.json', '.parquet')}
    if set(receipt['shards_sha256']) != expected_names or {p.name for p in shard_folder.iterdir()} != expected_names:
        raise ValueError('complete exact validation shard set required')
    verify_sources(shard_folder, receipt['shards_sha256'])
    parts = []
    for start in range(0, expected_count, 512):
        path = shard_folder / f'{start:09d}.parquet'
        proof = json.loads(path.with_suffix('.json').read_text())
        expected = variants.slice(start, 512)
        if (proof['start'] != start or proof['count'] != len(expected) or
                proof['sha256'] != receipt['shards_sha256'][path.name] or
                proof['variants_sha256'] != discovery['outputs_sha256']['variants.parquet'] or
                proof['chemistry'] != discovery['chemistry']):
            raise ValueError('validation proof binding differs')
        part = pl.read_parquet(path)
        if (part.columns != [*expected.columns, 'fingerprint'] or
                not part.select(expected.columns).equals(expected) or
                part.schema['fingerprint'] != pl.List(pl.UInt64) or
                part['fingerprint'].null_count() or not (part['fingerprint'].list.len() == 32).all()):
            raise ValueError('validated fingerprint rows/width differ')
        parts.append(part)
    combined = pl.concat(parts)
    fps = np.asarray(combined['fingerprint'].to_list(), dtype=np.uint64)
    if fps.shape != (expected_count, 32) or not np.any(fps, axis=1).all():
        raise ValueError('nonzero 2048-bit fingerprints required')
    return discovery, receipt, variants, fps


def exact_variants(table, variants, key_column):
    """Resolve original key AND spelling, preserving table order without rekeying."""
    original = table.select(pl.col(key_column).alias('metric_key'), 'smiles').with_row_index('_original_row')
    joined = original.join(variants, on=['metric_key', 'smiles'], how='left', validate='m:1').sort('_original_row')
    if len(joined) != len(table) or joined['variant_id'].null_count():
        raise ValueError('original identity/spelling absent from validated universe')
    return joined['variant_id'].to_numpy().astype(np.int64)


def parity_gate(actual_b1, actual_validation, expected_b1, expected_validation):
    """No tolerance: original float64 ratios and inclusive cap masks must match."""
    if (actual_b1.shape != expected_b1.shape or actual_validation.shape != expected_validation.shape or
            not np.array_equal(actual_b1, expected_b1) or not np.array_equal(actual_validation, expected_validation)):
        raise ValueError('historical single-spelling parity failed; no strengthened claim permitted')


def stream_references(index, references, fps, original_ids, *, expanded):
    for row, original_id in zip(references.iter_rows(named=True), original_ids, strict=True):
        ids = row['variant_ids'] if expanded else [int(original_id)]
        keys, maximum, candidate, ref = index.maximum(fps[np.asarray(ids, dtype=np.int64)])
        cap = float(row['threshold'])
        if not np.isfinite(cap) or not 0 <= cap <= 1:
            raise ValueError('finite frozen cap required')
        yield row, keys, maximum, maximum >= cap, candidate, np.asarray(ids)[ref]


def ownership_counts(structures, owner, excluded):
    if (owner.ndim != 1 or owner.dtype.kind not in 'iu' or np.any(owner < 0) or
            np.any(owner >= len(structures)) or excluded.shape != (len(structures),)):
        raise ValueError('bound prepared ownership differs')
    dev = structures['development'].to_numpy()
    return {'retained_identities': int((~excluded).sum()),
            'retained_training_identities': int((~excluded & ~dev).sum()),
            'retained_development_identities': int((~excluded & dev).sum()),
            'retained_acquisitions': int((~excluded[owner]).sum()),
            'retained_training_acquisitions': int((~excluded[owner] & ~dev[owner]).sum()),
            'retained_development_acquisitions': int((~excluded[owner] & dev[owner]).sum())}


def prepare(args):
    root = args.root.resolve()
    folder = args.discovery.resolve()
    d, receipt, variants, fps = validated_universe(folder, args.discovery_sha256, args.validation_sha256)
    if (d['chemistry']['rdkit'] != rdBase.rdkitVersion or d['chemistry']['bits'] != 2048 or
            d['chemistry']['radius'] != 2 or d['chemistry']['chem_sha256'] != file_digest(Path(chemistry.__file__))):
        raise ValueError('runtime chemistry differs from validated chemistry')
    validation_script = Path(__file__).with_name('audit_alignment_spellings.py')
    if file_digest(args.discovery_source) != d['script_sha256']:
        raise ValueError('historical discovery source bytes differ')
    if (receipt['script_sha256'] != file_digest(validation_script) or
            d['helper_sha256'] != file_digest(Path(spelling.__file__))):
        raise ValueError('validation source differs from completed receipt')
    # Input paths/digests are protected by the independently supplied discovery hash.
    verify_sources(root, d['inputs_sha256'])
    contract = load_contract(args.selection, expected_sha256=args.selection_sha256, source_root=root)
    if args.selection_sha256 != d['selection_sha256']:
        raise ValueError('selection differs from discovered population')
    prep_path = root / PACKET / 'prepared/manifest.json'
    expected_prep = contract.document['source_files'].get(str(PACKET / 'prepared/manifest.json'))
    if expected_prep is None:
        raise ValueError('prepared manifest not independently source bound')
    verify_sources(root, {str(PACKET / 'prepared/manifest.json'): expected_prep})
    prep = json.loads(prep_path.read_text())
    for path, digest in prep['outputs'].items():
        p = Path(path)
        if not p.is_relative_to(root):
            raise ValueError('prepared output escapes root')
        verify_sources(root, {str(p.relative_to(root)): digest})
    s = pl.read_parquet(root / PACKET / 'prepared/structures.parquet')
    b = pl.read_parquet(root / BENCH / 'b1.parquet')
    v = pl.read_parquet(root / CONDITIONS / 'validation.parquet')
    if len(s) != 260145 or s['metric_key'].n_unique() != len(s) or len(b) != 682 or len(v) != 900:
        raise ValueError('historical populations differ')
    candidate_ids = exact_variants(s, variants, 'metric_key')
    groups = variants.group_by('metric_key', maintain_order=True).agg(pl.col('variant_id').alias('variant_ids'))
    refs = []
    originals = []
    for kind, table, key_column in [('b1', b, 'metric_key'), ('validation', v, 'key')]:
        ids = exact_variants(table, variants, key_column)
        r = table.select(pl.col(key_column).alias('metric_key')).with_row_index('reference_row')
        r = r.with_columns(kind=pl.lit(kind), threshold=b['cap'] if kind == 'b1' else pl.lit(.7),
                           reference_qid=b['qid'].cast(pl.Int64) if kind == 'b1' else pl.lit(-1, dtype=pl.Int64))
        r = r.join(groups, on='metric_key', how='left', validate='m:1').sort('reference_row')
        refs.append(r)
        originals.extend(ids.tolist())
    references = pl.concat(refs)
    owner_data = np.load(root / PACKET / 'prepared/ownership.npz')
    owner, spectra = owner_data['owner'], owner_data['spectra']
    if (owner.ndim != 1 or owner.dtype.kind not in 'iu' or np.any(owner < 0) or np.any(owner >= len(s)) or
            spectra.ndim != 1 or spectra.dtype.kind not in 'iu' or np.any(spectra < 0) or
            len(owner) != prep['acquisitions'] or len(spectra) != len(owner) or len(np.unique(spectra)) != len(spectra) or
            not np.all(np.bincount(owner, minlength=len(s)) > 0)):
        raise ValueError('prepared acquisition ownership/count differs')
    return root, d, receipt, variants, fps, s, candidate_ids, references, np.asarray(originals), owner


def run(args):
    started = time.monotonic()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('new immutable result directory required')
    source_paths = [Path(__file__), Path(spelling.__file__), Path(chemistry.__file__), Path(selection.__file__),
                    Path(__file__).with_name('audit_alignment_spellings.py'), args.discovery_source]
    source_hashes = {str(p.resolve()): file_digest(p) for p in source_paths}
    root, discovery, validation, variants, fps, s, original, refs, reference_ids, owner = prepare(args)
    original_keys = s['metric_key'].to_numpy()
    sorted_order = np.argsort(original_keys)
    sorted_keys = original_keys[sorted_order]
    inverse = np.argsort(sorted_order)
    if args.phase == 'baseline':
        index = spelling.CandidateIndex(original_keys, fps[original])
        b1 = np.zeros(len(s), bool)
        val = np.zeros(len(s), np.float64)
        counts = []
        for r, keys, maximum, excluded, _, _ in stream_references(index, refs, fps, reference_ids, expanded=False):
            if not np.array_equal(keys, sorted_keys):
                raise ValueError('candidate identity order differs')
            maximum, excluded = maximum[inverse], excluded[inverse]
            if r['kind'] == 'b1':
                b1 |= excluded
            else:
                val = np.maximum(val, maximum)
            counts.append({'kind': r['kind'], 'reference_row': r['reference_row'], 'reference_qid': r['reference_qid'], 'threshold': r['threshold'],
                           'excluded_identities': int(excluded.sum())})
        expected_b1 = np.load(root / PACKET / 'audit/b1_cap_hit.npy')
        expected_val = np.load(root / PACKET / 'audit/max_sim_to_validation900.npy')
        parity_gate(b1, val, expected_b1, expected_val)
        out.mkdir(parents=True)
        np.save(out / 'b1_union.npy', b1)
        np.save(out / 'validation_max.npy', val)
        report = {'status': 'exact_historical_baseline_parity_passed', 'per_reference': counts,
                  'ownership': ownership_counts(s, owner, b1 | (val >= .7))}
    else:
        if args.baseline is None or args.baseline_sha256 is None:
            raise ValueError('independently bound baseline receipt required')
        baseline = read_bound(args.baseline / 'report.json', args.baseline_sha256)
        if (baseline['status'] != 'exact_historical_baseline_parity_passed' or
                baseline['discovery_sha256'] != args.discovery_sha256 or baseline['validation_sha256'] != args.validation_sha256 or
                baseline['selection_sha256'] != args.selection_sha256):
            raise ValueError('baseline bindings/status differ')
        verify_sources(args.baseline, baseline['outputs_sha256'])
        base_b1 = np.load(args.baseline / 'b1_union.npy')
        base_val = np.load(args.baseline / 'validation_max.npy')
        parity_gate(base_b1, base_val, np.load(root / PACKET / 'audit/b1_cap_hit.npy'),
                    np.load(root / PACKET / 'audit/max_sim_to_validation900.npy'))
        wanted = variants.filter(pl.col('metric_key').is_in(s['metric_key']))
        expanded_ids = wanted['variant_id'].to_numpy().astype(np.int64)
        index = spelling.CandidateIndex(wanted['metric_key'].to_numpy(), fps[expanded_ids])
        # Two union families, each split B1 versus validation; only O(identities) masks.
        unions = {(kind, scope): np.zeros(len(s), bool) for kind in ('b1', 'validation') for scope in ('candidate', 'both')}
        # Five numeric fields per family: <= 4*N*5*8 bytes; no Python record dictionary.
        witnesses = {family: {name: np.zeros(len(s), dtype=np.float64 if name in ('threshold', 'similarity') else np.int64)
                     for name in ('reference_row', 'threshold', 'similarity', 'candidate_variant_id', 'reference_variant_id')}
                     for family in unions}
        counts = []
        baseline_counts = {(r['kind'], r['reference_row']): r['excluded_identities'] for r in baseline['per_reference']}
        candidate_counts = {}
        for expanded_ref in (False, True):
            scope = 'both' if expanded_ref else 'candidate'
            for r, keys, maximum, excluded, cw, rw in stream_references(index, refs, fps, reference_ids, expanded=expanded_ref):
                if not np.array_equal(keys, sorted_keys):
                    raise ValueError('expanded candidate identity order differs')
                maximum, excluded, cw, rw = (x[inverse] for x in (maximum, excluded, cw, rw))
                union = unions[(r['kind'], scope)]
                first = np.flatnonzero(excluded & ~union)
                witness = witnesses[(r['kind'], scope)]
                witness['reference_row'][first] = r['reference_row']
                witness['threshold'][first] = r['threshold']
                witness['similarity'][first] = maximum[first]
                witness['candidate_variant_id'][first] = expanded_ids[cw[first]]
                witness['reference_variant_id'][first] = rw[first]
                union |= excluded
                count = int(excluded.sum())
                reference_key = (r['kind'], r['reference_row'])
                if not expanded_ref:
                    candidate_counts[reference_key] = count
                counts.append({'kind': r['kind'], 'reference_row': r['reference_row'], 'reference_qid': r['reference_qid'], 'scope': scope,
                    'added_reference_after_candidate': count - candidate_counts[reference_key] if expanded_ref else 0,
                    'threshold': r['threshold'], 'excluded_identities': count,
                    'added_vs_original': count - baseline_counts[(r['kind'], r['reference_row'])]})
        out.mkdir(parents=True)
        summary = {}
        for kind in ('b1', 'validation'):
            original_mask = base_b1 if kind == 'b1' else base_val >= .7
            candidate, both = unions[(kind, 'candidate')], unions[(kind, 'both')]
            if np.any(original_mask & ~candidate) or np.any(candidate & ~both):
                raise ValueError('spelling expansion violated monotonicity')
            summary[kind] = {'original_union': int(original_mask.sum()), 'candidate_expanded_union': int(candidate.sum()),
                'both_expanded_union': int(both.sum()), 'added_candidate_spelling': int((candidate & ~original_mask).sum()),
                'added_reference_after_candidate': int((both & ~candidate).sum())}
            np.save(out / f'{kind}_candidate_union.npy', candidate)
            np.save(out / f'{kind}_both_union.npy', both)
        witness_parts = []
        for (kind, scope), fields in witnesses.items():
            selected = np.flatnonzero(unions[(kind, scope)])
            witness_parts.append(pl.DataFrame({'prepared_row': selected, 'metric_key': original_keys[selected],
                **{name: values[selected] for name, values in fields.items()}}).with_columns(kind=pl.lit(kind), scope=pl.lit(scope)))
        witness_table = pl.concat(witness_parts)
        witness_table.write_parquet(out / 'exclusion_witnesses.parquet')
        witness_ids = set(witness_table['candidate_variant_id']) | set(witness_table['reference_variant_id'])
        occurrences = pl.read_parquet(args.discovery / 'occurrences.parquet')
        occurrences.filter(pl.col('variant_id').is_in(witness_ids)).write_parquet(out / 'witness_occurrences.parquet')
        retained = ~(unions[('b1', 'both')] | unions[('validation', 'both')])
        s.select('mol_id', 'metric_key', 'development').with_columns(retained=pl.Series(retained)).write_parquet(out / 'identity_retention.parquet')
        acquisition_rows = np.flatnonzero(retained[owner])
        original_ownership = np.load(root / PACKET / 'prepared/ownership.npz')
        np.savez(out / 'retained_ownership.npz', original_acquisition_row=acquisition_rows,
                 original_prepared_owner=owner[acquisition_rows],
                 store_spectrum_indices=original_ownership['spectra'][acquisition_rows])
        report = {'status': 'prospective_observed_spellings_pruned', 'per_reference': counts, 'union_counts': summary,
            'baseline_sha256': args.baseline_sha256,
            'addition_attribution': 'Sequential: candidate expansion at original reference, then reference expansion. Unions are reported separately; overlapping B1/validation exclusions are not additive.',
            'ownership': ownership_counts(s, owner, ~retained),
            'witness_numeric_workspace_bytes': 4 * len(s) * 5 * 8,
            'retained_ownership_semantics': 'Original prepared row indices, not compacted retained-identity indices; acquisition rows preserve original ownership.npz order.'}
    # Reverify the bound evidence before publishing; validation history is never modified.
    verify_sources(root, discovery['inputs_sha256'])
    verify_sources(args.discovery, discovery['outputs_sha256'])
    verify_sources(args.discovery / 'validated', validation['shards_sha256'])
    load_contract(args.selection, expected_sha256=args.selection_sha256, source_root=root)
    if args.phase == 'strengthened':
        read_bound(args.baseline / 'report.json', args.baseline_sha256)
        verify_sources(args.baseline, baseline['outputs_sha256'])
    for p in source_paths:
        if file_digest(p) != source_hashes[str(p.resolve())]:
            raise ValueError('executing source changed')
    if file_digest(args.discovery / 'discovery.json') != args.discovery_sha256 or file_digest(args.discovery / 'validation.json') != args.validation_sha256:
        raise ValueError('input receipt changed')
    report.update(discovery_sha256=args.discovery_sha256, validation_sha256=args.validation_sha256,
        selection_sha256=args.selection_sha256, source_sha256=source_hashes, chemistry=discovery['chemistry'],
        historical_discovery_script_sha256=discovery['script_sha256'],
        discovery_source_scope='Historical discovery source bytes verified against its independently bound receipt; current validation script and helper bytes verified separately.',
        runtime={'numpy': np.__version__, 'polars': pl.__version__, 'rdkit': rdBase.rdkitVersion},
        source_inputs_reverified_after_calculation=True,
        scope='Declared observed spellings only; historical corpus key-index limitation retained; no generator cap repair, model execution or training authorization.',
        elapsed_seconds=time.monotonic() - started,
        outputs_sha256={p.name: file_digest(p) for p in sorted(out.iterdir())})
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_reference'}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['baseline', 'strengthened'])
    for name in ('root', 'discovery', 'discovery-source', 'selection', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('discovery', 'validation', 'selection'):
        p.add_argument('--' + name + '-sha256', required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--baseline-sha256')
    run(p.parse_args())


if __name__ == '__main__':
    main()
