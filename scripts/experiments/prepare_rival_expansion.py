"""Publish a NONREADY rival request packet; never normalize, score or query the DB."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl

PRODUCER_SOURCE = Path(__file__).resolve()
PRODUCER_BYTES = PRODUCER_SOURCE.read_bytes()


def stamp(path):
    value = path.stat()
    return {"size": value.st_size, "device": value.st_dev, "inode": value.st_ino,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def indexed(connection, table, column, values):
    if (table, column) not in {("canonical", "original"), ("metric", "smiles")}:
        raise ValueError("unsupported normalization lookup")
    result = {}
    values = sorted(set(values))
    for start in range(0, len(values), 400):
        subset = values[start:start + 400]
        query = f'SELECT * FROM {table} WHERE {column} IN ({",".join("?" for _ in subset)})'
        result.update((row[0], row) for row in connection.execute(query, subset))
    return result


def classify(raw, canonical, metrics, excluded, current_pairs, molecule_counts, coverage, binding_sha):
    record = canonical.get(raw['original_smiles'])
    normalized = None if record is None else record[1]
    metric = None if normalized is None else metrics.get(normalized)
    key = None if metric is None else metric[1]
    cached = record is not None and metric is not None
    valid = cached and key is not None and key not in excluded and key != raw['truth_key'] and record[2] == raw['truth_formula']
    rejected = cached and not valid
    existing_pair = cached and (raw['query_id'], normalized, key) in current_pairs
    missing_positions = [p for p in raw['spectra'] if not cached or (raw['query_id'], normalized, key, p) not in coverage]
    return {**raw, 'canonical_smiles': normalized, 'canonical_formula': None if record is None else record[2],
        'canonical_metric_key': key, 'normalization_cached_verified': cached,
        'canonical_row_checksum': None if record is None else record[-1],
        'metric_row_checksum': None if metric is None else metric[-1],
        'normalization_binding_sha256': binding_sha,
        'hard_source_key_disagrees': cached and key != raw['hard_source_key'],
        'raw_key_provisional_excluded': raw['hard_source_key'] in excluded or raw['hard_source_key'] == raw['truth_key'],
        'canonical_formula_and_exclusion_valid': valid, 'existing_current_candidate_pair': existing_pair,
        'candidate_status': 'REJECTED_CANONICAL_IDENTITY_OR_FORMULA' if rejected else
            'PENDING_NORMALIZATION' if not cached else 'CANONICAL_VALID',
        'allowed_source_status': 'INHERITED_PARENT_CANONICAL_PAIR' if existing_pair else 'UNVERIFIED_ALLOWED_DB_FLAGS',
        'frozen_state_status': 'PENDING_NORMALIZATION' if not cached else
            ('SUPPORTED_CURRENT_FROZEN_STATE' if molecule_counts.get(normalized, 0) > 0 else
             'UNSUPPORTED_CURRENT_FROZEN_STATE' if normalized in molecule_counts else 'PENDING_GPU_EXPORT_AFTER_SOURCE_VERIFICATION'),
        'current_frozen_fragment_count': molecule_counts.get(normalized),
        'missing_baseline_spectrum_positions': missing_positions,
        'baseline_status': 'EXISTING_EXACT_SUPPORTED_SCALAR_COVERAGE' if cached and not missing_positions else
            'PENDING_EXACT_GPU_SCORING_AFTER_SOURCE_VERIFICATION',
        'normalization_requested': not cached,
        'allowed_membership_requested': not rejected and not existing_pair,
        'frozen_state_requested': not rejected and molecule_counts.get(normalized, 0) <= 0,
        'baseline_ll_requested': not rejected and bool(missing_positions), 'trainable': False}


def _guard_output(out, new_normalization_cache, readonly_directories):
    out, new_normalization_cache = out.resolve(), new_normalization_cache.resolve()
    if out.exists() or out.with_name(out.name + '.pending').exists():
        raise FileExistsError('immutable publication destination already exists')
    for protected in readonly_directories:
        protected = protected.resolve()
        if out == protected or out.is_relative_to(protected) or protected.is_relative_to(out):
            raise ValueError('output overlaps a readonly input directory')
        if new_normalization_cache == protected or new_normalization_cache.is_relative_to(protected):
            raise ValueError('new normalization cache must not modify a readonly input')
    if new_normalization_cache.exists() or new_normalization_cache == out or out.is_relative_to(new_normalization_cache) or new_normalization_cache.is_relative_to(out):
        raise ValueError('new normalization cache proposal must be a new separate path')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic(frame):
    h = hashlib.sha256()
    h.update(json.dumps(frame.columns, separators=(',', ':')).encode() + b'\n')
    for row in frame.iter_rows():
        h.update(json.dumps(row, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode() + b'\n')
    return h.hexdigest()


def prepare(root: Path, parent_packet: Path, out: Path, normalization_manifest: Path,
            normalization_db: Path, hard_source: Path, baseline_cache: Path,
            frozen_packet: Path, new_normalization_cache: Path) -> dict:
    """Publish requests only. All input paths are read-only; outputs cannot replace them."""
    root = root.resolve()
    def resolve(path):
        return (path if path.is_absolute() else root / path).resolve()

    parent_packet, out = resolve(parent_packet), resolve(out)
    normalization_manifest, normalization_db = resolve(normalization_manifest), resolve(normalization_db)
    hard_source, baseline_cache, frozen_packet = resolve(hard_source), resolve(baseline_cache), resolve(frozen_packet)
    new_normalization_cache = resolve(new_normalization_cache)
    _guard_output(out, new_normalization_cache, [parent_packet, normalization_db.parent, baseline_cache, frozen_packet, hard_source.parent])
    watched = [parent_packet / 'manifest.json', parent_packet / 'queries.parquet', parent_packet / 'candidates.parquet',
               parent_packet / 'molecules.parquet', frozen_packet / 'frozen/manifest.json', frozen_packet / 'frozen/counts.npy',
               normalization_manifest, normalization_db, hard_source, Path(__file__).resolve(), baseline_cache / 'complete.json', baseline_cache / 'per_acquisition.parquet']
    before = {str(p): stamp(p) for p in watched}
    if digest(PRODUCER_SOURCE) != hashlib.sha256(PRODUCER_BYTES).hexdigest():
        raise ValueError('producer source changed since module import')
    parent = json.loads((parent_packet / 'manifest.json').read_text())
    if normalization_manifest != Path(parent['normalization_manifest']).resolve():
        raise ValueError('explicit normalization manifest differs from parent binding')
    normalization = json.loads(normalization_manifest.read_text())
    db = normalization_db
    if db != normalization_manifest.parent / 'records.sqlite':
        raise ValueError('normalization database must match manifest records.sqlite role')
    hard = hard_source
    if str(hard) not in parent['sources']:
        raise ValueError('hard source is not bound by parent manifest')
    baseline_manifest = json.loads((baseline_cache / 'complete.json').read_text())
    frozen_manifest = json.loads((frozen_packet / 'frozen/manifest.json').read_text())
    if frozen_packet != parent_packet:
        raise ValueError('current availability requires the exact parent frozen packet')
    for name, expected in parent['outputs'].items():
        if digest(parent_packet / name) != expected:
            raise ValueError('parent population output changed: ' + name)
    parent_sha = digest(parent_packet / 'manifest.json')
    if frozen_manifest['packet_sha256'] != parent_sha or baseline_manifest['packet_sha256'] != parent_sha:
        raise ValueError('existing frozen/baseline population mismatch')
    if frozen_manifest['checkpoint_sha256'] != baseline_manifest['checkpoint_sha256']:
        raise ValueError('frozen state and scalar baseline encoder checkpoints differ')
    for name, expected in baseline_manifest['outputs'].items():
        if digest(baseline_cache / name) != expected:
            raise ValueError('baseline scalar output changed')
    if digest(frozen_packet / 'frozen/counts.npy') != frozen_manifest['files']['counts.npy']:
        raise ValueError('frozen count table changed')
    queries = pl.read_parquet(parent_packet / 'queries.parquet').filter(pl.col('split') == 'train')
    owners = queries.select('query_id', pl.col('query_id').str.strip_prefix('train:').cast(pl.UInt32).alias('mol_id'),
                            pl.col('formula').alias('truth_formula'), 'truth_key', 'spectra')
    rows = (pl.scan_parquet(hard).with_row_index('hard_row_index')
            .filter(pl.col('mol_id').is_in(owners['mol_id'].implode()))
            .join(owners.lazy(), on='mol_id').filter(pl.col('formula') == pl.col('truth_formula'))
            .select('hard_row_index', 'mol_id', 'query_id', 'smiles', 'key', 'formula', 'truth_formula',
                    'truth_key', 'spectra', 'tanimoto').sort(['mol_id', 'tanimoto', 'key', 'smiles', 'hard_row_index'],
                        descending=[False, True, False, False, False]).collect())
    if owners.height == 0 or rows.height == 0:
        raise ValueError('no selected training owners or same-formula source rivals')
    if owners['mol_id'].n_unique() != owners.height:
        raise ValueError('training owner identifiers must be unique')
    rows = rows.rename({'smiles': 'original_smiles', 'key': 'hard_source_key'}).with_row_index('selected_row_id')
    con = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=2)
    try:
        con.execute('PRAGMA query_only=ON')
        binding = json.loads(con.execute('SELECT binding FROM metadata').fetchone()[0])
        binding_sha = json_hash(binding)
        if binding != normalization['binding'] or binding_sha != normalization['binding_sha256']:
            raise ValueError('normalization metadata mismatch')
        if digest(normalization_manifest) != parent['normalization_manifest_sha256']:
            raise ValueError('parent normalization manifest mismatch')
        for path, expected in binding['implementation'].items():
            implementation = Path(path)
            watched.append(implementation)
            before[str(implementation)] = stamp(implementation)
            if digest(implementation) != expected:
                raise ValueError('frozen normalization implementation changed')
        canonical = indexed(con, 'canonical', 'original', rows['original_smiles'])
        metrics = indexed(con, 'metric', 'smiles', [r[1] for r in canonical.values()])
        for record in [*canonical.values(), *metrics.values()]:
            if json_hash([binding_sha, *record[:-1]]) != record[-1]:
                raise ValueError('normalization row checksum mismatch')
    finally:
        con.close()
    excluded = set(parent['excluded_metric_keys'])
    old = pl.read_parquet(parent_packet / 'candidates.parquet')
    current_pairs = set(old.select('query_id', 'smiles', 'metric_key').iter_rows())
    current_molecules = pl.read_parquet(parent_packet / 'molecules.parquet')['smiles'].to_list()
    counts = np.load(frozen_packet / 'frozen/counts.npy', mmap_mode='r')
    if len(counts) != len(current_molecules):
        raise ValueError('frozen mapping shape mismatch')
    molecule_counts = dict(zip(current_molecules, map(int, counts), strict=True))
    baseline = pl.read_parquet(baseline_cache / 'per_acquisition.parquet',
                              columns=['query_id', 'smiles', 'metric_key', 'spectrum_position', 'supported', 'spec_ll'])
    if baseline.filter(pl.col('supported') & ~pl.col('spec_ll').is_finite().fill_null(False)).height:
        raise ValueError('supported baseline scalar is not finite')
    coverage = {(q, s, k, spec) for q, s, k, spec, ok, _ in baseline.iter_rows() if ok}
    enriched = [classify(raw, canonical, metrics, excluded, current_pairs, molecule_counts, coverage, binding_sha)
                for raw in rows.iter_rows(named=True)]
    expanded = pl.DataFrame(enriched).with_columns(
        *[pl.col(name).cast(pl.String) for name in ('canonical_smiles', 'canonical_formula', 'canonical_metric_key',
            'canonical_row_checksum', 'metric_row_checksum')], pl.col('current_frozen_fragment_count').cast(pl.Int64))
    request_base = ['selected_row_id', 'hard_row_index', 'query_id', 'mol_id', 'original_smiles',
                    'canonical_smiles', 'canonical_metric_key', 'spectra', 'canonical_formula_and_exclusion_valid']
    outputs = {
        'selected_raw_candidates.parquet': rows,
        'candidate_readiness.parquet': expanded,
        'known_valid_canonical_candidates.parquet': expanded.filter(pl.col('canonical_formula_and_exclusion_valid')),
        'normalization_requests.parquet': expanded.filter(pl.col('normalization_requested')).select(
            *request_base, pl.lit('CPU_NORMALIZATION_IN_NEW_CACHE_ONLY').alias('request')),
        'allowed_membership_requests.parquet': expanded.filter(pl.col('allowed_membership_requested')).select(
            *request_base, 'allowed_source_status', pl.lit('VERIFY_BOUND_PUBCHEM_COCONUT_LOTUS_FLAGS').alias('request')),
        'frozen_state_requests.parquet': expanded.filter(pl.col('frozen_state_requested')).select(
            *request_base, 'frozen_state_status', pl.lit('BLOCKED_UNTIL_NORMALIZATION_ALLOWED_SOURCE_AND_CHEMISTRY').alias('request')),
        'baseline_ll_requests.parquet': expanded.filter(pl.col('baseline_ll_requested')).select(
            *request_base, 'missing_baseline_spectrum_positions', 'baseline_status',
            pl.lit('BLOCKED_UNTIL_NORMALIZATION_ALLOWED_SOURCE_AND_CHEMISTRY').alias('request')),
        'owners.parquet': owners}
    target, stage = out, out.with_name(out.name + '.pending')
    if target.exists() or stage.exists():
        raise FileExistsError('immutable publication destination already exists')
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    files = {}
    for name, frame in outputs.items():
        frame.write_parquet(stage / name)
        with (stage / name).open('rb') as written:
            os.fsync(written.fileno())
        files[name] = {'sha256': digest(stage / name), 'rows': frame.height,
                       'semantic_sha256': semantic(frame), 'columns': frame.columns}
    if before != {str(p): stamp(p) for p in watched}:
        raise ValueError('input changed during read-only publication')
    raw_semantic = semantic(rows)
    retained = stage / 'retained-source/prepare_rival_expansion.py'
    retained.parent.mkdir()
    with retained.open('xb') as source_snapshot:
        source_snapshot.write(PRODUCER_BYTES)
        source_snapshot.flush()
        os.fsync(source_snapshot.fileno())
    if digest(retained) != hashlib.sha256(PRODUCER_BYTES).hexdigest() or stamp(PRODUCER_SOURCE) != before[str(PRODUCER_SOURCE)]:
        raise ValueError('producer source changed before source snapshot publication')
    manifest = {
        'schema': 'action-rival-expansion-input-v1', 'status': 'NONREADY_REQUEST_PACKET', 'trainable': False,
        'project_root': str(root), 'parent_packet': str(parent_packet), 'parent_manifest_sha256': parent_sha,
        'selection': 'all existing same-formula hard-source rows for exact unchanged parent training owners; no new ranks/model/normalization',
        'raw_order': 'mol_id ascending, tanimoto descending, hard_source_key ascending, original_smiles ascending, source global row ascending',
        'hard_source': {'path': str(hard), 'prior_attested_whole_file_sha256': parent['sources'][str(hard)],
            'whole_file_sha256_freshly_verified': False, 'observed_file_stamp': before[str(hard)],
            'selected_rows': rows.height, 'selected_semantic_sha256': raw_semantic,
            'selected_semantics': 'SHA256 compact JSON columns line followed by ordered JSON value row lines; includes source global row and float32-as-Python numeric Tanimoto'},
        'normalization': {'database': str(db), 'mode': 'READONLY_INDEXED_LOOKUPS',
            'metadata_binding_sha256': binding_sha, 'manifest_sha256': digest(normalization_manifest),
            'indexed_row_checksums_and_frozen_implementation_bytes_verified': True,
            'whole_sqlite_sha256_freshly_verified': False, 'prior_attested_sqlite_sha256': normalization['outputs']['records.sqlite'],
            'proposed_new_cache': str(new_normalization_cache.resolve()), 'never_append_parent_database': True},
        'frozen_state_binding': {'manifest': str(frozen_packet / 'frozen/manifest.json'),
            'manifest_sha256': digest(frozen_packet / 'frozen/manifest.json'), 'checkpoint_sha256': frozen_manifest['checkpoint_sha256'],
            'encoder_provenance_sha256': frozen_manifest['encoder_provenance_sha256'],
            'counts_sha256_verified': digest(frozen_packet / 'frozen/counts.npy'),
            'large_neural_arrays_rehashed': False, 'availability_scope': 'exact existing molecule table plus checksum-verified count table; availability only'},
        'baseline_binding': {'manifest': str(baseline_cache / 'complete.json'), 'manifest_sha256': digest(baseline_cache / 'complete.json'),
            'scalar_output_sha256_verified': baseline_manifest['outputs']['per_acquisition.parquet'],
            'checkpoint_sha256': baseline_manifest['checkpoint_sha256'],
            'scope': 'exact query/SMILES/metric-key/spectrum-position supported row coverage, no output recalculation'},
        'outputs': files, 'reproducer': {'path': str(target / 'retained-source/prepare_rival_expansion.py'),
            'sha256': hashlib.sha256(PRODUCER_BYTES).hexdigest(), 'original_source_path': str(PRODUCER_SOURCE),
            'source_pre_post_stamp': before[str(PRODUCER_SOURCE)], 'source_snapshot_inside_packet': True},
        'classification': {'known_canonical_invalid_rows': expanded.filter(pl.col('candidate_status') == 'REJECTED_CANONICAL_IDENTITY_OR_FORMULA').height,
            'rejected_rows_retained_for_provenance_but_not_requested_downstream': True},
        'blocking_conditions': ['new rows lack allowed database flag attestation', 'missing canonical normalization requires a NEW cache',
            'canonical metric/formula/exclusion/dedup validation precedes final up-to31 selection',
            'short owners must retain explicit masks, not duplicate rivals', 'missing neural states and baseline scalar scores are requests only',
            'no GPU export/scoring, training, evaluation or job authority is conveyed by this artifact'],
        'scoped_preservation': 'only this NEW owned directory was written; existing SQLite/packets/cache and all jobs untouched'}
    with (stage / 'manifest.json').open('w') as published:
        published.write(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        published.flush()
        os.fsync(published.fileno())
    os.rename(stage, target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'parent', 'out', 'normalization-manifest', 'normalization-db', 'hard-source',
                 'baseline', 'frozen-packet', 'new-normalization-cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.parent, args.out, args.normalization_manifest, args.normalization_db,
                     args.hard_source, args.baseline, args.frozen_packet, args.new_normalization_cache)
    print(json.dumps({'status': result['status'], 'outputs': {k: v['rows'] for k, v in result['outputs'].items()}}, indent=2))


if __name__ == '__main__':
    main()
