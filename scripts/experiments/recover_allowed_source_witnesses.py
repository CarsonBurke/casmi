"""Recover exact allowed-source rows from explicitly bounded Parquet row groups.

Mass statistics prioritize reads only. Unread or unmatched structures always
remain unresolved. Neither neural readiness nor candidate validity is certified.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi.chem import formula_mass, parse_formula

COLUMNS = ['smiles', 'in_pubchem', 'in_coconut', 'in_lotus']
MAX_BYTES = 64 << 20
IMPLEMENTATIONS = {Path(p).resolve(): Path(p).read_bytes()
                   for p in (__file__, formula_mass.__code__.co_filename)}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def footer(path):
    with path.open('rb') as stream:
        stream.seek(-8, 2)
        trailer = stream.read(8)
        if trailer[4:] != b'PAR1':
            raise ValueError('ordinary Parquet footer required')
        size = struct.unpack('<I', trailer[:4])[0]
        if size > 4 << 20:
            raise ValueError('footer exceeds bounded metadata budget')
        stream.seek(-8 - size, 2)
        return stream.read(size + 8)


def chunk_hash(path, start, length):
    if (not isinstance(start, int) or not isinstance(length, int) or start < 4 or length <= 0
            or start + length > path.stat().st_size):
        raise ValueError('invalid bounded source chunk range')
    result = hashlib.sha256()
    with path.open('rb') as stream:
        stream.seek(start)
        remaining = length
        while remaining:
            block = stream.read(min(remaining, 1 << 20))
            if not block:
                raise ValueError('truncated selected column chunk')
            result.update(block)
            remaining -= len(block)
    return result.hexdigest()


def plan_groups(parquet, targets, max_groups, max_bytes, *, data_end):
    names = parquet.schema_arrow.names
    if not set([*COLUMNS, 'mono']).issubset(names):
        raise ValueError('source requires exact SMILES, mass and three allowed flags')
    if any(parquet.schema_arrow.field(c).type != pa.bool_() for c in COLUMNS[1:]):
        raise ValueError('allowed flags must be Boolean columns')
    masses = [(row['selected_row_id'], formula_mass(parse_formula(row['canonical_formula'])))
              for row in targets.iter_rows(named=True)]
    groups, offset = [], 0
    for index in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(index)
        stats = group.column(names.index('mono')).statistics
        # Tolerance only schedules reads; no mass assertion establishes membership.
        ids = [i for i, mass in masses if not stats or not stats.has_min_max
               or float(stats.min) - .001 <= mass <= float(stats.max) + .001]
        chunks = []
        for column in COLUMNS:
            item = group.column(names.index(column))
            starts = [p for p in (item.dictionary_page_offset, item.data_page_offset) if p is not None]
            length = item.total_compressed_size
            if (not starts or any(not isinstance(p, int) or p < 4 for p in starts)
                    or not isinstance(length, int) or length <= 0 or min(starts) + length > data_end):
                raise ValueError('invalid bounded source chunk metadata range')
            chunks.append({'column': column, 'offset': min(starts), 'length': item.total_compressed_size,
                           'uncompressed_bytes': item.total_uncompressed_size})
        groups.append({'row_group': index, 'physical_row_start': offset, 'rows': group.num_rows,
                       'mass_window_target_ids': ids, 'chunks': chunks,
                       'compressed_bytes': sum(c['length'] for c in chunks),
                       'uncompressed_bytes': sum(c['uncompressed_bytes'] for c in chunks)})
        offset += group.num_rows
    selected, used = [], 0
    for group in sorted(groups, key=lambda g: (-len(g['mass_window_target_ids']), g['compressed_bytes'], g['row_group'])):
        if (group['mass_window_target_ids'] and len(selected) < max_groups
                and used + group['compressed_bytes'] <= max_bytes):
            selected.append(group)
            used += group['compressed_bytes']
    return {'selected': selected, 'all_mass_window_groups': [g['row_group'] for g in groups if g['mass_window_target_ids']],
            'selected_compressed_bytes': used, 'source_rows': offset,
            'maximum_selected_group_uncompressed_bytes': max((g['uncompressed_bytes'] for g in selected), default=0)}


def recover(source: Path, targets_path: Path, out: Path, *, max_groups=5, max_bytes=MAX_BYTES,
            batch_size=65536, max_seconds=60) -> dict:
    source, targets_path, out = [p.resolve() for p in (source, targets_path, out)]
    stage = out.with_name(out.name + '.pending')
    if out.exists() or stage.exists():
        raise FileExistsError('preserve existing witness publication')
    if (not 1 <= max_groups <= 5 or not 1 <= max_bytes <= MAX_BYTES
            or not 1 <= batch_size <= 65536 or not 0 < max_seconds <= 120):
        raise ValueError('bounded row-group, byte, batch and time budgets required')
    before = {p: stamp(p) for p in (source, targets_path, *IMPLEMENTATIONS)}
    for p, content in IMPLEMENTATIONS.items():
        if sha(p.read_bytes()) != sha(content):
            raise ValueError('witness implementation changed since import')
    target_bytes = targets_path.read_bytes()
    targets = pl.read_parquet(io.BytesIO(target_bytes))
    required = ['selected_row_id', 'query_id', 'original_smiles', 'canonical_smiles', 'canonical_metric_key', 'canonical_formula']
    if not set(required).issubset(targets.columns) or not targets.height:
        raise ValueError('exact owner/spelling/formula targets required')
    if (not targets['selected_row_id'].dtype.is_integer() or targets['selected_row_id'].null_count()
            or targets['selected_row_id'].n_unique() != targets.height or (targets['selected_row_id'] < 0).any()):
        raise ValueError('unique nonnegative target row IDs required')
    for name in required[1:]:
        if targets[name].dtype != pl.String or targets[name].null_count() or (targets[name].str.len_chars() == 0).any():
            raise ValueError('exact nonempty target strings required')
    if not targets['query_id'].str.contains(r'^train:[0-9]+$').all():
        raise ValueError('training owner IDs required')
    original_footer = footer(source)
    parquet = pq.ParquetFile(source, pre_buffer=False)
    plan = plan_groups(parquet, targets, max_groups, max_bytes, data_end=before[source][2] - len(original_footer))
    # Source reads remain restricted to these four column chunks per selected group.
    for group in plan['selected']:
        for chunk in group['chunks']:
            chunk['sha256'] = chunk_hash(source, chunk['offset'], chunk['length'])
    wanted = set(targets['original_smiles']) | set(targets['canonical_smiles'])
    value_set = pa.array(sorted(wanted), type=pa.large_string())
    matches, consumed, batches, rows_read = [], [], 0, 0
    started = time.monotonic()
    stopped = False
    for group in plan['selected']:
        position = 0
        for batch in parquet.iter_batches(row_groups=[group['row_group']], columns=COLUMNS,
                                          batch_size=batch_size, use_threads=False):
            batches += 1
            rows_read += batch.num_rows
            mask = pc.is_in(batch.column(0), value_set=value_set)
            local_ids = pc.indices_nonzero(mask).to_pylist()
            selected = batch.filter(mask).to_pylist()
            for local, record in zip(local_ids, selected, strict=True):
                matches.append({**record, 'row_group': group['row_group'],
                                'physical_row_id': group['physical_row_start'] + position + local,
                                'allowed_by_flags': any(record[c] is True for c in COLUMNS[1:])})
            position += batch.num_rows
            if time.monotonic() - started > max_seconds:
                stopped = True
                break
        consumed.append({'row_group': group['row_group'], 'rows_read': position,
                         'complete_group': position == group['rows']})
        if stopped:
            break
        if position != group['rows']:
            raise ValueError('selected row-group row count differs from footer')
    # Recheck consumed source bytes, not a newly invented whole-database checksum.
    for group in plan['selected']:
        for chunk in group['chunks']:
            if chunk_hash(source, chunk['offset'], chunk['length']) != chunk['sha256']:
                raise ValueError('selected source column bytes changed')
    if footer(source) != original_footer or any(stamp(p) != value for p, value in before.items()):
        raise ValueError('source/targets/implementation changed during witness recovery')
    witnesses = []
    for target in targets.iter_rows(named=True):
        for match in matches:
            if match['smiles'] not in (target['original_smiles'], target['canonical_smiles']):
                continue
            witnesses.append({**target, **match,
                'match_role': 'EXACT_CANONICAL' if match['smiles'] == target['canonical_smiles'] else 'EXACT_ORIGINAL',
                'canonical_membership_witness': match['allowed_by_flags'] and match['smiles'] == target['canonical_smiles'],
                'trainable': False})
    canonical_ids = {w['selected_row_id'] for w in witnesses if w['canonical_membership_witness']}
    raw_ids = {w['selected_row_id'] for w in witnesses if w['allowed_by_flags']}
    window_ids = {i for g in plan['selected'] for i in g['mass_window_target_ids']}
    readiness = targets.with_columns(
        pl.col('selected_row_id').is_in(sorted(canonical_ids)).alias('exact_canonical_allowed_witness'),
        pl.col('selected_row_id').is_in(sorted(raw_ids)).alias('exact_original_or_canonical_allowed_witness'),
        pl.col('selected_row_id').is_in(sorted(window_ids)).alias('mass_window_scheduled'),
        pl.lit(False).alias('trainable'))
    stage.mkdir(parents=True)
    (stage / 'retained-source').mkdir()
    source_registry = []
    for index, (p, content) in enumerate(IMPLEMENTATIONS.items()):
        retained = stage / 'retained-source' / f'{index}-{p.name}'
        retained.write_bytes(content)
        source_registry.append({'original': str(p), 'retained': str(out / retained.relative_to(stage)), 'sha256': sha(content)})
    (stage / 'source-footer.bin').write_bytes(original_footer)
    (stage / 'targets.parquet').write_bytes(target_bytes)
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

    write_json(stage / 'witness_rows.json', witnesses)
    readiness.write_parquet(stage / 'readiness.parquet')
    outputs = {p.name: sha(p.read_bytes()) for p in stage.iterdir() if p.is_file()}
    report = {'schema': 'bounded-allowed-row-witness-v1', 'status': 'PARTIAL_NONTRAINABLE', 'trainable': False,
              'source': str(source), 'source_stamp': before[source], 'whole_source_hash_verified': False,
              'targets_input': {'path': str(targets_path), 'sha256': sha(target_bytes)},
              'source_footer_sha256': sha(original_footer), 'plan': plan, 'consumed': consumed,
              'rows_streamed': rows_read, 'batches_streamed': batches, 'batch_size_limit': batch_size,
              'stream_seconds': time.monotonic() - started, 'time_budget_exhausted': stopped,
              'witness_rows': len(witnesses), 'target_rows': targets.height,
              'exact_canonical_allowed_target_rows': len(canonical_ids), 'any_exact_allowed_target_rows': len(raw_ids),
              'retained_implementation': source_registry, 'outputs': outputs,
              'limitations': ['Mass/formula conventions schedule reads only and cannot prove absence.',
                              'Unread and unmatched structures remain unresolved; no absence certificates.',
                              'Original-spelling hits do not independently prove canonical-spelling membership.',
                              'Canonical formula/truth/exclusion/dedup, missing states and owner/acquisition scores remain separate.'],
              'no_models_normalization_jobs_or_training': True}
    write_json(stage / 'manifest.json', report)
    for p in stage.rglob('*'):
        if p.is_file():
            with p.open('rb') as stream:
                os.fsync(stream.fileno())
    if any(stamp(p) != value for p, value in before.items()):
        raise ValueError('source/targets/implementation changed before publication')
    os.rename(stage, out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'targets', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = recover(args.source, args.targets, args.out)
    print(json.dumps({k: result[k] for k in ('status', 'rows_streamed', 'exact_canonical_allowed_target_rows', 'any_exact_allowed_target_rows')}))


if __name__ == '__main__':
    main()
