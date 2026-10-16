"""Prepare a NEW CPU normalization cache from explicit rival requests.

This resolves spelling/metric requests only. It supplies no allowed-source,
negative-validity, neural-state, scoring or training certificate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import polars as pl

from casmi.action_evidence import normalization
from casmi.action_evidence.chemistry import canonical_molecule
from casmi.chem import metric_key

SOURCE = Path(__file__).resolve()
IMPLEMENTATIONS = {Path(path).resolve(): Path(path).read_bytes() for path in
                   (SOURCE, normalization.__file__, canonical_molecule.__code__.co_filename,
                    metric_key.__code__.co_filename)}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def stamp(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _write(path, data):
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _semantic(frame):
    value = hashlib.sha256()
    value.update(json.dumps(frame.columns, separators=(',', ':')).encode() + b'\n')
    for row in frame.iter_rows():
        value.update(json.dumps(row, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode() + b'\n')
    return value.hexdigest()


def _guard(cache, out, protected):
    for path in (cache, out):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError('normalization cache/output must be new or empty')
        for source in protected:
            if path == source or path.is_relative_to(source) or source.is_relative_to(path):
                raise ValueError('new destination overlaps a readonly source directory')
    if cache == out or cache.is_relative_to(out) or out.is_relative_to(cache):
        raise ValueError('normalization cache and receipt output must be separate directories')


def prepare(manifest_path: Path, requests_path: Path, cache: Path, out: Path,
            workers: int = 4, pricing_limit: int | None = None) -> dict:
    """Consume requests, retain immutable sources and normalize into a NEW cache."""
    started = time.monotonic()
    manifest_path, requests_path, cache, out = [p.resolve() for p in (manifest_path, requests_path, cache, out)]
    if not 1 <= workers <= 4 or (pricing_limit is not None and pricing_limit < 1):
        raise ValueError('one to four workers and a positive optional pricing limit required')
    # Capture the bytes being interpreted before opening any destination.
    before = {path: stamp(path) for path in (manifest_path, requests_path, *IMPLEMENTATIONS)}
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get('schema') != 'action-rival-expansion-input-v1'
            or manifest.get('status') != 'NONREADY_REQUEST_PACKET' or manifest.get('trainable') is not False):
        raise ValueError('expected an explicitly nontrainable rival expansion request manifest')
    source_database = Path(manifest['normalization']['database']).resolve()
    before[source_database] = stamp(source_database)
    _guard(cache, out, [manifest_path.parent, source_database.parent])
    expected = manifest['outputs']['normalization_requests.parquet']
    if requests_path != manifest_path.parent / 'normalization_requests.parquet':
        raise ValueError('requests must match the manifest normalization-request role')
    if digest(requests_path) != expected['sha256']:
        raise ValueError('normalization request bytes changed')
    requests = pl.read_parquet(requests_path)
    required = {'selected_row_id', 'query_id', 'original_smiles', 'request'}
    if not required.issubset(requests.columns) or requests.columns != expected['columns'] or requests.height != expected['rows']:
        raise ValueError('normalization request schema/count differs')
    if _semantic(requests) != expected['semantic_sha256']:
        raise ValueError('normalization request semantic digest differs')
    if requests['original_smiles'].dtype != pl.String or requests['original_smiles'].null_count():
        raise ValueError('normalization requests require exact nonnull original strings')
    ids = requests['selected_row_id']
    if not ids.dtype.is_integer() or ids.null_count() or ids.n_unique() != requests.height or (ids < 0).any():
        raise ValueError('normalization request row IDs must be nonnegative unique nonnull integers')
    qids = requests['query_id']
    if qids.dtype != pl.String or qids.null_count() or not qids.str.contains(r'^train:[0-9]+$').all():
        raise ValueError('normalization query IDs must be nonnull train:<integer> strings')
    if requests['request'].dtype != pl.String or requests.filter(
            (pl.col('request') != 'CPU_NORMALIZATION_IN_NEW_CACHE_ONLY').fill_null(True)).height:
        raise ValueError('unexpected request dependency role')
    for path, content in IMPLEMENTATIONS.items():
        if digest(path) != hashlib.sha256(content).hexdigest():
            raise ValueError('normalization implementation changed since import')
    all_smiles = sorted(set(requests['original_smiles']))
    if not all_smiles:
        raise ValueError('no normalization requests')
    selected = all_smiles
    if pricing_limit is not None:
        selected = sorted(all_smiles, key=lambda s: hashlib.sha256(('rival-normalization-pricing-v1:' + s).encode()).hexdigest())[:pricing_limit]
    selected = sorted(selected)
    selected_requests = requests.filter(pl.col('original_smiles').is_in(selected))
    out.mkdir(parents=True, exist_ok=True)
    retained = out / 'retained-source'
    retained.mkdir()
    registry = []
    for index, (source, content) in enumerate(IMPLEMENTATIONS.items()):
        target = retained / f'{index}-{source.name}'
        _write(target, content)
        registry.append({'original_path': str(source), 'retained_path': str(target),
                         'sha256': hashlib.sha256(content).hexdigest()})
    _write(out / 'request-manifest.json', manifest_bytes)
    # Request snapshots live at stable final receipt paths, so the normalization
    # cache's own source bindings remain valid after completion publication.
    selected_requests.write_parquet(out / 'selected_requests.parquet')
    with (out / 'selected_requests.parquet').open('rb') as stream:
        os.fsync(stream.fileno())
    sources = {str(out / 'request-manifest.json'): digest(out / 'request-manifest.json'),
               str(out / 'selected_requests.parquet'): digest(out / 'selected_requests.parquet')}
    sources.update({entry['retained_path']: entry['sha256'] for entry in registry})
    normalization_started = time.monotonic()
    recovery = {'schema': 'rival-normalization-explicit-api-recovery-v1',
        'method': 'casmi.action_evidence.normalization.normalize_many',
        'arguments': {'smiles': selected, 'cache_dir': str(cache), 'workers': workers, 'source_bindings': sources},
        'implementation_sha256': {str(path): hashlib.sha256(content).hexdigest() for path, content in IMPLEMENTATIONS.items()},
        'scope': 'Only resume this NEW cache after verifying exact retained source bindings and matching implementations; preserve original caches.',
        'completion_scope': 'API recovery completes the chemistry cache only; it does not issue this wrapper completion receipt or a trainable candidate certificate.'}
    _write(out / 'api-recovery.json', (json.dumps(recovery, indent=2, sort_keys=True) + '\n').encode())
    result = normalization.normalize_many(selected, cache, workers=workers, source_bindings=sources)
    normalization_seconds = time.monotonic() - normalization_started
    if set(result) != set(selected):
        raise ValueError('normalization result does not cover the selected exact spellings')
    records = pl.DataFrame([{'original_smiles': s,
        'normalized_canonical_smiles': result[s]['canonical_smiles'],
        'normalized_metric_key': result[s]['metric_key'], 'normalized_formula': result[s]['formula']}
        for s in selected], schema_overrides={'original_smiles': pl.String, 'normalized_canonical_smiles': pl.String,
                                              'normalized_metric_key': pl.String, 'normalized_formula': pl.String})
    joined = selected_requests.join(records, on='original_smiles', how='left', maintain_order='left')
    joined = joined.with_columns(pl.lit(False).alias('trainable'),
                                 pl.lit('UNVERIFIED_ALLOWED_DB_FLAGS').alias('allowed_source_status'))
    outputs = {}
    for name, frame in [('normalized_unique.parquet', records), ('normalized_request_rows.parquet', joined)]:
        frame.write_parquet(out / name)
        with (out / name).open('rb') as stream:
            os.fsync(stream.fileno())
        outputs[name] = {'sha256': digest(out / name), 'rows': frame.height, 'columns': frame.columns}
    if any(stamp(path) != value for path, value in before.items()):
        raise ValueError('request/source/readonly database changed during normalization')
    if digest(manifest_path) != hashlib.sha256(manifest_bytes).hexdigest() or digest(requests_path) != expected['sha256']:
        raise ValueError('request input bytes changed during normalization')
    if any(digest(path) != hashlib.sha256(content).hexdigest() for path, content in IMPLEMENTATIONS.items()):
        raise ValueError('normalization producer implementation changed during processing')
    if any(digest(Path(path)) != expected_digest for path, expected_digest in sources.items()):
        raise ValueError('retained normalization source changed after processing')
    cache_manifest_path = cache / 'manifest.json'
    cache_manifest = json.loads(cache_manifest_path.read_text())
    if cache_manifest['status'] != 'complete' or cache_manifest['request_sha256'] != normalization._json_hash(selected):
        raise ValueError('new normalization cache did not complete the selected spellings')
    complete = {'schema': 'rival-request-normalization-v1',
        'status': 'PRICING_ONLY_NONTRAINABLE' if pricing_limit is not None else 'NORMALIZED_REQUESTS_NONTRAINABLE',
        'trainable': False, 'partial': len(selected) < len(all_smiles), 'pricing_only': pricing_limit is not None,
        'selection': 'deterministic SHA256 order of exact original strings' if pricing_limit is not None else 'all requested unique original spellings',
        'requested_unique': len(all_smiles), 'normalized_unique': len(selected), 'requested_rows': requests.height,
        'normalized_rows': selected_requests.height, 'workers': workers,
        'timing_seconds': {'normalization_including_worker_startup': normalization_seconds,
                           'whole_preparation_before_completion': time.monotonic() - started},
        'input_manifest': {'path': str(manifest_path), 'sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                           'retained_path': str(out / 'request-manifest.json')},
        'requests': {'path': str(requests_path), 'sha256': expected['sha256'], 'semantic_sha256': expected['semantic_sha256']},
        'readonly_parent_database': {'path': str(source_database), 'unchanged_stat_before_after': list(before[source_database]),
                                     'never_opened_for_write': True},
        'cache': {'path': str(cache), 'manifest_sha256': digest(cache_manifest_path),
                  'binding_sha256': cache_manifest['binding_sha256'], 'request_sha256': cache_manifest['request_sha256']},
        'retained_implementation_sources': registry, 'outputs': outputs,
        'remaining_dependencies': ['allowed PubChem/COCONUT/LOTUS source membership', 'canonical formula/owner-truth/global exclusion and duplicate checks',
            'missing frozen neural states and exact per-acquisition baseline scores', 'final source-bound candidate view and independent review'],
        'execution_policy': 'fresh destinations only; interrupted payloads retained for explicit source-bound API recovery',
        'api_recovery': {'path': str(out / 'api-recovery.json'), 'sha256': digest(out / 'api-recovery.json')},
        'no_models_jobs_or_training': True}
    pending = out / 'manifest.pending.json'
    _write(pending, (json.dumps(complete, indent=2, sort_keys=True) + '\n').encode())
    os.rename(pending, out / 'manifest.json')
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'requests', 'cache', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 5))
    parser.add_argument('--pricing-limit', type=int, help='CPU pricing only: deterministic unique-string subset; never trainable')
    args = parser.parse_args()
    result = prepare(args.manifest, args.requests, args.cache, args.out, args.workers, args.pricing_limit)
    print(json.dumps({key: result[key] for key in ('status', 'partial', 'normalized_unique', 'normalized_rows')}, indent=2))


if __name__ == '__main__':
    main()
