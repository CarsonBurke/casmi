"""Audit observed excluded spellings through the frozen action normalizer.

Run through the shared CPU queue with PYTHONPATH pointing to --source-root/src.
This audits original and canonical spellings of the declared exclusions; it does
not enumerate every possible equivalent molecular spelling or global alias.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.action_evidence import normalization
from casmi.action_evidence.data import write_json
from casmi.queries import read_queries


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assess(queries: pl.DataFrame, candidates: pl.DataFrame, originals: dict[str, str],
           normalized: dict[str, dict], declared: set[str]) -> dict:
    """Pure audit accounting; retain failures rather than silently dropping them."""
    if set(normalized) != set(originals):
        raise ValueError('normalization coverage differs from excluded spellings')
    rows = [{'original': s, 'original_key': key, **normalized[s]}
            for s, key in sorted(originals.items())]
    unresolved = [r['original'] for r in rows if not r['metric_key'] or not r['formula']]
    changed = [r for r in rows if r['metric_key'] != r['original_key']]
    union = declared | {r['metric_key'] for r in rows if r['metric_key']}
    train = queries.filter(pl.col('split') == 'train')
    rivals = candidates.filter(pl.col('query_id').str.starts_with('train:'))
    unknown = rivals.join(train.select('query_id'), on='query_id', how='anti')
    truth_overlap = train.filter(pl.col('truth_key').is_in(sorted(union)))
    candidate_overlap = rivals.filter(pl.col('metric_key').is_in(sorted(union)))
    positives = rivals.filter(pl.col('origin') == 'supervised_training_positive')
    joined = positives.join(train.select('query_id', 'truth_key'), on='query_id', how='left')
    mismatches = joined.filter(pl.col('metric_key').is_null() | pl.col('truth_key').is_null()
                               | (pl.col('metric_key') != pl.col('truth_key')))
    missing = train.join(positives.select('query_id').unique(), on='query_id', how='anti')
    null_candidates = rivals['metric_key'].null_count()
    failed = bool(unresolved or unknown.height or truth_overlap.height or candidate_overlap.height
                  or mismatches.height or missing.height or null_candidates
                  or train['truth_key'].null_count()
                  or train['truth_key'].n_unique() != train.height
                  or positives.height != train.height
                  or positives['metric_key'].n_unique() != train.height)
    return {
        'status': 'FAIL' if failed else 'PASS',
        'scope': 'observed declared excluded original and canonical spellings only; '
                 'not exhaustive global alias enumeration',
        'excluded_original_spellings': len(rows), 'declared_excluded_keys': len(declared),
        'normalized_excluded_unique_keys': len({r['metric_key'] for r in rows if r['metric_key']}),
        'union_excluded_keys': len(union), 'changed_key_rows': changed,
        'unresolved_originals': unresolved, 'training_queries': train.height,
        'training_unique_truth_keys': train['truth_key'].n_unique(),
        'training_positive_rows': positives.height,
        'unknown_training_candidate_queries': sorted(set(unknown['query_id'])),
        'training_unique_positive_keys': positives['metric_key'].n_unique(),
        'training_null_candidate_keys': null_candidates,
        'missing_supervised_positive_queries': missing['query_id'].to_list(),
        'positive_truth_mismatches': mismatches.to_dicts(),
        'truth_exclusion_overlaps': truth_overlap.select('query_id', 'truth_key').to_dicts(),
        'candidate_exclusion_overlaps': candidate_overlap.to_dicts(),
        'normalized_exclusions': rows,
        'union_excluded_keys_sha256': hashlib.sha256(json.dumps(
            sorted(union), separators=(',', ':')).encode()).hexdigest(),
    }


def audit(root: Path, source_root: Path, packet: Path, cache: Path, out: Path,
          workers: int = 4) -> dict:
    root, source_root, packet, cache, out = [p.resolve() for p in
                                           (root, source_root, packet, cache, out)]
    if (out.exists() or cache == packet or cache.parent != packet.parent
            or any(out.is_relative_to(p) for p in (cache, packet, source_root))):
        raise ValueError('new report and separate sibling normalization cache required')
    if not Path(normalization.__file__).resolve().is_relative_to(source_root / 'src'):
        raise ValueError('executing normalizer does not belong to --source-root/src')
    manifest_path = packet / 'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    structures_path = root / 'data/corpus/structures.parquet'
    meta_path = root / 'data/corpus/spectra_store/meta.parquet'
    split = root / 'data/splits'
    inputs = [manifest_path, structures_path, meta_path, split / 'queries.parquet',
              split / 'train_excluded_mols.npy', split / 'val_spectra.npy']
    inputs.extend(packet / name for name in manifest['outputs'])
    inputs.extend((source_root / 'src/casmi/action_evidence').glob('*.py'))
    inputs.extend([source_root / 'src/casmi/chem.py', source_root / 'src/casmi/queries.py',
                   Path(__file__).resolve()])
    sources = {str(p): digest(p) for p in inputs}
    if sources[str(manifest_path)] != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError('population manifest changed while loading')
    for path in (structures_path, meta_path, split / 'queries.parquet',
                 split / 'train_excluded_mols.npy', split / 'val_spectra.npy'):
        if manifest['sources'].get(str(path)) != sources[str(path)]:
            raise ValueError('population source differs: ' + str(path))
    for name, expected in manifest['outputs'].items():
        if sources[str(packet / name)] != expected:
            raise ValueError('population output differs: ' + name)
    structures = pl.read_parquet(structures_path)
    keys, bindings = normalization.load_corpus_keys(root, structures)
    sources.update(bindings)
    meta = pl.read_parquet(meta_path, columns=['mol_id'])
    heldout = read_queries(split / 'queries.parquet')
    val = np.load(split / 'val_spectra.npy')
    if val.ndim != 1 or ((val < 0) | (val >= meta.height)).any():
        raise ValueError('invalid positional validation spectrum indices')
    excluded_ids = (set(heldout['mol_id']) | set(meta[val.tolist()]['mol_id'])
                    | set(np.load(split / 'train_excluded_mols.npy').tolist()))
    excluded = structures.filter(pl.col('mol_id').is_in(excluded_ids))
    spellings = sorted(set(excluded['smiles']) | set(heldout['smiles']))
    if any(not keys.get(s) for s in spellings):
        raise ValueError('excluded original spelling lacks audited metric identity')
    originals = {s: keys[s] for s in spellings}
    declared = set(manifest['excluded_metric_keys'])
    if declared != set(originals.values()) | set(heldout['key']):
        raise ValueError('reconstructed original exclusions differ from population')
    normalized = normalization.normalize_many(spellings, cache, workers,
                                              audited_keys=keys, source_bindings=bindings)
    report = assess(pl.read_parquet(packet / 'queries.parquet'),
                    pl.read_parquet(packet / 'candidates.parquet'), originals, normalized, declared)
    for name in ('manifest.json', 'records.sqlite'):
        path = cache / name
        sources[str(path)] = digest(path)
    report.update(schema='action-exclusion-audit-v1', population_manifest=str(manifest_path),
                  population_manifest_sha256=sources[str(manifest_path)],
                  normalization_cache=str(cache), sources=sources)
    if any(digest(Path(path)) != expected for path, expected in sources.items()):
        raise ValueError('audit source changed before publication')
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'source-root', 'packet', 'cache', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    report = audit(args.root, args.source_root, args.packet, args.cache, args.out, args.workers)
    print(json.dumps({key: report[key] for key in ('status', 'excluded_original_spellings',
          'normalized_excluded_unique_keys', 'training_queries', 'scope')}, indent=2))
    raise SystemExit(0 if report['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
