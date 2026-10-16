"""Finite CPU-only observed-spelling extraction and chemistry validation.

Run discovery once into a NEW output, then resumable validation (240 s/stage).
This emits no adapter pruning or generator cap-cleanliness claim. A prospective
max pass must first reproduce the historical masks with original spellings.
"""
from __future__ import annotations

# ruff: noqa: E402
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[name] = '1'

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rdkit import rdBase

import casmi.chem as chemistry
import casmi.denovo.alignment_spelling as spelling
from casmi.denovo.alignment_selection import (
    file_digest,
    load_contract,
    verify_source_registry,
    verify_sources,
)
from casmi.denovo.alignment_spelling import verified_raw_occurrences

PACKET = Path('data/tmp/intellectual_execution_20261012/measured_alignment_v1')
BENCH = Path('data/tmp/v13/execution_root_v4/bench')
CONDITIONS = Path('data/tmp/v13/execution_root_v4/conditions')
CORPUS = Path('data/denovo/corpus')
KEYS = Path('data/tmp/v13/execution_root_v4/arrays/keys.npy')
PROHIBITED = ('nist', 'npatlas', 'npass', 'hmdb')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def discover(args):
    started = time.monotonic()
    source_digest = file_digest(Path(__file__))
    helper_digest = file_digest(Path(spelling.__file__))
    root, out = args.root.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError('discovery requires a new output directory')
    contract = load_contract(args.selection, expected_sha256=args.selection_sha256, source_root=root)
    registry = verify_source_registry(args.registry, expected_sha256=args.registry_sha256, source_root=root)
    prep = json.loads((root / PACKET / 'prepared/manifest.json').read_text())
    bindings = {str(Path(k).relative_to(root)): v for k, v in prep['inputs'].items() if Path(k).is_relative_to(root)}
    required = [PACKET / 'prepared/structures.parquet', Path('data/corpus/structures.parquet'),
                Path('data/corpus/spectra_store/meta.parquet'), Path('data/raw/competition/train.parquet'),
                CORPUS / 'corpus.parquet', KEYS, BENCH / 'manifest.json']
    bindings.update({str(Path(k).relative_to(root)): v for k, v in prep['outputs'].items()})
    used = {str(p): bindings[str(p)] for p in required}
    verify_sources(root, used)
    # Bind frozen caps and original historical masks independently of the code.
    bm = json.loads((root / BENCH / 'manifest.json').read_text())
    original = {str(BENCH / name): digest for name, digest in bm['outputs'].items()}
    verify_sources(root, original)
    used.update(original)
    old = [PACKET / 'audit/b1_cap_hit.npy', PACKET / 'audit/max_sim_to_validation900.npy']
    for p in old:
        expected = contract.document['source_files'][str(p)]
        verify_sources(root, {str(p): expected})
        used[str(p)] = expected
    frozen_chem = root / PACKET / 'src/casmi/chem.py'
    if file_digest(Path(chemistry.__file__)) != file_digest(frozen_chem):
        raise ValueError('runtime chemistry differs from frozen preparation chemistry')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('RDKit version differs from project pinned chemistry')
    s = pl.read_parquet(root / PACKET / 'prepared/structures.parquet')
    b = pl.read_parquet(root / BENCH / 'b1.parquet')
    v = pl.read_parquet(root / CONDITIONS / 'validation.parquet')
    relevant = set(s['metric_key']) | {r['metric_key'] for r in contract.gate + contract.calibration} | set(b['metric_key'])
    records = []
    def add(table, name, key_column):
        records.append(table.select(pl.col(key_column).alias('metric_key'), 'smiles',
                                    pl.col('source_row').cast(pl.UInt64)).with_columns(source=pl.lit(name)))
    add(s.with_row_index('source_row'), str(PACKET / 'prepared/structures.parquet'), 'metric_key')
    add(b.with_row_index('source_row'), str(BENCH / 'b1.parquet'), 'metric_key')
    add(v.with_row_index('source_row'), str(CONDITIONS / 'validation.parquet'), 'key')
    measured = pl.read_parquet(root / 'data/corpus/structures.parquet')
    add(measured.with_row_index('source_row').filter(pl.col('key').is_in(relevant)), 'data/corpus/structures.parquet', 'key')
    keys = np.load(root / KEYS, mmap_mode='r')
    if keys.ndim != 1 or keys.dtype.kind != 'S':
        raise ValueError('historical corpus key representation differs')
    selected = []
    for start in range(0, len(keys), 262144):
        block = keys[start:start + 262144]
        ids = np.flatnonzero(np.isin(block, np.asarray(sorted(relevant), dtype=keys.dtype))) + start
        selected.extend(ids.tolist())
    # Read only selected row strings from bounded Arrow record batches.
    corpus_rows = pq.ParquetFile(root / CORPUS / 'corpus.parquet')
    if corpus_rows.metadata.num_rows != len(keys):
        raise ValueError('corpus key row alignment differs')
    pieces = []
    selected = np.asarray(selected, dtype=np.int64)
    offset = 0
    for batch in corpus_rows.iter_batches(batch_size=65536, columns=['smiles'], use_threads=False):
        left, right = np.searchsorted(selected, [offset, offset + len(batch)])
        ids = selected[left:right]
        if len(ids):
            chunk = pl.from_arrow(batch.take((ids - offset).tolist()))
            pieces.append(chunk.with_columns(source_row=pl.Series(ids, dtype=pl.UInt64),
                metric_key=pl.Series([bytes(keys[i]).decode() for i in ids])))
        offset += len(batch)
    chosen = pl.concat(pieces)
    add(chosen, str(CORPUS / 'corpus.parquet'), 'metric_key')
    # Check actual raw row/library/structure lineage before extracting spellings.
    meta = pl.read_parquet(root / 'data/corpus/spectra_store/meta.parquet', columns=['spec_id', 'mol_id', 'lib'])
    raw = pl.read_parquet(root / 'data/raw/competition/train.parquet',
                         columns=['ingest_lib', 'inchikey14', 'normalized_smiles']).with_row_index('spec_id')
    raw_relevant = verified_raw_occurrences(meta, raw, measured, relevant)
    add(raw_relevant, 'data/raw/competition/train.parquet', 'metric_key')
    occurrences = pl.concat(records).group_by(['metric_key', 'smiles', 'source']).agg(
        pl.col('source_row').sort().alias('source_rows')).sort(['metric_key', 'smiles', 'source'])
    if occurrences['smiles'].null_count():
        raise ValueError('missing observed spelling')
    variants = occurrences.select('metric_key', 'smiles').unique().sort(['metric_key', 'smiles']).with_row_index('variant_id')
    if variants.group_by('smiles').len()['len'].max() != 1:
        raise ValueError('one observed spelling assigned conflicting identities')
    occurrences = occurrences.join(variants, on=['metric_key', 'smiles'], validate='m:1').sort(['variant_id', 'source'])
    # Verify read inputs again before publishing a bound extraction receipt.
    verify_sources(root, used)
    load_contract(args.selection, expected_sha256=args.selection_sha256, source_root=root)
    verify_source_registry(args.registry, expected_sha256=args.registry_sha256, source_root=root)
    if (file_digest(Path(__file__)) != source_digest or file_digest(Path(spelling.__file__)) != helper_digest or
            file_digest(Path(chemistry.__file__)) != file_digest(frozen_chem)):
        raise ValueError('executing source changed during extraction')
    out.mkdir(parents=True)
    occurrences.write_parquet(out / 'occurrences.parquet')
    variants.write_parquet(out / 'variants.parquet')
    report = dict(status='discovered_not_chemistry_validated', scope='declared observed dependency spellings; not exhaustive tautomer closure',
        raw_scope='all lineage-verified permitted metadata acquisitions of relevant identities, not only prepared eligible acquisitions',
        corpus_index_limitation='relevance conditional on historical source-bound keys.npy; selected spellings will be rekeyed, not all8.38m rows',
        intended_rule='prospective max over both candidate/reference observed spellings; each original B1 cap retained, >= excludes; validation >=0.7',
        prerequisite='reproduce original single-spelling masks before any strengthened max result; no historical decoder repair',
        counts=dict(relevant_identities=len(relevant), variants=len(variants), occurrences=len(occurrences),
                    corpus_selected_rows=len(selected), raw_lineage_rows=len(meta), raw_relevant_rows=len(raw_relevant),
                    source_counts=occurrences.group_by('source').agg(pl.len().alias('variant_source_pairs'),
                        pl.col('source_rows').list.len().sum().alias('original_rows')).to_dicts()),
        chemistry=dict(rdkit=rdBase.rdkitVersion, chem_sha256=file_digest(frozen_chem), radius=2, bits=2048,
                       grouping='metric_key only; fingerprint each original observed spelling without tautomer canonicalization'),
        source_registry=registry, selection_sha256=args.selection_sha256, inputs_sha256=used,
        outputs_sha256={p.name: file_digest(p) for p in out.glob('*.parquet')},
        script_sha256=source_digest, helper_sha256=helper_digest, inputs_reverified_after_extraction=True, cached_fingerprints_reused=False, elapsed_seconds=time.monotonic() - started, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(out / 'discovery.json', report)
    print(json.dumps(report, indent=2))


def validate_shard(path, proof, expected, report):
    """Validate a durable shard against the exact source-universe slice."""
    if (type(proof['count']) is not int or proof['count'] != len(expected) or
            proof['sha256'] != file_digest(path) or
            proof['variants_sha256'] != report['outputs_sha256']['variants.parquet'] or
            proof['chemistry'] != report['chemistry'] or proof['start'] != int(expected['variant_id'][0])):
        raise ValueError('validation shard binding/count differs')
    shard = pl.read_parquet(path)
    if (shard.columns != [*expected.columns, 'fingerprint'] or
            not shard.select(expected.columns).equals(expected) or
            shard.schema['fingerprint'] != pl.List(pl.UInt64) or
            shard['fingerprint'].null_count() or
            not (shard['fingerprint'].list.len() == 32).all()):
        raise ValueError('validation shard rows/fingerprint shape differ')
    fp = np.asarray(shard['fingerprint'].to_list(), dtype=np.uint64)
    if not np.any(fp, axis=1).all():
        raise ValueError('validation shard has zero fingerprint')


def validate(args):
    started = time.monotonic()
    out = args.output.resolve()
    if file_digest(out / 'discovery.json') != args.discovery_sha256:
        raise ValueError('discovery receipt digest differs')
    report = json.loads((out / 'discovery.json').read_text())
    verify_sources(out, report['outputs_sha256'])
    if report['chemistry'] != dict(rdkit=rdBase.rdkitVersion, chem_sha256=file_digest(Path(chemistry.__file__)),
            radius=2, bits=2048, grouping='metric_key only; fingerprint each original observed spelling without tautomer canonicalization'):
        raise ValueError('validation chemistry differs')
    variants = pl.read_parquet(out / 'variants.parquet')
    folder = out / 'validated'
    folder.mkdir(exist_ok=True)
    previous_path = out / 'validation.json'
    previous_digest = getattr(args, 'previous_validation_sha256', None)
    if previous_path.exists():
        if not previous_digest or file_digest(previous_path) != previous_digest:
            raise ValueError('independently bound prior validation receipt required')
        prior = json.loads(previous_path.read_text())
        if prior['discovery_sha256'] != args.discovery_sha256:
            raise ValueError('prior validation discovery binding differs')
        if {p.name for p in folder.iterdir()} != set(prior['shards_sha256']):
            raise ValueError('prior validation shard set differs')
        verify_sources(folder, prior['shards_sha256'])
    elif previous_digest is not None or any(folder.iterdir()):
        raise ValueError('unbound prior validation shards')
    expected_files = {f'{start:09d}{suffix}' for start in range(0, len(variants), 512) for suffix in ('.json', '.parquet')}
    if any(p.name not in expected_files for p in folder.iterdir()):
        raise ValueError('unexpected validation shard files')
    n = 0
    for start in range(0, len(variants), 512):
        path = folder / f'{start:09d}.parquet'
        receipt = path.with_suffix('.json')
        block = variants.slice(start, 512)
        if path.exists() or receipt.exists():
            if not path.exists() or not receipt.exists():
                raise ValueError('incomplete validation shard; preserve and inspect')
            proof = json.loads(receipt.read_text())
            validate_shard(path, proof, block, report)
            n += len(block)
            continue
        actual = [chemistry.metric_key(s) for s in block['smiles']]
        if actual != block['metric_key'].to_list():
            mismatches = [int(block['variant_id'][i]) for i, k in enumerate(actual) if k != block['metric_key'][i]]
            write_json(out / 'ambiguity.json', dict(status='stopped_metric_identity_disagreement', variant_ids=mismatches))
            raise ValueError('observed spelling disagrees with assigned metric identity; audit stopped')
        fp = chemistry.morgan_fingerprints(block['smiles'].to_list(), workers=1)
        if not np.any(fp, axis=1).all():
            raise ValueError('zero observed-spelling fingerprint; audit stopped')
        block = block.with_columns(fingerprint=pl.Series(fp.tolist(), dtype=pl.List(pl.UInt64)))
        block.write_parquet(path)
        proof = dict(sha256=file_digest(path), variants_sha256=report['outputs_sha256']['variants.parquet'],
                                chemistry=report['chemistry'], start=start, count=len(block))
        validate_shard(path, proof, variants.slice(start, 512), report)
        write_json(receipt, proof)
        n += len(block)
        if time.monotonic() - started >= 240:
            break
    status = 'all_declared_spellings_validated' if n == len(variants) else 'bounded_validation_incomplete'
    result = dict(status=status, validated_variants=n, total_variants=len(variants), elapsed_seconds=time.monotonic() - started,
                  next='reproduce historical single-spelling masks, then prospective max-over-both pass; neither has run',
                  script_sha256=file_digest(Path(__file__)))
    verify_sources(out, report['outputs_sha256'])
    if file_digest(out / 'discovery.json') != args.discovery_sha256:
        raise ValueError('discovery changed during validation')
    result['discovery_sha256'] = args.discovery_sha256
    result['shards_sha256'] = {p.name: file_digest(p) for p in sorted(folder.iterdir())}
    result['previous_validation_sha256'] = previous_digest
    if previous_path.exists():
        history = out / 'validation_history'
        history.mkdir(exist_ok=True)
        old = previous_path.read_bytes()
        if file_digest(previous_path) != previous_digest:
            raise ValueError('prior validation changed during stage')
        archived = history / f'{previous_digest}.json'
        if archived.exists() and archived.read_bytes() != old:
            raise ValueError('prior validation archive changed')
        archived.write_bytes(old)
    write_json(out / 'validation.json', result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['discover', 'validate'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--discovery-sha256')
    p.add_argument('--previous-validation-sha256')
    p.add_argument('--selection', type=Path)
    p.add_argument('--selection-sha256')
    p.add_argument('--registry', type=Path)
    p.add_argument('--registry-sha256')
    args = p.parse_args()
    if args.stage == 'discover' and any(getattr(args, n) is None for n in ['selection', 'selection_sha256', 'registry', 'registry_sha256']):
        p.error('discovery requires independently bound selection and registry paths/digests')
    if args.stage == 'validate' and args.discovery_sha256 is None:
        p.error('validation requires independently bound discovery receipt digest')
    (discover if args.stage == 'discover' else validate)(args)


if __name__ == '__main__':
    main()
