"""Price and publish the WFSR/Tübingen key, direct Morgan and physical copy guard."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.holdout import nearest_of
from casmi.aligned.pack import ROLE_TRAIN
from casmi.cache import CACHE, FingerprintCache, locked
from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, _morgan_bits_chunk, pack_morgan
from casmi.data.held_panels import SERIES, exclusion

HISTORICAL = 'wfsr-tuebingen-v1'
HISTORICAL_SHA256 = '6ee10b0f011f3b5204094d83b007ab9ce6bbb370dbe4e6d65b2e4c80b1d8ba90'
GUARD = 'wfsr-tuebingen-v2'
CORPUS_META = 'corpus/spectra_store/meta.parquet'
CORPUS_STRUCTURES = 'corpus/structures.parquet'
LIBRARY_META = 'library/spectra_store/meta.parquet'
LIBRARY_STRUCTURES = 'library/structures.parquet'
THRESHOLD = .70
OUTPUTS = ('held-corpus.parquet', 'held-keys.parquet', 'identity-formulas.parquet', 'held-reference-scans.parquet',
           'source-ledger.parquet', 'source-v1-manifest.json', 'evidence/qualification.json', 'evidence/copy-manifest.json')


def verify(path: Path, sig: dict) -> Path:
    if receipt.file_digest(path) != sig:
        raise ValueError(f'input changed: {path}')
    return path


def neighbours(data: Path, library: pl.DataFrame, corpus_size: int, corpus_sig: dict, fp_sig: dict,
               source: pl.DataFrame, exact: np.ndarray) -> tuple[np.ndarray, dict]:
    anchors = data / 'e2s/isomers/anchors'
    manifest_path = anchors / 'manifest.json'
    if json.loads(manifest_path.read_text())['corpus'] != corpus_sig:
        raise ValueError('the Morgan anchor table indexes another corpus release')
    fp_path = verify(anchors / 'fp.npy', fp_sig)
    fp = np.load(fp_path, mmap_mode='r', allow_pickle=False)
    if fp.dtype != np.uint64 or fp.shape != (corpus_size, MORGAN_BITS // 64):
        raise ValueError('unexpected Morgan anchor table layout')
    known = np.zeros(len(library), bool)
    known[:len(fp)] = np.any(fp, axis=1)
    literals = library['smiles']
    # All admitted and truth-ineligible records with known metric identity contribute their released drawing.
    # Include measured canonical forms too, so a differently drawn tautomer cannot weaken the guard.
    targets = source.filter(pl.col('key').is_not_null())['normalized_smiles'].drop_nulls().unique().sort()
    canonical = literals.filter(pl.Series(known & exact))
    extra_targets = targets.filter(~targets.is_in(canonical.implode()))
    fallback = np.flatnonzero(~known)
    pool = pl.concat([literals[fallback], extra_targets]).unique().sort()
    cache = FingerprintCache(data / 'cache' / CACHE.name / f'morgan{MORGAN_RADIUS}-{MORGAN_BITS}',
                             _morgan_bits_chunk, val_dtype=None)
    cache_rows = cache.rows(pool, workers=1)
    idx, _, off = cache.arrays()
    packed = pack_morgan(idx, off, cache_rows)
    pool_rows = {s: n for n, s in enumerate(pool)}
    measured_fallback = packed[[pool_rows[s] for s in literals[fallback]]]
    source_fallback = packed[[pool_rows[s] for s in extra_targets]]
    fallback_has_fp = np.any(measured_fallback, axis=1)
    source_has_fp = np.any(source_fallback, axis=1)
    if not source_has_fp.all():
        raise ValueError('a key-bearing source drawing has no valid Morgan fingerprint')
    if not fallback_has_fp.all():
        raise ValueError('a measured library structure has no valid Morgan fingerprint')
    held = np.unique(np.concatenate([fp[np.flatnonzero(known & exact)], measured_fallback[exact[fallback]],
                                     source_fallback]), axis=0)
    # The search kernel uses a strict floor. The final inclusive comparison keeps 7/10 exactly.
    floor = THRESHOLD - 1e-12
    sim = np.zeros(len(library), np.float64)
    sim[:len(fp)] = nearest_of(fp, held, floor)
    sim[fallback] = nearest_of(measured_fallback, held, floor)
    return sim, {
        'anchor_manifest': receipt.file_digest(manifest_path), 'anchors': fp_sig,
        'radius': MORGAN_RADIUS, 'bits': MORGAN_BITS, 'threshold_inclusive': THRESHOLD,
        'query_rule': 'Every released drawing with a metric key, and the measured canonical drawing of each source key',
        'measured_rows': len(library), 'anchors_used': int(known.sum()), 'fallback_rows': len(fallback),
        'source_drawings': len(targets), 'distinct_held_fps': len(held), 'pair_screens': len(library) * len(held),
        'fallback_packed_sha256': hashlib.sha256(packed.tobytes()).hexdigest(),
        'held_packed_sha256': hashlib.sha256(held.tobytes()).hexdigest(),
    }


def writer_roles(data: Path, corpus: pl.DataFrame, corpus_sig: dict, fit_sig: dict) -> tuple[np.ndarray, dict]:
    pack = data / 'aligned/wpack2'
    spectra_path = verify(pack / 'spectra.parquet', fit_sig)
    molecules_path = pack / 'molecules.parquet'
    fit = pl.read_parquet(spectra_path, columns=['spec_id', 'mol', 'role']).filter((pl.col('role') & ROLE_TRAIN) > 0)
    rows, owner_indices = fit['spec_id'].to_numpy(), fit['mol'].to_numpy()
    owners = pl.read_parquet(molecules_path, columns=['mol_id'])['mol_id'].to_numpy()
    if (np.any((rows < 0) | (rows >= len(corpus))) or np.any((owner_indices < 0) | (owner_indices >= len(owners)))
            or not np.array_equal(corpus['mol_id'].to_numpy()[rows], owners[owner_indices])):
        raise ValueError('wpack2 role-1 physical rows disagree with the signed corpus')
    role = np.zeros(len(corpus), bool)
    role[rows] = True
    if int(role.sum()) != len(fit):
        raise ValueError('wpack2 role-1 rows must index distinct physical scans')
    return role, {'fit': fit_sig, 'pack_molecules': receipt.file_digest(molecules_path), 'corpus_spectrum_meta': corpus_sig}


def price(data: Path, ref: pl.DataFrame, corpus: pl.DataFrame, owners: pl.DataFrame, corpus_owner_count: int,
          exact: np.ndarray, near: np.ndarray, copies: np.ndarray, series_path: Path, series: dict,
          corpus_sig: dict) -> tuple[dict, dict]:
    old = exclusion((SERIES,), corpus=data / 'corpus', bench=data / 'bench')
    ids = ref['mol_id'].to_numpy()
    key, analog = exact[ids], (near & ~exact)[ids]
    whole = key | analog | copies
    new = whole[:len(corpus)]
    role1, role_binding = writer_roles(data, corpus, corpus_sig, series['fit'])
    old_scans = int(old.spectra.sum())
    counts = {
        'measured_library_keys': len(owners), 'measured_corpus_keys': int((owners['mol_id'] < corpus_owner_count).sum()),
        'source_key_measured_scans': int(key.sum()), 'non_source_morgan_measured_scans': int(analog.sum()),
        'copy_only_reference_scans': int((copies & ~key & ~analog).sum()), 'reference_scans': int(whole.sum()),
        'corpus_scans': int(new.sum()), 'old_series_corpus_scans': old_scans,
        'additional_corpus_scans_vs_series': int((new & ~old.spectra).sum()),
        'combined_corpus_scans': int((new | old.spectra).sum()), 'c2_role1_total': int(role1.sum()),
        'c2_role1_whole_source': int((role1 & new).sum()),
        'c2_role1_additional_vs_series': int((role1 & new & ~old.spectra).sum()),
        'c2_role1_combined': int((role1 & (new | old.spectra)).sum()),
    }
    prepared = data / 'tmp/bench_20261120/guarded-forward-v2'
    manifest = prepared / 'manifest.json'
    signed = json.loads(manifest.read_text())['outputs']
    for kind in ('train', 'selection'):
        name = f'{kind}_rows.npy'
        rows = np.load(verify(prepared / name, signed[name]), allow_pickle=False)
        counts[f'forward_v2_dev_{kind}_rows_before'] = len(rows)
        counts[f'forward_v2_dev_{kind}_rows_additional'] = int(new[rows].sum())
    return counts, {'series_manifest': receipt.file_digest(series_path), 'writer_role1': role_binding,
                    'forward_dev_preflight': receipt.file_digest(manifest)}


def build(data: Path, stage: Path) -> dict:
    historical = data / 'bench/series-guard' / HISTORICAL
    prior_path = historical / 'manifest.json'
    prior_sig = receipt.file_digest(prior_path)
    if prior_sig['sha256'] != HISTORICAL_SHA256:
        raise ValueError('historical source projection does not match the qualified audit')
    prior = json.loads(prior_path.read_text())
    names = ('source-ledger.parquet', 'held-keys.parquet', 'held-formulas.parquet', 'held-reference-scans.parquet')
    ledger_path, keys_path, formulas_path, copies_path = [verify(historical / n, prior['outputs'][n]) for n in names]
    qualification = 'evidence/qualification.json'
    copy_manifest = 'evidence/copy-manifest.json'
    audit = json.loads(verify(historical / copy_manifest, prior['outputs'][copy_manifest]).read_text())
    bound = prior['release'] | {LIBRARY_STRUCTURES: audit['input_digests'][LIBRARY_STRUCTURES]}
    paths = {n: verify(data / n, sig) for n, sig in bound.items()}

    fields = ['mol_id', 'key', 'smiles']
    owners = pl.read_parquet(paths[CORPUS_STRUCTURES], columns=fields)
    library = pl.read_parquet(paths[LIBRARY_STRUCTURES], columns=fields)
    if (not library.head(len(owners)).equals(owners)
            or not np.array_equal(library['mol_id'].to_numpy(), np.arange(len(library)))):
        raise ValueError('serving structures must preserve the bound corpus owner ordinals')
    identity = ['spec_id', 'mol_id']
    corpus = pl.read_parquet(paths[CORPUS_META], columns=identity)
    ref = pl.read_parquet(paths[LIBRARY_META], columns=identity)
    if not ref.head(len(corpus)).equals(corpus):
        raise ValueError('serving spectra must preserve the bound corpus physical prefix')
    scans = pl.read_parquet(copies_path)
    physical = scans['spectrum_row']
    if (len(scans) != 8989 or physical.null_count() or not physical.is_sorted() or physical.n_unique() != len(scans)
            or physical.min() < 0 or physical.max() >= len(ref)
            or not scans.select(identity).equals(ref[physical.to_numpy()])):
        raise ValueError('copy rows disagree with the serving physical ordinals')
    copy = np.zeros(len(ref), bool)
    copy[physical.to_numpy()] = True
    ledger = pl.read_parquet(ledger_path)
    keys = pl.read_parquet(keys_path)['key']
    if len(keys) != 1289 or not keys.equals(ledger['key'].drop_nulls().unique().sort()):
        raise ValueError('the source ledger does not match the qualified metric-key set')
    exact = library['key'].is_in(keys.implode()).to_numpy()
    series_path = data / 'bench/series-guard/v2/manifest.json'
    series = json.loads(series_path.read_text())
    sim, fingerprints = neighbours(data, library, len(owners), bound[CORPUS_STRUCTURES], series['fingerprints'],
                                    ledger, exact)
    near = sim >= THRESHOLD
    held = library.select('mol_id', 'key').with_columns(source_key=pl.Series(exact),
                                                          max_morgan=pl.Series(sim)).filter(pl.Series(exact | near))
    counts, pricing_inputs = price(data, ref, corpus, held, len(owners), exact, near, copy, series_path, series,
                                   bound[CORPUS_META])
    counts |= {'target_keys': len(keys), 'direct_measured_source_keys': int(exact.sum()),
               'additional_measured_morgan_keys': int((near & ~exact).sum()), 'source_copy_rows': len(scans)}
    held.write_parquet(stage / 'held-corpus.parquet')
    for path, name in ((ledger_path, ledger_path.name), (keys_path, keys_path.name),
                       (formulas_path, 'identity-formulas.parquet'), (copies_path, copies_path.name)):
        shutil.copyfile(path, stage / name)
    shutil.copyfile(prior_path, stage / 'source-v1-manifest.json')
    for name in (qualification, copy_manifest):
        target = stage / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(verify(historical / name, prior['outputs'][name]), target)
    return {'format': 1, 'guard': GUARD, 'source_v1': prior_sig, 'release': bound,
            'fingerprints': fingerprints, 'formula_veto': False, 'formula_table_use': 'identity lookup only',
            'counts': counts, 'pricing_inputs': pricing_inputs,
            'outputs': {name: receipt.file_digest(stage / name) for name in OUTPUTS},
            'source': receipt.source_digests()}


def promote(data: Path, priced: Path, stage: Path, sha256: str) -> dict:
    manifest = stage / 'manifest.json'
    shutil.copyfile(priced / manifest.name, manifest)
    if receipt.file_digest(manifest)['sha256'] != sha256:
        raise ValueError('the priced receipt does not match its approved digest')
    report = json.loads(manifest.read_text())
    if (report.get('format') != 1 or report.get('guard') != GUARD or report.get('formula_veto') is not False
            or set(report['outputs']) != set(OUTPUTS)
            or set(report['release']) != {CORPUS_META, CORPUS_STRUCTURES, LIBRARY_META, LIBRARY_STRUCTURES}):
        raise ValueError('expected the approved whole-source census with the formula veto disabled')
    for name, sig in report['release'].items():
        verify(data / name, sig)
    for name in OUTPUTS:
        new = stage / name
        new.parent.mkdir(exist_ok=True)
        shutil.copyfile(priced / name, new)
        verify(new, report['outputs'][name])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument('--price-to', type=Path)
    paths.add_argument('--publish-from', type=Path)
    parser.add_argument('--price-sha256', help='Approved manifest digest for --publish-from')
    args = parser.parse_args()
    if (args.publish_from is None) != (args.price_sha256 is None):
        parser.error('--publish-from and --price-sha256 must be used together')
    data = args.data.resolve()
    out = (args.price_to or (data / 'bench/series-guard' / GUARD)).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f'.{out.name}.lock')):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f'.{out.name}.', dir=out.parent) as tmp:
            stage = Path(tmp)
            if args.price_to is not None:
                with usage.Scope(whole=True, interval=.05) as scope:
                    report = build(data, stage)
                receipt.write(stage / 'manifest.json', report | {'scope': scope.report()})
            else:
                report = promote(data, args.publish_from.resolve(), stage, args.price_sha256)
            stage.rename(out)
    print(json.dumps(report['counts'], indent=2))


if __name__ == '__main__':
    main()
