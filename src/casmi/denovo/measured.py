"""Audited measured TRAIN supervision, separate from inverse-validation conditions.

CPU planning emits exact structure/acquisition ownership. Queued GPU preparation
embeds those exact structures, never substitutes a metric-equivalent corpus row.
The first recipe declares no acquisition covariates: library labels and precursor
errors are unavailable or potentially shortcut-bearing at deployment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.chem import formula_mass, metric_key, parse_formula
from casmi.denovo.prepare_hash import digest

ELEMENTS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si')
FORMULA_FEATURES = (*ELEMENTS, 'neutral_mass')
PROHIBITED_ORIGINS = ('nist', 'npatlas', 'npass', 'hmdb')

def competition_lineage(meta: pl.DataFrame, structures: pl.DataFrame, raw: pl.DataFrame) -> np.ndarray:
    source = raw.with_row_index('spec_id').rename({'ingest_lib': 'source_lib', 'inchikey14': 'source_ik14'})
    joined = meta.select('spec_id', 'mol_id', 'lib').join(source, on='spec_id', how='left')
    mappings = structures.select('mol_id', 'train_ik14s').explode('train_ik14s', empty_as_null=True).rename({'train_ik14s': 'source_ik14'})
    checked = joined.join(mappings.with_columns(valid=pl.lit(True)), on=['mol_id', 'source_ik14'], how='left')
    if len(checked) != len(meta) or not checked['valid'].fill_null(False).all() or not (checked['lib'] == checked['source_lib']).all():
        raise ValueError('spectrum rows do not match raw competition structure/library lineage')
    return ~np.asarray([any(name in label.lower() for name in PROHIBITED_ORIGINS) for label in meta['lib']])



def formula_features(formulas: list[str]) -> np.ndarray:
    rows = []
    for formula in formulas:
        counts = parse_formula(formula)
        if set(counts) - set(ELEMENTS):
            raise ValueError(f'unsupported formula: {formula}')
        # Fixed physical scales, not a fit to held-out populations.
        rows.append([counts.get(e, 0) / 100 for e in ELEMENTS] + [formula_mass(counts) / 1000])
    return np.asarray(rows, dtype=np.float32)


def development_key(key: str) -> bool:
    return int(hashlib.sha256(('posterior-dev:' + key).encode()).hexdigest()[:8], 16) % 10 == 0


def permitted_rows(keys: np.ndarray, forbidden_keys: set[str]) -> np.ndarray:
    return np.array([bool(k) and k not in forbidden_keys for k in keys])


def _write_json(path: Path, value: dict):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def verify(folder: Path) -> dict:
    binding = json.loads((folder / 'manifest.json').read_text())
    for section in ('inputs', 'outputs'):
        for path, expected in binding[section].items():
            if digest(Path(path)) != expected:
                raise ValueError(f'measured preparation source changed: {path}')
    return binding


def plan(args):
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = state.get('config', state.get('cfg'))
    if not isinstance(cfg, dict):
        raise ValueError('inverse checkpoint must contain config')
    structures = pl.read_parquet(args.structures).sort('mol_id')
    meta = pl.read_parquet(args.spectra / 'meta.parquet')
    raw = pl.read_parquet(args.raw, columns=['ingest_lib', 'inchikey14'])
    origin_allowed = competition_lineage(meta, structures, raw)
    from casmi.training import eligible_spectra
    eligible = eligible_spectra(SimpleNamespace(meta=meta), None, SimpleNamespace(**cfg)).copy()
    val = np.load(args.validation)
    excluded_mols = np.union1d(np.load(args.excluded_mols), meta['mol_id'].to_numpy()[val])
    counts = {'store_acquisitions': len(meta), 'inverse_eligible_acquisitions': int(eligible.sum())}
    eligible &= origin_allowed
    counts['origin_allowed_eligible_acquisitions'] = int(eligible.sum())
    eligible[np.union1d(val, np.load(args.excluded_spectra))] = False
    eligible &= ~np.isin(meta['mol_id'].to_numpy(), excluded_mols)
    counts['after_inverse_holdouts_acquisitions'] = int(eligible.sum())
    potential = structures.filter(pl.col('mol_id').is_in(np.unique(meta['mol_id'].to_numpy()[eligible])))
    # Canonicalize every potential target; no formula prefilter can miss protonation equivalents.
    counts['potential_training_structures'] = len(potential)
    keys = np.asarray([metric_key(s) or '' for s in potential['smiles']], dtype=str)
    held = structures.filter(pl.col('mol_id').is_in(excluded_mols))
    forbidden = {metric_key(s) for s in held['smiles']} - {None}
    array_manifest_path = args.keys.parent / 'manifest.json'
    bench_manifest_path = args.train_excluded.parent / 'manifest.json'
    array_manifest = json.loads(array_manifest_path.read_text())
    bench_manifest = json.loads(bench_manifest_path.read_text())
    corpus_digest = digest(args.corpus / 'corpus.parquet')
    bench_corpus = [value for path, value in bench_manifest['inputs'].items() if Path(path).name == 'corpus.parquet']
    if (array_manifest['inputs']['corpus.parquet'] != corpus_digest or bench_corpus != [corpus_digest]
            or array_manifest['outputs']['keys.npy'] != digest(args.keys)
            or bench_manifest['outputs']['train_excluded.npy'] != digest(args.train_excluded)):
        raise ValueError('generator key/exclusion manifests do not bind the supplied corpus')
    corpus_keys = np.load(args.keys, mmap_mode='r')
    excluded = np.load(args.train_excluded, mmap_mode='r')
    base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    if len(corpus_keys) != len(excluded) or len(base) != len(excluded):
        raise ValueError('generator corpus keys/global training masks are not row aligned')
    candidates = np.asarray(np.unique(keys), dtype=corpus_keys.dtype)
    for start in range(0, len(base), 262144):
        stop = start + 262144
        block = corpus_keys[start:stop]
        hit = (base[start:stop] | excluded[start:stop]) & np.isin(block, candidates)
        forbidden.update(bytes(k).decode() for k in block[hit])
    for path in (args.queries, args.recent):
        truths = pl.read_parquet(path)
        if 'set' in truths.columns:
            truths = truths.filter(pl.col('set') == 'recent')
        forbidden.update(metric_key(s) for s in truths['smiles'])
    keep = permitted_rows(keys, forbidden)
    counts['after_metric_identity_and_global_masks_structures'] = int(keep.sum())
    keep &= np.asarray([set(parse_formula(f)) <= set(ELEMENTS) for f in potential['formula']])
    keep &= potential['n_heavy'].to_numpy() <= 128
    counts['after_formula_and_graph_support_structures'] = int(keep.sum())
    potential = potential.with_columns(metric_key=pl.Series(keys), development=pl.Series([development_key(k) for k in keys])).filter(pl.Series(keep))
    # Exact formula support is checked before any GPU work.
    formula_features(potential['formula'].to_list())
    eligible &= np.isin(meta['mol_id'].to_numpy(), potential['mol_id'].to_numpy())
    ids = np.flatnonzero(eligible)
    owner = np.searchsorted(potential['mol_id'].to_numpy(), meta['mol_id'].to_numpy()[ids])
    if not len(ids) or potential['development'].all() or not potential['development'].any():
        raise ValueError('nonempty molecule-disjoint training and development are required')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'manifest.json').exists():
        raise ValueError('preparation destination already exists; use a distinct immutable packet')
    potential.write_parquet(args.out / 'structures.parquet')
    np.savez(args.out / 'ownership.npz', spectra=ids, owner=owner)
    paths = [args.checkpoint, args.structures, args.validation, args.excluded_mols, args.excluded_spectra,
             args.keys, args.train_excluded, array_manifest_path, bench_manifest_path, args.raw, args.queries, args.recent, args.corpus / 'corpus.parquet', args.spectra / 'meta.parquet',
             args.spectra / 'ce.npy', args.spectra / 'mz.npy', args.spectra / 'intensity.npy',
             args.spectra / 'peak_off.npy', args.spectra / 'adducts.txt', Path(__file__),
             Path(__file__).with_name('prepare.py'), Path(__file__).parents[1] / 'chem.py',
             Path(__file__).parents[1] / 'training.py', Path(__file__).parents[1] / 'data/corpus.py']
    binding = {'inputs': {str(p.resolve()): digest(p) for p in paths},
               'outputs': {str(p.resolve()): digest(p) for p in (args.out / 'structures.parquet', args.out / 'ownership.npz')},
               'checkpoint': str(args.checkpoint.resolve()), 'spectra_store': str(args.spectra.resolve()),
               'exclusion_counts': counts,
               'identities': potential['metric_key'].n_unique(), 'structures': len(potential), 'acquisitions': len(ids),
               'development_identities': potential.filter('development')['metric_key'].n_unique(),
               'formula_features': list(FORMULA_FEATURES), 'acquisition_features': [],
               'origin': 'competition train.parquet; spec_id raw row and library and structure ik14 mapping verified',
               'prohibited_origin_acquisitions': int((~origin_allowed).sum()),
               'allowed_measured_libraries': sorted(meta.filter(pl.Series(origin_allowed))['lib'].unique().to_list()),
               'sampling': 'uniform metric identity then uniform eligible acquisition',
               'scope': 'inverse TRAIN only; validation identities and generator global excluded keys forbidden',
               'inverse_config': cfg}
    _write_json(args.out / 'manifest.json', binding)
    print(json.dumps({k: binding[k] for k in ('identities', 'structures', 'acquisitions', 'development_identities')}))


def embed(folder: Path):
    binding = verify(folder)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('queued native BF16 CUDA required')
    from casmi.denovo.prepare import molecules, spectrum_conditions
    from casmi.inverse.score import load_inverse
    from casmi.spectra import SpectrumStore
    model, cfg = load_inverse(Path(binding['checkpoint']), 'cuda')
    structures = pl.read_parquet(folder / 'structures.parquet')
    ownership = np.load(folder / 'ownership.npz')
    gm = molecules(model, structures['smiles'])
    fs = spectrum_conditions(model, cfg, SpectrumStore(Path(binding['spectra_store'])), ownership['spectra'])
    # Write completion only after full exact-tower outputs and source re-verification.
    verify(folder)
    tmp = folder / 'embeddings.tmp.npz'
    np.savez(tmp, molecule=gm.astype(np.float32), spectrum=fs.astype(np.float32),
             formula=formula_features(structures['formula'].to_list()))
    tmp.replace(folder / 'embeddings.npz')
    _write_json(folder / 'embeddings.json', {'manifest_sha256': digest(folder / 'manifest.json'),
                'embeddings_sha256': digest(folder / 'embeddings.npz')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--embed', action='store_true')
    for name in ('checkpoint', 'structures', 'spectra', 'validation', 'excluded-mols', 'excluded-spectra', 'keys', 'train-excluded', 'corpus', 'queries', 'recent', 'raw'):
        p.add_argument('--' + name, type=Path)
    args = p.parse_args()
    if args.embed:
        embed(args.out)
    else:
        if any(getattr(args, n) is None for n in ('checkpoint', 'structures', 'spectra', 'validation', 'excluded_mols', 'excluded_spectra', 'keys', 'train_excluded', 'corpus', 'queries', 'recent', 'raw')):
            p.error('CPU planning requires all explicit source artifacts')
        plan(args)


if __name__ == '__main__':
    main()
