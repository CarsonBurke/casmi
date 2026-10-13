"""Prepare measured conditions and empirical errors separately from generator training.

Run GPU work through mlq. Validation identities are used for calibration/development,
never as generation training targets. B1 embeddings are evaluation inputs only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.denovo.embed import TowerChunks, tower_shape
from casmi.denovo.prepare_hash import digest
from casmi.inverse.score import embed_spectra, load_inverse
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]




@torch.no_grad()
def molecules(model, smiles: pl.Series) -> np.ndarray:
    shape = tower_shape()

    @torch.compile(dynamic=False, fullgraph=True)
    def tower(batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model.mol(batch, shape.mols)[0].float()

    chunks = TowerChunks(smiles, 4096)
    loader = torch.utils.data.DataLoader(chunks, batch_size=None, num_workers=4, prefetch_factor=2)
    rows = []
    for batches in loader:
        rows.extend(tower(shape.views(buf.to('cuda')))[:n].cpu().numpy() for buf, n in batches)
    return np.concatenate(rows)


@torch.no_grad()
def spectrum_conditions(model, cfg, spectra, ids: np.ndarray) -> np.ndarray:
    # Explicitly compile the spectrum tower; embed_spectra retains its established collation.
    original = model.spec
    model.spec = torch.compile(original, dynamic=True, fullgraph=True)
    try:
        return embed_spectra(model, spectra, ids, cfg['max_peaks'], 'cuda').cpu().numpy()
    finally:
        model.spec = original


def query_conditions(embeddings: np.ndarray, counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts <= 0) or counts.sum() != len(embeddings):
        raise ValueError('query spectrum counts must be positive and cover all embeddings')
    starts = np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)[:-1]]
    means = np.add.reduceat(embeddings, starts) / counts[:, None]
    return F.normalize(torch.from_numpy(means), dim=-1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, default=ROOT / 'runs/inverse/v3_frag/best.pt')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/denovo/conditions')
    ap.add_argument('--identities-only', action='store_true')
    args = ap.parse_args()
    if args.identities_only:
        args.out.mkdir(parents=True, exist_ok=True)
        ids = np.load(ROOT / 'data/splits/val_spectra.npy')
        meta = pl.read_parquet(ROOT / 'data/corpus/spectra_store/meta.parquet', columns=['mol_id'])
        mols = np.unique(meta['mol_id'].to_numpy()[ids])
        (pl.read_parquet(ROOT / 'data/corpus/structures.parquet')
         .filter(pl.col('mol_id').is_in(mols)).sort('mol_id').write_parquet(args.out / 'validation.parquet'))
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 CUDA is required')
    args.out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_inverse(args.ckpt, 'cuda')
    spectra = SpectrumStore()
    validation = np.load(ROOT / 'data/splits/val_spectra.npy')
    # Keep the inverse's own eligibility contract, without cherry-picking on score.
    from types import SimpleNamespace

    from casmi.training import eligible_spectra
    eligible = eligible_spectra(spectra, None, SimpleNamespace(**cfg))
    ids = validation[eligible[validation]]
    mol_ids = np.unique(spectra.mol_id[validation])
    structures = pl.read_parquet(ROOT / 'data/corpus/structures.parquet').filter(pl.col('mol_id').is_in(mol_ids)).sort('mol_id')
    supported_mols = structures.filter(pl.col('n_heavy') <= 128)['mol_id'].to_numpy()
    ids = ids[np.isin(spectra.mol_id[ids], supported_mols)]
    structures.write_parquet(args.out / 'validation.parquet')
    gm = molecules(model, structures['smiles'])
    fs = spectrum_conditions(model, cfg, spectra, ids)
    owner = np.searchsorted(structures['mol_id'].to_numpy(), spectra.mol_id[ids])
    residual = fs - gm[owner]
    np.savez(args.out / 'calibration.npz', residual=residual.astype(np.float32),
             spectrum=fs.astype(np.float32), molecule=gm.astype(np.float32), owner=owner, spectra=ids)
    # Half the molecule identities calibrate errors; the other half select the decoder.
    dev = np.array([int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 2 == 0 for k in structures['key']])
    np.save(args.out / 'development.npy', dev)
    queries = read_queries(ROOT / 'data/splits/queries.parquet')
    query_mol = molecules(model, queries['smiles'])
    flat = np.concatenate(queries['spectra'].to_list())
    query_spec = spectrum_conditions(model, cfg, spectra, flat)
    counts = queries['spectra'].list.len().to_numpy()
    condition = query_conditions(query_spec, counts)
    np.savez(args.out / 'queries.npz', condition=condition, molecule=query_mol, qid=queries['qid'].to_numpy())
    recent = pl.read_parquet(ROOT / 'data/tmp/v13/novelty/distance.parquet').filter(pl.col('set') == 'recent')
    recent.write_parquet(args.out / 'recent.parquet')
    np.save(args.out / 'recent_molecule.npy', molecules(model, recent['smiles']))
    paths = [args.ckpt, Path(__file__), ROOT / 'data/splits/val_spectra.npy', ROOT / 'data/splits/queries.parquet',
             ROOT / 'data/tmp/v13/novelty/distance.parquet', ROOT / 'data/corpus/structures.parquet']
    manifest = {'inputs': {str(p.resolve()): digest(p) for p in paths}, 'validation_spectra': len(ids),
                'validation_molecules': len(gm), 'development_molecules': int(dev.sum()),
                'recent_rows': len(recent), 'error_model': 'empirical residual bootstrap, calibration half by metric key',
                'cosine_quantiles': np.quantile((fs * gm[owner]).sum(1), [.1, .5, .9]).tolist()}
    manifest['outputs'] = {p.name: digest(p) for p in args.out.iterdir() if p.is_file() and p.name != 'manifest.json'}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
