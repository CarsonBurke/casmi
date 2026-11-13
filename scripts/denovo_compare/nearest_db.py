"""Nearest allowed-DB structure for each C3 eval truth (Morgan r2 / 2048 bits, Tanimoto).

Universe: data/db/structures.parquet (PubChem/COCONUT/LOTUS) plus data/db/external/*.parquet
(ChEBI, HMDB, LIPID MAPS, NPAtlas). The truth's own metric-key equivalents are excluded at merge
time: each shard keeps the top-K most similar rows per truth, and the merge drops rows whose
competition metric_key equals the truth's, so the nearest *non-equivalent* row is exact unless all
K kept rows are equivalents (reported as `saturated`).

    shard  --units 0:23 --workers 10     one unit = one structures row group, or one external file
    merge                                 -> nearest.parquet (qid, nearest_sim, nearest_smiles, ...)

Resumable: each unit writes its own .npz; finished units are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108/nearest'
STRUCTURES = ROOT / 'data/db/structures.parquet'
EXTERNAL = sorted((ROOT / 'data/db/external').glob('*.parquet'))
QUERIES = ROOT / 'data/splits/queries.parquet'
K = 16
CHUNK = 8192


def truths() -> pl.DataFrame:
    return (pl.read_parquet(QUERIES).with_row_index('qid').filter(pl.col('cls') == 'C3')
            .select(pl.col('qid').cast(pl.Int64), 'pool', 'key', 'smiles'))


def dense_fps(smiles: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 2048), np.float32)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol)
            ok[i] = True
    return out, ok


def units() -> list[tuple[str, int]]:
    n = pq.ParquetFile(STRUCTURES).metadata.num_row_groups
    return [('structures', i) for i in range(n)] + [(p.stem, -1) for p in EXTERNAL]


def run_unit(unit: tuple[str, int]) -> str:
    name, rg = unit
    path = OUT / 'shards' / (f'structures_{rg:03d}.npz' if rg >= 0 else f'{name}.npz')
    if path.exists():
        return f'{path.name} skip'
    t0 = time.time()
    if rg >= 0:
        smiles = pq.ParquetFile(STRUCTURES).read_row_group(rg, columns=['smiles']).column(0).to_pylist()
    else:
        smiles = pq.read_table(ROOT / 'data/db/external' / f'{name}.parquet', columns=['smiles']).column(0).to_pylist()
    T, tok = dense_fps(truths()['smiles'].to_list())
    tbits = T.sum(1)
    best_s = np.full((len(T), K), -1.0, np.float32)
    best_i = np.full((len(T), K), -1, np.int64)
    for start in range(0, len(smiles), CHUNK):
        D, ok = dense_fps(smiles[start:start + CHUNK])
        inter = T @ D.T                                        # (truths, chunk) exact integer counts in fp32
        union = tbits[:, None] + D.sum(1)[None] - inter
        sim = np.where(ok[None], inter / np.maximum(union, 1), -1.0).astype(np.float32)
        cat_s = np.concatenate([best_s, sim], 1)
        cat_i = np.concatenate([best_i, np.broadcast_to(np.arange(start, start + len(D)), sim.shape)], 1)
        top = np.argpartition(-cat_s, K - 1, axis=1)[:, :K]
        best_s = np.take_along_axis(cat_s, top, 1)
        best_i = np.take_along_axis(cat_i, top, 1)
    keep_rows = np.unique(best_i[best_i >= 0])
    lookup = {int(r): smiles[r] for r in keep_rows}
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, sim=best_s, row=best_i, rows=keep_rows,
             smiles=np.array([lookup[int(r)] or '' for r in keep_rows], dtype=object), allow_pickle=True)
    os.replace(tmp, path)
    return f'{path.name} {len(smiles)} rows {time.time() - t0:.0f}s'


def cmd_shard(a):
    (OUT / 'shards').mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.units.split(':'))
    todo = units()[lo:hi]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(run_unit, todo):
            print(msg, flush=True)


def cmd_merge(a):
    from casmi.chem import metric_key
    t = truths()
    names = [f'structures_{rg:03d}' if rg >= 0 else name for name, rg in units()]
    missing = [n for n in names if not (OUT / 'shards' / f'{n}.npz').exists()]
    if missing:
        raise SystemExit(f'missing shards: {missing[:5]}... ({len(missing)})')
    cand = [[] for _ in range(t.height)]
    for n in names:
        z = np.load(OUT / 'shards' / f'{n}.npz', allow_pickle=True)
        smi = dict(zip(z['rows'].tolist(), z['smiles'].tolist()))
        for qi in range(t.height):
            for s, r in zip(z['sim'][qi], z['row'][qi]):
                if r >= 0:
                    cand[qi].append((float(s), smi[int(r)], n))
    keys_cache: dict[str, str | None] = {}
    rows = []
    for qi, q in enumerate(t.iter_rows(named=True)):
        ranked = sorted(cand[qi], key=lambda x: -x[0])[:K * 4]
        dropped = 0
        nearest = None
        for s, smi, src in ranked:
            if smi not in keys_cache:
                keys_cache[smi] = metric_key(smi) if smi else None
            if keys_cache[smi] == q['key']:
                dropped += 1
                continue
            nearest = (s, smi, src)
            break
        rows.append({'qid': q['qid'], 'pool': q['pool'], 'truth_key': q['key'],
                     'nearest_sim': nearest[0] if nearest else None,
                     'nearest_smiles': nearest[1] if nearest else None,
                     'nearest_source': nearest[2] if nearest else None,
                     'equivalents_dropped': dropped, 'saturated': nearest is None})
    df = pl.DataFrame(rows)
    df.write_parquet(OUT / 'nearest.parquet')
    summary = {'queries': df.height, 'saturated': int(df['saturated'].sum()),
               'below_0.6': int((df['nearest_sim'] < 0.6).sum()),
               'by_pool_below_0.6': {p: int(g.filter(pl.col('nearest_sim') < 0.6).height)
                                     for (p,), g in df.group_by('pool')},
               'median_sim_by_pool': {p: float(g['nearest_sim'].median()) for (p,), g in df.group_by('pool')}}
    (OUT / 'nearest_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('shard')
    s.add_argument('--units', required=True)
    s.add_argument('--workers', type=int, default=10)
    sp.add_parser('merge')
    a = p.parse_args()
    {'shard': cmd_shard, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
