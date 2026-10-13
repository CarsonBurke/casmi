"""Row-aligned generator data and bounded reference-bank retrieval.

The first recipe searches a deterministically refreshed bank during training and
the full permitted corpus at evaluation. This approximation is recorded in the
recipe; absence of a usable bank relative is an explicit empty context.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from casmi.chem import formula_mass, metric_key, parse_formula
from casmi.denovo.prepare_hash import digest
from casmi.denovo.tokens import HEAVY, Vocab, heavy_counts, random_smiles


def prepare_arrays(corpus: Path, out: Path, max_len: int = 162) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = pq.ParquetFile(corpus / 'corpus.parquet').metadata.num_rows
    vocab = Vocab(tuple(json.loads((corpus / 'vocab.json').read_text())['tokens']))
    arrays = {name: np.lib.format.open_memmap(out / f'{name}.npy', 'w+', dtype, shape)
              for name, dtype, shape in [('tokens', np.int16, (n, max_len)),
                                         ('counts', np.int16, (n, len(HEAVY) + 1)),
                                         ('mass', np.float32, (n,)), ('offsets', np.int64, (n + 1,))]}
    arrays['tokens'][:] = vocab.pad
    offset, row = 0, 0
    with (out / 'smiles.bin').open('wb') as strings:
        for arrow in pq.ParquetFile(corpus / 'corpus.parquet').iter_batches(batch_size=32768):
            batch = pl.from_arrow(arrow)
            for s, formula, ids, excluded in batch.select('smiles', 'formula', 'tokens', 'excluded').iter_rows():
                encoded = (s or '').encode()
                arrays['offsets'][row] = offset
                strings.write(encoded)
                offset += len(encoded)
                counts = parse_formula(formula)
                supported = set(counts) <= set(HEAVY) | {'H'}
                if supported:
                    arrays['counts'][row, :-1] = heavy_counts(formula)
                    arrays['counts'][row, -1] = counts.get('H', 0)
                    arrays['mass'][row] = formula_mass(counts)
                elif not excluded:
                    raise ValueError('unsupported formula is not excluded')
                if ids is not None:
                    sequence = [vocab.bos, *ids, vocab.eos]
                    if len(sequence) > max_len:
                        raise ValueError('corpus token limit does not fit model')
                    arrays['tokens'][row, :len(sequence)] = sequence
                row += 1
            print(f'prepared {row}/{n}', flush=True)
        arrays['offsets'][n] = offset
    for a in arrays.values():
        a.flush()
    manifest = {'rows': n, 'max_len': max_len, 'inputs': {p.name: digest(p) for p in
                [corpus / 'corpus.parquet', corpus / 'vocab.json']}}
    manifest['outputs'] = {p.name: digest(p) for p in out.iterdir() if p.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


class Arrays:
    def __init__(self, path: Path):
        self.path = path
        for name in ('tokens', 'counts', 'mass', 'offsets'):
            setattr(self, name, np.load(path / f'{name}.npy', mmap_mode='r'))
        self.strings = np.memmap(path / 'smiles.bin', dtype=np.uint8, mode='r')
        self.keys = np.load(path / 'keys.npy', mmap_mode='r') if (path / 'keys.npy').exists() else None

    def smiles(self, row: int) -> str:
        return self.strings[self.offsets[row]:self.offsets[row + 1]].tobytes().decode()


def prepare_keys(corpus: Path, out: Path, workers: int = 20) -> None:
    """Explicit preprocessing cost: metric identities for target/relative exclusion."""
    n = pq.ParquetFile(corpus / 'corpus.parquet').metadata.num_rows
    path = out / 'keys.npy'
    keys = np.lib.format.open_memmap(path.with_suffix('.tmp.npy'), 'w+', 'S14', (n,))
    row = 0
    with mp.get_context('forkserver').Pool(workers) as pool:
        for arrow in pq.ParquetFile(corpus / 'corpus.parquet').iter_batches(batch_size=32768,
                columns=['smiles', 'excluded']):
            table = pl.from_arrow(arrow)
            eligible = ~table['excluded'].to_numpy()
            result = np.full(len(table), b'', dtype='S14')
            smiles = table['smiles'].to_numpy()[eligible].tolist()
            result[eligible] = [k or '' for k in pool.map(metric_key, smiles, chunksize=128)]
            keys[row:row + len(table)] = result
            row += len(table)
            print(f'metric keys {row}/{n}', flush=True)
    keys.flush()
    del keys
    path.with_suffix('.tmp.npy').replace(path)
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest['outputs'][path.name] = digest(path)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


class Targets(Dataset):
    """Stateless per-step draws: resume preserves target/randomization sequence."""
    def __init__(self, arrays: Path, allowed: np.ndarray, vocab: Vocab, batch: int, steps: int, start: int = 0):
        self.path, self.allowed, self.vocab = arrays, allowed, vocab
        self.batch, self.steps, self.start = batch, steps, start
        self._arrays = None

    def __len__(self):
        return self.steps - self.start

    def __getitem__(self, index):
        if self._arrays is None:
            self._arrays = Arrays(self.path)
        a = self._arrays
        rng = np.random.default_rng(np.random.SeedSequence([20261011, self.start + index]))
        rows = rng.choice(self.allowed, self.batch, replace=True)
        tokens = np.array(a.tokens[rows], dtype=np.int64)
        for i, row in enumerate(rows):
            mol = Chem.MolFromSmiles(a.smiles(int(row)))
            augmented = self.vocab.encode(random_smiles(mol, rng))
            # Different SMILES traversals can be longer or introduce unseen ring
            # tokens; retain the complete canonical sequence for such draws.
            if augmented is not None and len(augmented) <= tokens.shape[1]:
                tokens[i].fill(self.vocab.pad)
                tokens[i, :len(augmented)] = augmented
        return {'row': rows, 'tokens': tokens, 'counts': np.array(a.counts[rows], dtype=np.float32),
                'mass': np.array(a.mass[rows])}


def bootstrap_condition(molecule: torch.Tensor, residual: torch.Tensor, owner_rows: list[np.ndarray],
                        rng: np.random.Generator, clean_probability: float = .1) -> tuple[torch.Tensor, np.ndarray]:
    owners = rng.integers(len(owner_rows), size=len(molecule))
    rows = np.array([rng.choice(owner_rows[i]) for i in owners])
    clean = rng.random(len(molecule)) < clean_probability
    error = residual[torch.as_tensor(rows, device='cuda')]
    error = error * torch.as_tensor(~clean, device='cuda')[:, None]
    return torch.nn.functional.normalize(molecule + error, dim=-1), clean


def cap_similarities(target_fp: np.ndarray, relatives_fp: np.ndarray) -> np.ndarray:
    """Packed Morgan r2 Tanimoto, bounded B x K x 256 work."""
    target_fp = np.ascontiguousarray(target_fp).view(np.uint8).reshape(*target_fp.shape[:-1], -1)
    relatives_fp = np.ascontiguousarray(relatives_fp).view(np.uint8).reshape(*relatives_fp.shape[:-1], -1)
    lut = np.array([i.bit_count() for i in range(256)], np.uint8)
    intersection = lut[np.bitwise_and(target_fp[:, None], relatives_fp)].sum(-1)
    union = lut[np.bitwise_or(target_fp[:, None], relatives_fp)].sum(-1)
    return np.divide(intersection, union, out=np.zeros(intersection.shape, np.float32), where=union > 0)


@torch.no_grad()
def retrieve(condition: torch.Tensor, embeddings: np.ndarray, rows: np.ndarray, k: int = 64,
             block: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k within the declared bank/universe; no CPU model path."""
    k = min(k, len(rows))
    if not k:
        return np.empty((len(condition), 0), np.int64), np.empty((len(condition), 0), np.float32)
    values = torch.full((len(condition), k), -torch.inf, device='cuda')
    ids = torch.full((len(condition), k), -1, device='cuda', dtype=torch.long)
    for start in range(0, len(rows), block):
        selected = rows[start:start + block]
        emb = torch.from_numpy(np.array(embeddings[selected], dtype=np.float32)).to('cuda')
        emb = torch.nn.functional.normalize(emb, dim=-1)
        score = condition.float() @ emb.T
        v, i = score.topk(min(k, len(selected)), dim=1)
        joined = torch.cat([values, v], 1)
        all_ids = torch.cat([ids, torch.as_tensor(selected, device='cuda')[i]], 1)
        values, top = joined.topk(k, dim=1)
        ids = all_ids.gather(1, top)
    return ids.cpu().numpy(), values.cpu().numpy()


def relative_batch(candidate_rows: np.ndarray, scores: np.ndarray, targets: np.ndarray,
                   caps: np.ndarray, arrays: Arrays, embeddings: np.ndarray, fps: np.ndarray,
                   relatives: int, rng: np.random.Generator, drop_probability: float = .2) -> dict:
    b, length = len(targets), arrays.tokens.shape[1]
    tokens = np.zeros((b, relatives, length), np.int64)
    emb = np.zeros((b, relatives, embeddings.shape[1]), np.float32)
    cos = np.zeros((b, relatives), np.float32)
    counts = np.zeros((b, relatives, len(HEAVY)), np.float32)
    sim = cap_similarities(np.asarray(fps[targets]), np.asarray(fps[candidate_rows]))
    valid = (sim < caps[:, None]) & (candidate_rows != targets[:, None])
    if arrays.keys is None:
        raise ValueError('metric identity preparation is required before relative retrieval')
    valid &= arrays.keys[candidate_rows] != arrays.keys[targets, None]
    valid[rng.random(b) < drop_probability] = False
    for i in range(b):
        positions = np.flatnonzero(valid[i])[:relatives]
        rows = candidate_rows[i, positions]
        n = len(rows)
        tokens[i, :n] = arrays.tokens[rows]
        emb[i, :n] = embeddings[rows]
        cos[i, :n] = scores[i, positions]
        counts[i, :n] = arrays.counts[rows, :-1]
    return {'relative_tokens': tokens, 'relative_embeddings': emb,
            'relative_scores': cos, 'relative_heavy': counts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--keys-only', action='store_true')
    ap.add_argument('--workers', type=int, default=20)
    args = ap.parse_args()
    if args.keys_only:
        prepare_keys(args.corpus, args.out, args.workers)
    else:
        prepare_arrays(args.corpus, args.out)


if __name__ == '__main__':
    main()
