"""Freeze v13 B1/B2 before training (all substantial work must run through mlq).

B1 masks are packed, little-bit-order arrays: (query rows, ceil(corpus rows/8)).
``train_excluded.npy`` is the boolean union, including corpus eligibility and all
B2 metric equivalents. Never use a per-query cap alone for the training corpus.
B2 retains unsupported structures in its table and hence every recall denominator.

    python -m casmi.denovo.bench prep --corpus data/denovo/corpus --out data/denovo/bench
    python -m casmi.denovo.bench baseline --bench data/denovo/bench --workers 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.chem import metric_key, morgan_fingerprints, parse_formula, tanimoto
from casmi.denovo.tokens import HEAVY, Vocab, canonical_smiles, tokenize
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def quantile_caps(similarities: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map empirical midranks (ties share rank) onto the frozen recent distribution."""
    a, r = np.asarray(similarities, float), np.asarray(reference, float)
    if not np.isfinite(a).all() or not np.isfinite(r).all() or not len(r):
        raise ValueError('quantile matching requires finite similarities and a nonempty reference')
    ordered = np.sort(a)
    p = (np.searchsorted(ordered, a, side='left') + np.searchsorted(ordered, a, side='right')) / (2 * len(a))
    return np.quantile(r, p, method='linear')


def identify(table: pl.DataFrame) -> pl.DataFrame:
    return table.with_columns(
        ik14=pl.Series([Chem.MolToInchiKey(m)[:14] if (m := Chem.MolFromSmiles(s)) is not None else None
                       for s in table['smiles'].to_list()], dtype=pl.String),
        metric_key=pl.Series([metric_key(s) for s in table['smiles'].to_list()], dtype=pl.String),
    )


def eligibility(table: pl.DataFrame, vocab: Vocab, max_tokens: int) -> pl.DataFrame:
    reasons, canonical = [], []
    for s, formula in table.select('smiles', 'formula').iter_rows():
        c = canonical_smiles(s)
        canonical.append(c)
        if c is None:
            reasons.append('invalid_smiles')
            continue
        try:
            ts = tokenize(c)
            reason = ('unsupported_element' if not set(parse_formula(formula)) <= set(HEAVY) | {'H'}
                      else 'length' if len(ts) > max_tokens else 'vocabulary' if any(t not in vocab.index for t in ts)
                      else None)
        except (AssertionError, ValueError, KeyError):
            reason = 'tokenization'
        reasons.append(reason)
    return table.with_columns(canonical_smiles=pl.Series(canonical, dtype=pl.String),
                             unsupported_reason=pl.Series(reasons, dtype=pl.String),
                             eligible=pl.Series([r is None for r in reasons]))


def equivalent_mask(rows: pl.DataFrame, truths: pl.DataFrame, workers: int = 1) -> np.ndarray:
    """Check all formula-compatible records, including tautomers with another standard ik14."""
    iks = set(truths['ik14'].drop_nulls().to_list())
    keys = set(truths['metric_key'].drop_nulls().to_list())
    out = rows['ik14'].is_in(iks).to_numpy().copy()
    idx = np.flatnonzero(rows['formula'].is_in(truths['formula'].unique().to_list()).to_numpy()
                         & rows['smiles'].is_not_null().to_numpy() & ~out)
    strings = rows[idx]['smiles'].to_list()
    print(f'identity guard: {len(idx):,} formula-compatible records to canonicalize', flush=True)
    if workers > 1:
        with mp.get_context('forkserver').Pool(workers) as pool:
            found = pool.map(metric_key, strings, chunksize=128)
    else:
        found = list(map(metric_key, strings))
    out[idx] = [k is not None and k in keys for k in found]
    return out


def write_masks(rows: pl.DataFrame, fps: np.ndarray, b1: pl.DataFrame, b2: pl.DataFrame,
                out: Path, *, workers: int = 1, block: int = 32768) -> pl.DataFrame:
    """Stream packed query masks and the conservative global training union to disk."""
    if len(rows) != len(fps):
        raise ValueError('fingerprint rows differ from corpus rows')
    out.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    holdout = equivalent_mask(rows, pl.concat([b1, b2], how='diagonal_relaxed'), workers)
    initial = rows['excluded'].to_numpy() if 'excluded' in rows.columns else np.zeros(n, bool)
    union = holdout | initial
    masks = np.lib.format.open_memmap(out / 'b1_excluded.packbits.npy', mode='w+', dtype=np.uint8,
                                    shape=(len(b1), (n + 7) // 8))
    truth_fps = morgan_fingerprints(b1['smiles'].to_list())
    counts, nearest = [], []
    # Each worker holds only one N-row mask plus a bounded similarity block.
    def one(qi: int) -> tuple[np.ndarray, int, float]:
        fp, cap = truth_fps[qi], b1['cap'][qi]
        mask = holdout | initial
        best = 0.0
        for start in range(0, n, block):
            end = min(start + block, n)
            sims = tanimoto(fp[None], fps[start:end])[0]
            mask[start:end] |= sims >= cap  # strict cap, including equality
            keep = ~mask[start:end]
            if keep.any():
                best = max(best, float(sims[keep].max()))
        packed = np.packbits(mask, bitorder='little')
        masks[qi] = packed  # disjoint disk rows, no concurrent union mutation
        return packed, int((~mask).sum()), best

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for qi, (packed, count, best) in enumerate(pool.map(one, range(len(b1)))):
            union |= np.unpackbits(packed, bitorder='little')[:n].astype(bool)
            counts.append(count)
            nearest.append(best)
            if (qi + 1) % 25 == 0:
                print(f'B1 pruning: {qi + 1}/{len(b1)} truths', flush=True)
    masks.flush()
    np.save(out / 'train_excluded.npy', union)
    np.save(out / 'identity_excluded.npy', holdout)
    return b1.with_columns(knowledge_remaining=pl.Series(counts), nearest_remaining=pl.Series(nearest))


def prep(args) -> None:
    out = args.out
    if (out / 'manifest.json').exists():
        raise FileExistsError(f'frozen benchmark already exists: {out}; choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    q = identify(read_queries(args.queries).filter(pl.col('pool').is_in(['np', 'pub']) & (pl.col('cls') == 'C3')))
    d = pl.read_parquet(args.distance)
    recent = identify(d.filter(pl.col('set') == 'recent').with_row_index('qid'))
    if recent['ik14'].n_unique() != len(recent):
        raise ValueError('time split has repeated structures')
    original = d.filter(pl.col('set') != 'recent').select('ik14', pl.col('nn_sim').alias('original_nn'))
    q = q.join(original, on='ik14', how='left', validate='1:1', maintain_order='left')
    if q['original_nn'].null_count():
        raise ValueError('novelty artifact does not cover every B1 query')
    q = q.with_columns(cap=pl.Series(quantile_caps(q['original_nn'].to_numpy(), recent['nn_sim'].to_numpy())))
    vocab = Vocab(tuple(json.loads((args.corpus / 'vocab.json').read_text())['tokens']))
    q, recent = (eligibility(t, vocab, args.max_tokens) for t in (q, recent))
    rows = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['ik14', 'formula', 'smiles', 'excluded'])
    fps = np.load(args.corpus / 'fps.npy', mmap_mode='r')
    q = write_masks(rows, fps, q, recent, out, workers=args.workers, block=args.block)
    q.write_parquet(out / 'b1.parquet')
    recent.write_parquet(out / 'b2.parquet')
    inputs = [args.queries, args.distance, args.corpus / 'corpus.parquet', args.corpus / 'fps.npy',
              args.corpus / 'vocab.json', Path(__file__)]
    manifest = dict(version=1, corpus=str(args.corpus.resolve()), n_corpus=len(rows), n_b1=len(q), n_b2=len(recent),
                    n_b1_eligible=int(q['eligible'].sum()), n_b2_eligible=int(recent['eligible'].sum()),
                    max_tokens=args.max_tokens, cap_rule='pooled empirical midrank -> recent linear quantile; exclude >= cap',
                    training_rule='union of every B1 cap, all B1/B2 metric equivalents and corpus excluded',
                    masks=dict(bitorder='little', rows='b1.parquet order', columns='corpus.parquet order'),
                    denominator_rule='all frozen rows, including unsupported structures',
                    inputs={str(p.resolve()): sha256(p) for p in inputs})
    manifest['outputs'] = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k.startswith('n_')}, indent=2), flush=True)


def verify(bench: Path) -> dict:
    manifest = json.loads((bench / 'manifest.json').read_text())
    for name, digest in manifest['outputs'].items():
        if sha256(bench / name) != digest:
            raise ValueError(f'frozen benchmark changed: {name}')
    return manifest


def verify_baseline(bench: Path, products: Path) -> dict:
    metadata = json.loads(products.with_name('baseline.json').read_text())
    if metadata['benchmark_sha256'] != sha256(bench / 'manifest.json'):
        raise ValueError('edit baseline belongs to another frozen benchmark')
    if metadata.get('products_sha256') != sha256(products):
        raise ValueError('edit baseline products changed or lack frozen provenance')
    return metadata


def baseline(args) -> None:
    """Rerun the existing edits on query-pruned NP seeds; record unranked reach only.

    Top-N requires the existing spectrum scoring stack; edit enumeration order is
    not a ranking and is deliberately not reported as recall@32/128/512.
    """
    from casmi.cache import cached_values
    from casmi.generate import pipeline as p
    from casmi.generate.edits import EDITS

    manifest = verify(args.bench)
    q = pl.read_parquet(args.bench / 'b1.parquet')
    recent = pl.read_parquet(args.bench / 'b2.parquet')
    seeds = p.find_seeds(q.select('qid', pl.col('mass').alias('query_mass')), args.ppm,
                         threads=min(args.workers, 16))
    seeds = seeds.join(p.c3_seed_exclusions(seeds, q.select('qid', 'key', 'smiles'), args.workers),
                       on=['qid', 'seed_ik14'], how='anti')
    unique = seeds.select(pl.col('seed_ik14').alias('ik14'), pl.col('seed_smiles').alias('smiles')).unique('ik14')
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    unique = unique.with_columns(formula=pl.Series([CalcMolFormula(Chem.MolFromSmiles(s)) for s in unique['smiles']]))
    held = equivalent_mask(unique, pl.concat([q, recent], how='diagonal_relaxed'), args.workers)
    fp = morgan_fingerprints(unique['smiles'].to_list(), workers=args.workers)
    ids = {k: i for i, k in enumerate(unique['ik14'])}
    tfp = morgan_fingerprints(q['smiles'].to_list())
    permitted = []
    for qi, truth in enumerate(q.iter_rows(named=True)):
        rows = seeds.filter(pl.col('qid') == truth['qid'])
        idx = np.array([ids[k] for k in rows['seed_ik14']], dtype=np.int64)
        keep = ~held[idx] & (tanimoto(tfp[qi:qi+1], fp[idx])[0] < truth['cap'])
        permitted.append(rows.filter(pl.Series(keep)))
    seeds = pl.concat(permitted)
    tasks = seeds.select('seed_smiles', 'edit').unique().with_columns(
        task=pl.concat_str(pl.col('edit').cast(pl.String), 'seed_smiles', separator='\t'))
    done = cached_values(p.EDIT_CACHE, tasks['task'].to_list(), p._products, {'products': pl.List(pl.String)},
                         args.workers, chunk=64, key='task')
    products = tasks.join(done, on='task').select('seed_smiles', 'edit', pl.col('products').alias('smiles')).explode('smiles').drop_nulls('smiles')
    names = pl.DataFrame({'edit': np.arange(len(EDITS)), 'edit_name': [e.name for e in EDITS]})
    gen = (seeds.join(products, on=['seed_smiles', 'edit']).join(names, on='edit')
           .sort(['seed_organisms', 'seed_literature', 'seed_ik14', 'edit_name'],
                 descending=[True, True, False, False])
           .group_by('qid', 'smiles', maintain_order=True).agg(
               pl.col('edit_name').first(), pl.col('seed_ik14').first(), pl.col('seed_np_likeness').first(),
               pl.col('seed_organisms').first(), pl.col('seed_literature').first(), pl.len().alias('n_routes')))
    ident = cached_values(p.IDENTITY_CACHE, gen['smiles'].to_list(), p._identities,
                          {'ik14': pl.String, 'formula': pl.String, 'mono': pl.Float64},
                          args.workers, chunk=256)
    gen = gen.join(ident, on='smiles').filter(pl.col('ik14').is_not_null()).sort('qid')
    strings = gen['smiles'].unique().to_list()
    with mp.get_context('forkserver').Pool(args.workers) as pool:
        keys = pool.map(metric_key, strings, chunksize=128)
    gen = gen.join(pl.DataFrame({'smiles': strings, 'metric_key': keys}, schema={'smiles': pl.String, 'metric_key': pl.String}), on='smiles')
    gen.write_parquet(args.bench / 'baseline_products.parquet')
    hits = gen.join(q.select('qid', 'metric_key'), on=['qid', 'metric_key']).select('qid').unique()
    report = q.select('qid', 'pool', 'eligible').join(gen.group_by('qid').len().rename({'len': 'n_products'}), on='qid', how='left').with_columns(
        pl.col('n_products').fill_null(0), generated=pl.col('qid').is_in(hits['qid']))
    report.write_parquet(args.bench / 'baseline_reach.parquet')
    result = dict(n_queries=len(q), n_hit=int(report['generated'].sum()), recall=float(report['generated'].mean()),
                  n_products=len(gen), ppm=args.ppm, metric='unranked reach, all B1 queries',
                  benchmark_sha256=sha256(args.bench / 'manifest.json'), code_sha256=sha256(Path(__file__)),
                  edits_sha256=sha256(Path(p.edits.__file__)), database_sha256=sha256(p.DB),
                  benchmark_n_b2=manifest['n_b2'],
                  products_sha256=sha256(args.bench / 'baseline_products.parquet'))
    (args.bench / 'baseline.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prep')
    p.add_argument('--corpus', type=Path, default=ROOT / 'data/denovo/corpus')
    p.add_argument('--out', type=Path, default=ROOT / 'data/denovo/bench')
    p.add_argument('--queries', type=Path, default=ROOT / 'data/splits/queries.parquet')
    p.add_argument('--distance', type=Path, default=ROOT / 'data/tmp/v13/novelty/distance.parquet')
    p.add_argument('--max-tokens', type=int, default=160)
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--block', type=int, default=32768)
    p = sub.add_parser('baseline')
    p.add_argument('--bench', type=Path, default=ROOT / 'data/denovo/bench')
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--ppm', type=float, default=10)
    args = ap.parse_args()
    (prep if args.command == 'prep' else baseline)(args)


if __name__ == '__main__':
    main()
