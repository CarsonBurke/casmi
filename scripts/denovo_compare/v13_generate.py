"""v13 learned generator (B1 recipe) on comparison-panel queries, retaining up to 1024 proposals.

Run with the frozen B1 worker source first on PYTHONPATH so the decoding code is exactly B1's:

    PYTHONPATH=data/tmp/v13/baseline_full_v1/workers/generator/src \
    TORCHINDUCTOR_CACHE_DIR=data/tmp/v13/generation_cache_fast_v6/inductor \
    TRITON_CACHE_DIR=data/tmp/v13/generation_cache_fast_v6/triton \
    .venv/bin/python scripts/denovo_compare/v13_generate.py --qids PANEL_QIDS.json --out OUT

Recipe = B1 (`casmi.denovo.evaluate._generate`, mode b1): measured mean-spectrum inverse embedding,
top-4 cosine relatives from the corpus under B1's per-query cap mask plus base/identity exclusions,
oracle formula, 4096 temperature-1 draws (seed 20261011 + qid) and a width-512 beam, union by metric
key, ordered by sequence log probability. Only change: retention is 1024 instead of 512 (sample top
1024 + beam top 512), so the 100/512/1000 budgets are prefixes of one list. B1's own 512 list is the
same prefix when decoding is deterministic. Draw-level formula validity is recorded per query.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

import casmi.denovo.evaluate as ev
import casmi.denovo.sample as sm
from casmi.chem import formula_mass, parse_formula
from casmi.denovo.data import Arrays, retrieve
from casmi.denovo.sample import GeneratorCondition
from casmi.denovo.tokens import heavy_counts

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
V13 = ROOT / 'data/tmp/v13/execution_root_v4'
CHECKPOINT = V13 / 'development_generation_best_12288/checkpoint.pt'
CORPUS = ROOT / 'data/denovo/corpus'
RETAIN = 1024
STATS: dict = {}
_original_validate = sm.validate_candidates


def validate_with_stats(sequences, scores, vocab, formula, method, limit):
    """Record draw-level completion / exact-formula validity before B1's unchanged selection."""
    expected = parse_formula(formula)
    complete = valid = 0
    seen: dict[str, bool] = {}
    for ids in sequences:
        if vocab.eos not in ids:
            continue
        complete += 1
        s = vocab.decode(ids)
        if s not in seen:
            mol = Chem.MolFromSmiles(s)
            seen[s] = mol is not None and parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == expected
        valid += seen[s]
    STATS[method] = {'decoded': len(sequences), 'complete': complete, 'valid_formula': valid,
                     'unique_strings': len(seen)}
    return _original_validate(sequences, scores, vocab, formula, method, limit)


sm.validate_candidates = validate_with_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--qids', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=4096)
    p.add_argument('--beam', type=int, default=512)
    p.add_argument('--sample-batch', type=int, default=4096)
    p.add_argument('--budget-seconds', type=float, default=760)
    a = p.parse_args()
    started = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 CUDA is required')
    wanted = set(json.loads(a.qids.read_text()))
    bench = pl.read_parquet(V13 / 'bench/b1.parquet').with_row_index('bench_row')
    table = bench.filter(pl.col('qid').is_in(list(wanted)))
    missing = sorted(wanted - set(table['qid'].to_list()))
    extra = None
    if missing:
        # Outside B1 (e180): same recipe; retrieval excludes base/identity rows and the truth's
        # metric-key equivalents only (no novelty cap), B1's eligibility rule with 160 tokens.
        from casmi.denovo.bench import eligibility
        from casmi.denovo.tokens import Vocab
        vocab0 = Vocab(tuple(json.loads((CORPUS / 'vocab.json').read_text())['tokens']))
        qs = (pl.read_parquet(ROOT / 'data/splits/queries.parquet').with_row_index('qid')
              .filter(pl.col('qid').is_in(missing)).rename({'key': 'metric_key'}))
        extra = eligibility(qs, vocab0, 160).with_columns(bench_row=pl.lit(None, pl.UInt32))
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    rows_all = list(table.iter_rows(named=True)) + (list(extra.iter_rows(named=True)) if extra is not None else [])
    todo = [r for r in rows_all if not (out / f'{r["qid"]}.json').exists()]
    if not todo:
        print('nothing to do'); return
    model, vocab, config = ev.load_generator(CHECKPOINT, CORPUS)
    arrays = Arrays(V13 / 'arrays')
    embeddings = np.load(CORPUS / 'embed/emb.f16.npy', mmap_mode='r')
    base = pl.read_parquet(CORPUS / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    identity = np.load(V13 / 'bench/identity_excluded.npy')
    truth_keys = pl.concat([pl.read_parquet(V13 / f'bench/{b}.parquet').select('metric_key')
                            for b in ('b1', 'b2')])['metric_key'].to_numpy().astype('S14')
    identity = identity | np.isin(arrays.keys, truth_keys) | (arrays.keys == b'')
    masks = np.load(V13 / 'bench/b1_excluded.packbits.npy', mmap_mode='r')
    queries = np.load(V13 / 'conditions/queries.npz')
    query_index = {int(q): i for i, q in enumerate(queries['qid'])}
    print(json.dumps({'todo': len(todo), 'init_seconds': time.monotonic() - started}), flush=True)
    for truth in todo:
        if time.monotonic() - started > a.budget_seconds:
            print('budget reached; resubmit to resume', flush=True)
            break
        qid = int(truth['qid'])
        begun = time.monotonic()
        STATS.clear()
        found, rows, sampled, beamed = [], np.empty(0, np.int64), [], []
        if truth['eligible']:
            cond = queries['condition'][query_index[qid]:query_index[qid] + 1]
            e = F.normalize(torch.as_tensor(cond, dtype=torch.float32, device='cuda'), dim=-1)
            if truth['bench_row'] is not None:
                permitted = ev.permitted_rows(base, identity, masks[truth['bench_row']])
            else:
                permitted = ev.permitted_rows(base, identity | (arrays.keys == truth['metric_key'].encode()))
            r, s = retrieve(e, embeddings, permitted, model.config.relatives)
            rows, scores = r[0], s[0]
            relative = ev.relative_context(rows, scores, arrays, embeddings) if len(rows) else {}
            counts = parse_formula(truth['formula'])
            c = GeneratorCondition(e, torch.as_tensor(heavy_counts(truth['formula'])[None], device='cuda'),
                                   torch.tensor([counts.get('H', 0)], device='cuda'),
                                   torch.tensor([formula_mass(counts)], device='cuda'), **relative)
            rng = torch.Generator(device='cuda').manual_seed(20261011 + qid)
            torch.cuda.synchronize(); t = time.monotonic()
            sampled = sm.sample(model, vocab, c, truth['formula'], n=RETAIN, draws=a.draws,
                                batch_size=a.sample_batch, rng=rng)
            torch.cuda.synchronize(); sample_s = time.monotonic() - t
            beamed = sm.beam_search(model, vocab, c, truth['formula'], n=RETAIN, width=a.beam)
            torch.cuda.synchronize(); beam_s = time.monotonic() - t - sample_s
            found = ev.ordered_union([sampled, beamed], limit=RETAIN)
        table_out = ev.product_table(qid, truth['formula'], found, [arrays.smiles(int(x)) for x in rows],
                                     {x.key: x.rank for x in beamed}, {x.key: x.rank for x in sampled})
        tmp = out / f'{qid}.tmp.parquet'
        table_out.write_parquet(tmp)
        tmp.replace(out / f'{qid}.parquet')
        record = {'qid': qid, 'eligible': bool(truth['eligible']), 'in_b1_bench': truth['bench_row'] is not None,
                  'unsupported_reason': truth.get('unsupported_reason'), 'n_products': len(found),
                  'n_sample_unique': len(sampled), 'n_beam_unique': len(beamed),
                  'relatives': [arrays.smiles(int(x)) for x in rows], 'stats': dict(STATS),
                  'seconds': time.monotonic() - begun,
                  **({'sample_seconds': sample_s, 'beam_seconds': beam_s} if truth['eligible'] else {})}
        (out / f'{qid}.json').write_text(json.dumps(record) + '\n')
        print(json.dumps({k: v for k, v in record.items() if k != 'relatives'}), flush=True)


if __name__ == '__main__':
    main()
