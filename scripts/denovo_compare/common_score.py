"""Common-scorer readout: rank every method's proposals with one frozen inverse model.

    python scripts/denovo_compare/common_score.py prepare     # -> common/candidates.parquet (union, oracle formula)
    python -m casmi.inverse.score --ckpt runs/inverse/v3_mined8x/best.pt \
        --candidates .../common/candidates.parquet --out .../common/scores.parquet      # GPU, mlq
    python scripts/denovo_compare/common_score.py readout     # -> common/readout.json

The scorer is the production inverse (mined8x; trained without C2/C3 eval truths). Truth is never
inserted: a method whose proposals lack the truth scores RR 0. Ranking key: joint_mean.
RR@25 per query = 1/rank of the truth among (a) the method's own budget-K proposals, (b) the union of
all methods' budget-K proposals, ranked by the common score; 0 beyond rank 25.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108'
C = OUT / 'common'
SCORE = 'joint_mean'


def prepare(_):
    RDLogger.DisableLog('rdApp.*')
    C.mkdir(exist_ok=True)
    panel = pl.read_parquet(OUT / 'panel.parquet').select('qid', 'formula')
    props = (pl.read_parquet(OUT / 'proposals.parquet').filter(pl.col('metric_key').is_not_null())
             .unique(['qid', 'metric_key'], keep='first', maintain_order=True).select('qid', 'smiles', 'metric_key'))
    props = props.with_columns(ik14=pl.Series([Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in props['smiles']]))
    cands = (props.join(panel, on='qid').unique(['qid', 'ik14'], keep='first', maintain_order=True)
             .with_columns(pl.col('qid').cast(pl.UInt32)).sort('qid'))
    cands.select('qid', 'ik14', 'smiles', 'formula', 'metric_key').write_parquet(C / 'candidates.parquet')
    print(cands.height)


def readout(_):
    panel = pl.read_parquet(OUT / 'panel.parquet')
    truth = dict(zip(panel['qid'].to_list(), panel['truth_key'].to_list()))
    cands = pl.read_parquet(C / 'candidates.parquet').with_columns(pl.col('qid').cast(pl.Int64))
    scores = pl.read_parquet(C / 'scores.parquet').with_columns(pl.col('qid').cast(pl.Int64))
    key_score = cands.join(scores.select('qid', 'ik14', SCORE), on=['qid', 'ik14']).group_by('qid', 'metric_key').agg(pl.col(SCORE).max())
    props = (pl.read_parquet(OUT / 'proposals.parquet').filter(pl.col('metric_key').is_not_null())
             .join(key_score, on=['qid', 'metric_key'], how='left'))

    def rr(frame: pl.DataFrame) -> dict[int, float]:
        out = {}
        for (qid,), g in frame.group_by('qid'):
            g = g.unique('metric_key').sort(SCORE, descending=True, nulls_last=True)
            keys = g['metric_key'].to_list()
            r = keys.index(truth[qid]) + 1 if truth[qid] in keys else 0
            out[qid] = 1 / r if 0 < r <= 25 else 0.0
        return out

    result = {}
    for pname, col in (('A_novel', 'in_a'), ('B_standard', 'in_b')):
        qids = panel.filter(pl.col(col))['qid'].to_list()
        sub = props.filter(pl.col('qid').is_in(qids))
        res = {}
        for (m, k), g in sub.group_by('method', 'budget'):
            r = rr(g)
            res[f'{m}@{k}'] = sum(r.get(q, 0.0) for q in qids) / len(qids)
        for k in sorted(sub['budget'].unique().to_list()):
            g = sub.filter(pl.col('budget') == k)
            r = rr(g)
            res[f'union_all@{k}'] = sum(r.get(q, 0.0) for q in qids) / len(qids)
            r = rr(g.filter(pl.col('method').str.starts_with('edit')))
            res[f'union_edit@{k}'] = sum(r.get(q, 0.0) for q in qids) / len(qids)
        result[pname] = dict(sorted(res.items()))
    (C / 'readout.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest='cmd', required=True)
    sp.add_parser('prepare'); sp.add_parser('readout')
    a = p.parse_args()
    {'prepare': prepare, 'readout': readout}[a.cmd](a)


if __name__ == '__main__':
    main()
