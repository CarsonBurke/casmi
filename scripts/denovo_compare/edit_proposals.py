"""Edit-based proposals for the panel queries, truth-blind, in the production pipeline's own order.

E_gen  production NP-seeded edits + spectrum-guided edits (data/eval_v2g/pool.parquet rows with
       `generated` or `guided`), restricted to the oracle formula, ordered by the production
       stage-1 `rank_score` (ranked_v3_frag_hn_nosid; inverse+forward+priors), top 1000.
E_chim chimera one-site repair (Nov 7 fresh rerun, policy m01_299), oracle formula, ordered by its
       native rule (min source seed rank, ik14), at most 299 per query.

Truth enters only through the frozen `is_true` label column, kept for scoring and never for order.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108'
LIMIT = 1000


def main():
    panel = pl.read_parquet(OUT / 'panel.parquet').select('qid', 'formula')
    qids = panel['qid'].cast(pl.UInt32).to_list()
    pool = (pl.scan_parquet(ROOT / 'data/eval_v2g/pool.parquet')
            .filter(pl.col('qid').is_in(qids), pl.col('generated') | pl.col('guided'))
            .select('qid', 'ik14', 'smiles', 'formula', 'generated', 'guided', 'edit_kind', 'guided_kind',
                    'n_routes', 'is_true'))
    ranked = (pl.scan_parquet(ROOT / 'data/eval_v2g/ranked_v3_frag_hn_nosid.parquet')
              .filter(pl.col('qid').is_in(qids)).select('qid', 'ik14', 'rank_score'))
    gen = (pool.join(ranked, on=['qid', 'ik14'], how='left')
           .with_columns(pl.col('qid').cast(pl.Int64))
           .join(panel.lazy().rename({'formula': 'oracle_formula'}), on='qid')
           .collect(engine='streaming'))
    n_all = gen.group_by('qid').len().rename({'len': 'n_generated_any_formula'})
    gen = (gen.filter(pl.col('formula') == pl.col('oracle_formula'))
           .sort(['qid', 'rank_score', 'ik14'], descending=[False, True, False], nulls_last=True)
           .with_columns(rank=pl.int_range(1, pl.len() + 1).over('qid'))
           .filter(pl.col('rank') <= LIMIT))
    gen.write_parquet(OUT / 'edit_gen_proposals.parquet')
    n_all.write_parquet(OUT / 'edit_gen_counts.parquet')
    base = ROOT / 'data/tmp/refactor_20261107/chimera_one_site/c3/m01_299'
    chim = (pl.read_parquet(base / 'new_rows.parquet').with_columns(pl.col('qid').cast(pl.Int64))
            .join(pl.read_parquet(base / 'provenance.parquet').select(pl.col('qid').cast(pl.Int64), 'ik14', 'metric_key', 'seed_rank'),
                  on=['qid', 'ik14'], how='left')
            .join(panel.rename({'formula': 'oracle_formula'}), on='qid')
            .filter(pl.col('formula') == pl.col('oracle_formula'))
            .sort(['qid', 'seed_rank', 'ik14', 'smiles'])
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over('qid')))
    chim.write_parquet(OUT / 'edit_chim_proposals.parquet')
    print(gen.group_by('qid').len()['len'].describe(), chim.group_by('qid').len()['len'].describe())


if __name__ == '__main__':
    main()
