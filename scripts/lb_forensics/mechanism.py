"""Which candidates change places with the truth between W1, W1E (W1 + env prior) and A3 (production fit), and
what kind of candidate they are. Saved OOF ranked tables only; no model is run.

For every eval query and system: the truth's rank (expected ties), and the set of rivals scored above the truth.
A rival is described by its DB status (np = COCONUT/LOTUS member, pc = PubChem-only, gen = in no DB, i.e.
generated), whether the guided pass produced it, its env-prior scores (`env_seen`, `env_np_min`) and its
PubChem literature count. Contrasts: rivals above the truth in B but not in A ("promoted") and the reverse
("demoted"), per pool x class.

Also per query: the truth's own env scores and its literature percentile within the query's candidate list
(the share of candidates with more PubChem literature), for the popularity-reliance reading.

Writes data/tmp/lb_forensics_20261109/mech_query.parquet and mech_flips.parquet.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_forensics_20261109"
RANKED = {"W1": ROOT / "data/eval_v2g/ranked_v3frag_g_s2.parquet",
          "W1E": ROOT / "data/eval_v2g/ranked_v3frag_g_s2_env.parquet",
          "A3": ROOT / "data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet"}
ENV = ROOT / "data/tmp/w2_p1_20261022/scores/envprior_union.parquet"
POOL = ROOT / "data/eval_v2g/pool.parquet"
QUERIES = ROOT / "data/tmp/lb_forensics_20261109/rr.parquet"


def main() -> None:
    q = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"]).with_columns(pl.col("qid").cast(pl.Int64))
    pool = (pl.scan_parquet(POOL)
            .select(pl.col("qid").cast(pl.Int64), "ik14", "is_true", "in_pubchem", "in_coconut", "in_lotus",
                    "pc_literature", "guided", "generated", "guided_routes")
            .with_columns(
                kind=pl.when(pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)).then(pl.lit("np"))
                .when(pl.col("in_pubchem").fill_null(False)).then(pl.lit("pc")).otherwise(pl.lit("gen")),
                lit=pl.col("pc_literature").fill_null(0).cast(pl.Float64),
                guided=pl.col("guided").fill_null(False))
            .select("qid", "ik14", "is_true", "kind", "lit", "guided", "guided_routes")
            .collect())
    # Literature percentile of the truth within its candidate list.
    lit_pct = (pool.with_columns(t_lit=pl.col("lit").filter(pl.col("is_true")).first().over("qid"))
               .group_by("qid").agg(lit_above=(pl.col("lit") > pl.col("t_lit")).mean(), n=pl.len()))
    # Per system: the truth's score, then only rows at or above it (small), so no 41M-row multi-way join.
    sets = []
    for name, path in RANKED.items():
        r = pl.read_parquet(path, columns=["qid", "ik14", "is_true", "rank_score"]).with_columns(pl.col("qid").cast(pl.Int64))
        ts = r.filter(pl.col("is_true")).group_by("qid").agg(t=pl.col("rank_score").max())
        r = r.join(ts, on="qid").filter(~pl.col("is_true") & (pl.col("rank_score") >= pl.col("t")))
        sets.append(r.select("qid", "ik14", (pl.col("rank_score") > pl.col("t")).alias(f"ab_{name}"),
                             (pl.col("rank_score") == pl.col("t")).alias(f"tie_{name}")))
        del r
    above = sets[0]
    for o in sets[1:]:
        above = above.join(o, on=["qid", "ik14"], how="full", coalesce=True)
    above = above.with_columns(pl.col(f"{a}_{s}").fill_null(False) for a in ("ab", "tie") for s in RANKED)
    env = pl.read_parquet(ENV).with_columns(pl.col("qid").cast(pl.Int64))
    above = (above.join(pool.select("qid", "ik14", "kind", "lit", "guided", "guided_routes"), on=["qid", "ik14"], how="left")
             .join(env, on=["qid", "ik14"], how="left"))
    above.join(q, on="qid").write_parquet(OUT / "mech_flips.parquet")
    truth = (pool.filter(pl.col("is_true")).group_by("qid").agg(pl.col("kind").first(), pl.col("guided").first(),
                                                                 pl.col("guided_routes").first(), pl.col("lit").first())
             .join(env.join(pool.filter(pl.col("is_true")).select("qid", "ik14"), on=["qid", "ik14"]).drop("ik14"),
                   on="qid", how="left")
             .join(lit_pct, on="qid", how="left"))
    truth.join(q, on="qid").write_parquet(OUT / "mech_query.parquet")
    print(above.height, truth.height, flush=True)


if __name__ == "__main__":
    main()
