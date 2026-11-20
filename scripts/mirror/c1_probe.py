"""How W1's Stage 2 responds to a C1 truth's library similarity, above and below the .95 its training never saw.

    PYTHONPATH=src python scripts/mirror/c1_probe.py OUT_DIR

The split's mirror rule (`c1_mirrors`: same mol, entropy similarity >= .95) uses the library feature's own similarity,
so no eval truth has lib_sim_max >= .95 (max .944) while 90 non-truth rows do: W1 was fit on a library-similarity
distribution truncated at .95 for truths. Each C1 query's truth rows get lib_sim_max = lib_sim_mean = lib_frag_max = v
(lib_n at least 1), everything else as served (`c1_rescore.py`'s served arm), and are scored with W1's out-of-fold
boosters; then each of the three alone at v (the others as served). Writes probe.parquet (qid, pool, arm, rr,
rr_non_np; arm "served", "<v>" for all three, "<feature>@<v>" for one) and probe.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.queries import read_queries
from casmi.rank import KEYS, aligned, score_oof

sys.path.insert(0, str(Path(__file__).parent))
from c1_rescore import SPLITS, WORKERS, as_rows, stage2_base, w1_stage2  # noqa: E402

GRID = (0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1.0)
FEATURES = ("lib_sim_max", "lib_sim_mean", "lib_frag_max")


def main() -> None:
    out = Path(sys.argv[1])
    with usage.Scope() as scope:
        q = read_queries(SPLITS / "queries.parquet")
        c1 = q.filter(pl.col("cls") == "C1")
        c1_ids = c1["qid"].cast(pl.UInt32)
        _, base, _ = stage2_base(c1_ids)
        boosters, folds = w1_stage2()
        c = aligned(aligned(base, pl.read_parquet(out / "lib_served.parquet")),
                    pl.read_parquet(out / "ana_served.parquet").join(base.select(KEYS), on=KEYS))
        rows = [as_rows(c.select(*KEYS, "is_true").with_columns(
            pl.Series("rank_score", s), pl.Series("rank_score_non_np", n)), "served")
            for s, n in [score_oof(c, boosters, fold_map=folds, num_threads=WORKERS)]]
        t = pl.col("is_true")
        for features, name in [(FEATURES, "{v:g}"), *[((f,), f + "@{v:g}") for f in FEATURES]]:
            for v in GRID:
                cv = c.with_columns(*[pl.when(t).then(pl.lit(v, pl.Float64)).otherwise(pl.col(f)).alias(f) for f in features],
                                    pl.when(t).then(pl.max_horizontal(pl.col("lib_n").fill_null(0), pl.lit(1)).cast(pl.UInt32))
                                    .otherwise(pl.col("lib_n")).alias("lib_n"))
                s, n = score_oof(cv, boosters, fold_map=folds, num_threads=WORKERS)
                rows.append(as_rows(cv.select(*KEYS, "is_true").with_columns(
                    pl.Series("rank_score", s), pl.Series("rank_score_non_np", n)), name.format(v=v)))
        probe = pl.concat(rows).join(c1.select(pl.col("qid").cast(pl.UInt32), "pool"), on="qid")
        probe.write_parquet(out / "probe.parquet")
        summary = probe.group_by("pool", "arm").agg(pl.len(), pl.col("rr").mean(), pl.col("rr_non_np").mean()).sort("pool", "arm")
    report = {"rr": summary.to_dicts(), "usage": scope.report()}
    (out / "probe.json").write_text(json.dumps(report, indent=1, default=str))
    pl.Config.set_tbl_rows(40)
    print(summary)
    print(json.dumps(report["usage"]))


if __name__ == "__main__":
    main()
