"""Project exposed native out-of-fold predictions. No answers or full-population scores."""

import polars as pl

from casmi import usage

from .v13_domain_data import BASE, ROOT, publish, query, sha

if __name__ == "__main__":
    with usage.Scope() as scope:
        source = BASE / "ranked_v3_frag_hn_nosid.parquet"
        out = ROOT / "fold.parquet"
        t = (
            pl.scan_parquet(source)
            .select("qid", "ik14", "rank_score")
            .filter(pl.col("qid").is_in(query()["qid"].implode()))
        )
        t.sink_parquet(out, row_group_size=65536)
        assert pl.scan_parquet(out).select(pl.len()).collect().item() == 4820758
    publish(ROOT / "fold.json", scope, source=sha(source), code=sha(__file__), fold=sha(out))
