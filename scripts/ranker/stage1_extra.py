"""Stage 1's score as a stage-2 component (lead, lost-25 (b)): per shortlist row, W1's guided stage-1 rank_score
(`STAGE_ONE`, out of fold on random query folds; ABLATIONS, stage-1 audit: no family-sibling inflation in any cell)
as `s1`, and its value with the truths' NP annotations cleared as `s1@non_np` (the cleared copies' value: `lab.COPY`).

The stage-1 table scores the whole candidate pool (41.5M rows); only the 1.37M shortlist rows are read, by a
streamed semi-join, so the pool is never materialised. Checked against bench's own stage-1 column on the same rows.

    scripts/host/cpujob --mem 2G --threads 4 --name ranker-stage1-extra -- \
        uv run python scripts/ranker/stage1_extra.py
    lab.py variant stage1 --extra data/tmp/ranker_20261121/stage1/stage1.parquet
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

STAGE_ONE = lab.DATA / "eval_v2g/ranked_v3_frag_hn_nosid.parquet"
OUT = lab.LAB / "stage1/stage1.parquet"


def main() -> None:
    rows = pl.read_parquet(lab.LAB / "rows_full.parquet", columns=["qid", "ik14"])
    s1 = (pl.scan_parquet(STAGE_ONE)
          .join(rows.lazy(), on=["qid", "ik14"], how="semi")
          .select("qid", "ik14", s1="rank_score", **{"s1" + lab.COPY: "rank_score_non_np"})
          .collect(engine="streaming"))
    assert not s1.select(pl.struct("qid", "ik14").is_duplicated().any()).item(), "(qid, ik14) not unique in stage 1"
    got = rows.join(s1, on=["qid", "ik14"], how="left", maintain_order="left")
    bench = lab.scores_of("stage1")  # bench's stage-1 column on the same rows
    on = ~np.isnan(bench)
    s = got["s1"].to_numpy()
    assert got["s1"].null_count() == 0 and np.allclose(s[on], bench[on], rtol=0, atol=1e-6), "stage 1 != bench's"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s1.write_parquet(OUT)
    diff = (got["s1"] - got["s1" + lab.COPY]).abs()
    print(f"{s1.height} rows of {rows.height}; bench rows checked {int(on.sum())}; "
          f"rows whose cleared value differs {int((diff > 0).sum())} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
