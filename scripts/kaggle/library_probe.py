"""Size the rows_library probe against the hidden C1 share (CPU only, archived eval reads).

The row mask keeps .510's lists at their positions and replaces every answer without a library reference with a
placeholder, so its score is the board's C1 credit under .510: c * RR510_C1 (eval: a truth has a library reference
exactly when it is C1, 176 of 176). The board's C1 share c is confounded with how hard hidden C1 is: the old libonly
submission (board .151) reads c * RR_libonly_C1, and eval's pub C1 (libonly .600) and np C1 (.922) give c = .25 and
.16 from that one number. .510 separates the two types far less (.794 against .923), so rows_library read beside
libonly identifies both c and the C1 mix m (pub-like share of hidden C1):

    libonly      = c * (m * L_pub + (1 - m) * L_np) + n_lo
    rows_library = c * (m * R_pub + (1 - m) * R_np)

(n_lo: libonly's credit outside C1, .0003-.002 on eval). For C1 = .16 / .20 / .25 this reports rows_library's
prediction (m from the libonly anchor at each c), its board SD alone and given the libonly read (per-query covariance
of .510 and libonly RR within C1, eval moments), the separation of the three hypotheses in those SDs, and the lead's
query-mask alternative (answer only queries whose .510 head has a library reference) for comparison.

    python scripts/kaggle/library_probe.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ASTRA = DATA / "tmp/toys_20261119/astra"
N_BOARD = 133
LIBONLY_BOARD = 0.151
SHARES = (0.16, 0.20, 0.25)


def load() -> pl.DataFrame:
    responses = pl.read_parquet(ASTRA / "challenge_c2_attribution/responses.parquet", columns=["qid", "pool", "cls", "libonly"])
    rr = pl.read_parquet(ASTRA / "challenge_native_sim/binding/joint_incumbents_2750/queried.parquet", columns=["qid", "rr510"])
    roster = pl.read_parquet(ASTRA / "challenge_native_sim/binding/roster_base.parquet", columns=["qid", "ik14", "old_rank"])
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet", columns=["qid", "ik14", "source", "in_library"])
    library = (rows.filter(pl.col("source") == "listed").group_by("qid", "ik14")
               .agg(pl.col("in_library").fill_null(False).any()))
    head = (roster.filter(pl.col("old_rank") == 1).join(library, on=["qid", "ik14"], how="left")
            .select("qid", head_library=pl.col("in_library").fill_null(False)))
    df = (responses.join(rr.with_columns(pl.col("qid").cast(responses["qid"].dtype)), on="qid", validate="1:1")
          .join(head.with_columns(pl.col("qid").cast(responses["qid"].dtype)), on="qid", how="left", validate="1:1")
          .with_columns(pl.col("head_library").fill_null(False)))
    assert df.height == 2749
    return df


def moments(x: pl.DataFrame) -> dict[str, float]:
    """Per-query first and second moments of .510 and libonly RR over a set of eval queries."""
    r, lo = x["rr510"].to_numpy(), x["libonly"].to_numpy()
    return {"n": x.height, "R": r.mean(), "L": lo.mean(), "RR": (r * r).mean(), "LL": (lo * lo).mean(), "RL": (r * lo).mean()}


def hypothesis(c: float, pub: dict, npc: dict, n_lo: float) -> dict:
    """rows_library under C1 share c with the C1 mix m fixed by the libonly anchor; the board's per-query moments are
    the mixture's (c * (m * pub + (1 - m) * np) for C1 queries, zero elsewhere for both probes)."""
    m = ((LIBONLY_BOARD - n_lo) / c - npc["L"]) / (pub["L"] - npc["L"])
    feasible = 0.0 <= m <= 1.0
    m = min(max(m, 0.0), 1.0)
    mix = {k: m * pub[k] + (1 - m) * npc[k] for k in ("R", "L", "RR", "LL", "RL")}
    mean_r, mean_l = c * mix["R"], c * mix["L"]
    var_r = c * mix["RR"] - mean_r**2
    var_l = c * mix["LL"] - mean_l**2
    cov = c * mix["RL"] - mean_r * mean_l
    return {"c1": c, "pub_like_share_m": m, "anchor_feasible": feasible, "rows_library": mean_r,
            "libonly_implied": mean_l + n_lo, "sd": float(np.sqrt(var_r / N_BOARD)),
            "sd_given_libonly": float(np.sqrt((var_r - cov**2 / var_l) / N_BOARD)), "corr_with_libonly": cov / np.sqrt(var_r * var_l)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/population/library_probe.json")
    args = ap.parse_args()
    df = load()
    pub = moments(df.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C1")))
    npc = moments(df.filter((pl.col("pool") == "np") & (pl.col("cls") == "C1")))
    non_c1 = df.filter(pl.col("cls") != "C1")
    n_lo = float(non_c1.filter(pl.col("pool") == "pub")["libonly"].mean() * (1 - max(SHARES)))  # pub-like non-C1, upper end
    hyps = [hypothesis(c, pub, npc, n_lo) for c in SHARES]
    separation = {f"{a['c1']}-{b['c1']}": {"alone_z": abs(a["rows_library"] - b["rows_library"]) / np.hypot(a["sd"], b["sd"]),
                                           "given_libonly_z": abs(a["rows_library"] - b["rows_library"])
                                           / np.hypot(a["sd_given_libonly"], b["sd_given_libonly"])}
                  for a, b in combinations(hyps, 2)}
    # The query-mask alternative: .510's full lists where its head has a library reference. Its non-C1 queries add
    # credit that depends on the rest of the hidden mix; eval's pub mix stands in for it.
    pub_all = df.filter(pl.col("pool") == "pub")
    by = pub_all.group_by("cls").agg(head_lib=pl.col("head_library").mean(),
                                     credit=(pl.col("rr510") * pl.col("head_library")).mean(), rr=pl.col("rr510").mean())
    query_mask = {"pub_by_class": by.sort("cls").to_dicts(),
                  "non_c1_leak_per_unit_share": float(pub_all.filter(pl.col("cls") != "C1")
                                                      .select((pl.col("rr510") * pl.col("head_library")).mean()).item()),
                  "c1_credit_kept_share": {name: float(x.filter(pl.col("cls") == "C1")
                                                       .select((pl.col("rr510") * pl.col("head_library")).sum()).item()
                                                       / x.filter(pl.col("cls") == "C1")["rr510"].sum())
                                           for name, x in (("pub", pub_all), ("np", df.filter(pl.col("pool") == "np")))}}
    out = {"eval_c1": {"pub": pub, "np": npc}, "libonly_non_c1_credit": n_lo, "hypotheses": hyps,
           "separation": separation, "query_mask_alternative": query_mask}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
