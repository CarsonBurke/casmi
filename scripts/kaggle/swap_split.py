"""Split the gap between two reads of S2o-nbL against .510's stage 2: omni-full's model-level read (about +.010 at its
board mix) and kaggle's release-harness read (+.017 eval-uniform, +.024 at the posterior mix), one factor at a time
on the same 2,750 bench v3 dev queries.

Per query, three measurements of each stage 2 (W1's own score fused with 2q, `stage2_q`; S2o-nbL out of fold + 2q):
  - shortlist: omni-full's metric (`casmi.bench query_rr` over the shortlist rows, scorer-key aliases collapsed), as
    `chain5_pairs.py` reads it;
  - released, no inserts: writer's rebuild of the issued top 25 without c2's writes (`rr_s2o_2q_no_insert`; for W1,
    Astra's issued weight-2 list `issued_two` in `lb_power`);
  - released with inserts: writer's `rr_s2o_release` against the exact .510 replay.
Two out-of-fold fits of S2o-nbL exist: omni-full's readout arm (`readout.oof_scores`, what `chain5_pairs.py`
reads) and the shipped recipe's (`ship/parity_nbl_dev.parquet` `score_oof_2q`, what writer's rebuild reads).
Each factor is the change in the S2o-nbL - stage2_q delta when one measurement or weighting changes. The model factor
(W1's boosters against omni-full's stage2_q) is checked first: bench's `stage2_q` is `weight2_score` from the same eval
lists the .510 replay issues from, so it should be zero.

Run from the omni-full worktree (its `scripts/omni` and src):
    cd .worktrees/omni-full && uv run python ../kaggle/scripts/kaggle/swap_split.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, "scripts/omni")
import readout as ro  # noqa: E402
import regime as R  # noqa: E402

from casmi.bench.__main__ import query_rr  # noqa: E402

KAGGLE = Path(__file__).resolve().parent
sys.path.insert(0, str(KAGGLE))
from lb_power import DATA, load  # noqa: E402

WRITER = DATA / "tmp/writer_20261121/s2o_slotfill/per_query.parquet"
SHIP_OOF = DATA / "tmp/omnifull_20261120/ship/parity_nbl_dev.parquet"  # the shipped recipe's OOF, which writer reads
CLASS_SHARE = {"C1": .22, "C2": .55, "C3": .19}  # omni-full's board mix (chain5_pairs.py)
POSTERIOR = {"e180": .14, "pub": .43, "np": .43}
ARMS = ("S2o-nbL", "S2o-lm", "S2o")


def weights(pool: np.ndarray, cls: np.ndarray) -> dict[str, np.ndarray]:
    """Query weights per mix: omni-full's class mix (classes pooled over pools by count), eval-uniform, the posterior
    pool mix, and each pool alone."""
    out = {"omni_class_mix": np.zeros(len(pool)), "eval_uniform": np.full(len(pool), 1 / len(pool)),
           "posterior": np.zeros(len(pool))}
    total = sum(CLASS_SHARE.values())
    for c, s in CLASS_SHARE.items():
        m = cls == c
        out["omni_class_mix"][m] = s / total / m.sum()
    for p, s in POSTERIOR.items():
        m = pool == p
        out["posterior"][m] = s / m.sum()
        out[p] = m / m.sum()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261121/swap_split")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t = R.Table()
    scores = {"stage2_q": np.where(t.on, t.b.rows["stage2_q"], np.nan),
              "release": np.where(np.isfinite(t.b.rows["release"]), t.b.rows["release"], np.nan)}
    for arm in ARMS:
        scores[arm] = ro.fuse_q(t.b, ro.to_bench(t.b, ro.oof_scores(arm, "omni-kin2"), t.listed, t.idx))
    ship = pl.read_parquet(SHIP_OOF, columns=["qid", "ik14", "score_oof_2q"])
    assert pl.read_parquet(ro.assemble("omni-kin2"), columns=["qid", "ik14"]).equals(ship.select("qid", "ik14"))
    scores["S2o-nbL_ship"] = ro.to_bench(t.b, ship["score_oof_2q"].to_numpy(), t.listed, t.idx)
    bench = query_rr(t.b, scores, "all").select(
        qid=pl.col("query_id").cast(pl.UInt32), stratum="stratum",
        **{f"sl_{k}": k for k in scores})

    df, _ = load()
    writer = pl.read_parquet(WRITER).select(
        qid=pl.col("query_id").cast(pl.UInt32), w1_release="rr_w1_release", s2o_release="rr_s2o_release",
        s2o_no_insert="rr_s2o_2q_no_insert")
    frame = (df.select("qid", "pool", "cls", "rel510", w1_no_insert="c2")
             .join(writer, on="qid", validate="1:1").join(bench, on="qid", validate="1:1"))
    # Astra's response matrix lacks one query's issued weight-2 list; it is dropped from every delta alike.
    dropped = frame.filter(pl.col("w1_no_insert").is_null())["qid"].to_list()
    frame = frame.drop_nulls()
    assert frame.height == 2750 - len(dropped) and len(dropped) <= 1, dropped

    checks = {
        "bench release == .510 replay": float(np.isclose(frame["sl_release"], frame["rel510"]).mean()),
        "writer W1 release == .510 replay": float(np.isclose(frame["w1_release"], frame["rel510"]).mean()),
        "dropped_qids": dropped,
    }
    f = {c: frame[c].to_numpy() for c in frame.columns if c not in ("qid", "pool", "cls", "stratum")}
    # Deltas, S2o-nbL minus W1's stage 2, under each measurement.
    deltas = {
        "shortlist (omni-full)": f["sl_S2o-nbL"] - f["sl_stage2_q"],
        "shortlist, shipped-recipe OOF": f["sl_S2o-nbL_ship"] - f["sl_stage2_q"],
        "released, no inserts": f["s2o_no_insert"] - f["w1_no_insert"],
        "released + inserts (kaggle)": f["s2o_release"] - f["w1_release"],
        "chain: S2o-lm - stage2_q": f["sl_S2o-lm"] - f["sl_stage2_q"],
        "chain: S2o-nbL - S2o-lm": f["sl_S2o-nbL"] - f["sl_S2o-lm"],
        "S2o - stage2_q": f["sl_S2o"] - f["sl_stage2_q"],
        "measure, W1: released no inserts - shortlist": f["w1_no_insert"] - f["sl_stage2_q"],
        "fit, S2o-nbL: shipped-recipe OOF - readout OOF (shortlist)": f["sl_S2o-nbL_ship"] - f["sl_S2o-nbL"],
        "measure, S2o-nbL: released no inserts - shortlist (shipped OOF)": f["s2o_no_insert"] - f["sl_S2o-nbL_ship"],
        "inserts, W1": f["w1_release"] - f["w1_no_insert"],
        "inserts, S2o-nbL": f["s2o_release"] - f["s2o_no_insert"],
    }
    w = weights(frame["pool"].to_numpy(), frame["cls"].to_numpy())
    rows = []
    for name, d in deltas.items():
        row = {"delta": name}
        for mix, wt in w.items():
            mean = float(wt @ d)
            se = float(np.sqrt(np.sum(wt**2 * (d - mean) ** 2)))
            row[mix] = mean
            row[f"{mix}_se"] = se
        rows.append(row)
    table = pl.DataFrame(rows)
    table.write_csv(args.out / "split.csv")
    cells = (frame.with_columns(**{k: pl.Series(v) for k, v in deltas.items()})
             .group_by("pool", "cls").agg(pl.len().alias("n"), *[pl.col(k).mean() for k in deltas]).sort("pool", "cls"))
    cells.write_csv(args.out / "cells.csv")
    frame.write_parquet(args.out / "per_query.parquet")
    (args.out / "checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    print(json.dumps(checks, indent=1))
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=260, float_precision=4, fmt_str_lengths=50):
        print(table.select("delta", "omni_class_mix", "eval_uniform", "posterior", "pub", "np", "e180",
                           "omni_class_mix_se", "posterior_se"))
        print(cells.select("pool", "cls", "n", "shortlist (omni-full)", "released, no inserts",
                           "released + inserts (kaggle)"))


if __name__ == "__main__":
    main()
