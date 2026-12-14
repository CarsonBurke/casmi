from __future__ import annotations

import json
import time

import numpy as np
import polars as pl

from casmi.models.generate import pipeline as gen_pipe
from casmi.pipeline.crossfit import ROOT, lb_calibrate, panel, roster

OUT = panel.RUNS / "c3_edit_reach"


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    ann = lb_calibrate.annotate_panel(table=table, mass_ok_only=True)
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "train_ik14s"])
    c3_np = (
        ann.filter((pl.col("class") == 3) & (pl.col("kind") == "np"))
        .join(table.select("bag", "query_mass"), on="bag", how="left")
        .join(struct.select("key", "smiles").unique("key"), on="key", how="left")
    )
    masses = c3_np.select(qid=pl.col("molecule_id"), query_mass=pl.col("query_mass"))
    c3_truth = c3_np.select(qid=pl.col("molecule_id"), key=pl.col("key"), smiles=pl.col("smiles")).drop_nulls("smiles")
    gen = gen_pipe.generate(masses, ppm=10.0, workers=4, c3_truth=c3_truth)
    truth = c3_np.select(qid=pl.col("molecule_id"), truth=pl.col("key"), fold=pl.col("fold"), cluster=pl.col("cluster"))
    truth_iks = (
        truth.join(struct.select("key", "train_ik14s"), left_on="truth", right_on="key", how="left")
        .select("qid", ik14=pl.concat_list("truth", "train_ik14s"))
        .explode("ik14")
        .drop_nulls("ik14")
        .filter(pl.col("ik14") != "")
        .unique()
    )
    hits = (
        gen.join(truth_iks, on=["qid", "ik14"], how="inner")
        .group_by("qid")
        .agg(edit_name=pl.col("edit_name").first(), seed_organisms=pl.col("seed_organisms").max(), seed_lit=pl.col("seed_literature").max())
    )
    counts = gen.group_by("qid").agg(n_gen=pl.len())
    summary_df = (
        truth.join(counts, on="qid", how="left")
        .join(hits, on="qid", how="left")
        .with_columns(n_gen=pl.col("n_gen").fill_null(0), reached=pl.col("edit_name").is_not_null())
    )
    summary_df.write_parquet(OUT / "absent_np_reach.parquet")
    gen.filter(pl.col("qid").is_in(c3_np.filter(pl.col("fold") == 0)["molecule_id"].to_list())).write_parquet(
        OUT / "absent_np_f0_candidates.parquet"
    )
    f0 = summary_df.filter(pl.col("fold") == 0)
    rep = {
        "n_bags": summary_df.height,
        "n_reached": int(summary_df["reached"].sum()),
        "reach_rate": float(summary_df["reached"].mean()),
        "f0_bags": f0.height,
        "f0_reached": int(f0["reached"].sum()),
        "f0_reach_rate": float(f0["reached"].mean()) if f0.height else 0.0,
        "n_gen_quantiles": [float(x) for x in np.quantile(summary_df["n_gen"].to_numpy(), [0.1, 0.25, 0.5, 0.75, 0.9])],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT / "summary.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
