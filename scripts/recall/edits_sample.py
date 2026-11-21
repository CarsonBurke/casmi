"""A0 over today's served rosters (catalogue, edit products, writes, library rows) on a seeded sample of panel bags,
on the CPU: prepare, embed and read as the GPU job does (`casmi.inverse.embed`), then, per bag, the truth's rank
among the roster's catalogue rows and among all of its rows, and who the rows outranking it are: edit products, and
edit products of the truth's own seed (`edits_routes.py`, run on the roster branch between the embed and this read;
without its output the read stops there). Run with CUDA_VISIBLE_DEVICES= (no GPU outside mlq).

    edits_sample.py OUT_DIR [PER_POP=20] [SEED=0]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.inverse import embed

ROSTER = Path("data/roster/v2")
CKPT = Path("runs/inverse/guarded-w1-whole-source-v2/best.pt")
SPLITS = Path("data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits")
KS = (1, 25, 100, 500, 1000, 3000)
CATALOGUE, EDIT = embed.ORIGIN_BITS["catalogue"], embed.ORIGIN_BITS["edit"]


def main(out: Path, per_pop: int, seed: int) -> None:
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES="
    if not (out / "manifest.json").exists():
        rng = np.random.default_rng(seed)
        q = pl.read_parquet(ROSTER / "queries.parquet", columns=["qid", "pop"])
        qids = np.concatenate([rng.choice(q.filter(pl.col("pop") == p)["qid"].to_numpy(), per_pop, replace=False)
                               for p in ("enveda", "np")])
        embed.prepare(ROSTER, ["enveda", "np"], out, qids=qids, workers=4)
        embed.embed(out, CKPT, torch.device("cpu"), workers=4)
    if not (out / "routes.parquet").exists():
        sys.exit(f"next: PYTHONPATH=.worktrees/roster/src uv run python scripts/recall/edits_routes.py {out}")
    sys.argv = ["embed", "read", str(out), "--regime", "guarded, today's served rosters (CPU sample)",
                "--splits", str(SPLITS), "--workers", "2", "--outrankers"]
    embed.main()
    prep = json.loads((out / "prepare.json").read_text())
    edits = json.loads((ROSTER / "provenance/manifest.json").read_text())["edits"]
    print(f"provenance manifest sha256 {prep['provenance_manifest_sha256']} (edits {edits})")

    routes = pl.read_parquet(out / "routes.parquet").with_columns(pl.col("qid").cast(pl.UInt32))
    above = pl.read_parquet(out / "read_outrankers.parquet").join(
        routes.select("qid", "ik14", "truth_seed", "sibling"), on=["qid", "ik14"], how="left").with_columns(
        pl.col("truth_seed", "sibling").fill_null(False))
    who = above.group_by("qid").agg(
        above_edit=((pl.col("origins") & EDIT) != 0).sum(), above_only_edit=(pl.col("origins") == EDIT).sum(),
        above_truth_seed=pl.col("truth_seed").sum(), above_sibling=pl.col("sibling").sum())
    per = pl.read_parquet(out / "read_per_bag.parquet").join(who, on="qid", how="left").with_columns(
        pl.col("^above_.*$").fill_null(0)).with_columns(
        in_catalogue=pl.col("truth_in_roster") & ((pl.col("truth_origins") & CATALOGUE) != 0),
        catalogue_rank=1 + pl.col("mean_above_catalogue"), outrankers=pl.col("mean_rank") - 1)
    if (per["above_edit"] != per["mean_above_edit"]).any():
        raise ValueError("outranking rows disagree with the read's counts")
    share = {c: pl.when(pl.col("outrankers") > 0).then(pl.col(f"above_{c}") / pl.col("outrankers"))
             for c in ("edit", "only_edit", "truth_seed", "sibling")}
    per = per.with_columns(**{f"share_{c}": e for c, e in share.items()})
    per.write_parquet(out / "edits_per_bag.parquet")

    for (pop,), g in per.group_by("pop", maintain_order=True):
        print(f"{pop}: {g.height} bags, {int(g['truth_in_roster'].sum())} truths served, "
              f"{int(g['in_catalogue'].sum())} among catalogue rows; median rows {float(g['n'].median()):.0f} "
              f"(catalogue {float(g['n_catalogue'].median()):.0f}, edit only {float(g['n_only_edit'].median()):.0f})")
        for k in KS:
            cat = float((g["in_catalogue"] & (g["catalogue_rank"] <= k)).mean())
            full = float((g["truth_in_roster"] & (g["mean_rank"] <= k)).mean())
            print(f"  A0@{k}: catalogue rows {cat:.3f}  all rows {full:.3f}")
        mine = g.filter(pl.col("outrankers") > 0)
        print(f"  outrankers, pooled over bags: edit products {mine['above_edit'].sum() / mine['outrankers'].sum():.3f}"
              f" (edit only {mine['above_only_edit'].sum() / mine['outrankers'].sum():.3f}), of the truth's own seed "
              f"{mine['above_truth_seed'].sum() / mine['outrankers'].sum():.3f}, of a seed yielding the truth "
              f"{mine['above_sibling'].sum() / mine['outrankers'].sum():.3f}")
    with pl.Config(tbl_rows=50, tbl_cols=14, float_precision=3):
        print(per.select("pop", "qid", "truth_origins", "n_catalogue", "n_only_edit", "catalogue_rank", "mean_rank",
                         "share_edit", "share_only_edit", "share_truth_seed", "share_sibling").sort("pop", "mean_rank"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
