"""np's shortlist rescored by W1's v3_frag under timstof with each spectrum's embedding shifted by a vector from
`token_shift.py` (ABLATIONS 2026-11-22, the structure-or-calibration entry): how much of np's qtof - timstof gain a
query-independent shift recovers (u_other: e180 and pub's mean; u_np: np's own mean; u_e180_matched: e180's at np's
spectrum statistics), and how much a statistics-predicted per-spectrum shift does (stats_map). "full" adds each
spectrum's own qtof - timstof shift, so it must reproduce qtof: the parity check, asserted before anything is read.

The shift enters through `encode_query_spectra`, which `score_joint` encodes with, so the molecule tower, collation and
reductions are exactly the rescore's (token_rescore.py). The shifted embedding is not renormalised: the score is
linear in it, and "full" lands exactly on qtof's unit embedding.
usage: token_counterfactual.py SHIFT_DIR OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

import casmi.inverse.score as score
from casmi import usage
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

D = Path("/home/marvin/Documents/repositories/casmi/data")
CKPT = D.parent / "runs/inverse/v3_frag/best.pt"
ROSTER = D / "tmp/inverse2_20261121/shortlist/roster.parquet"
TOKEN = D / "tmp/kaggle_20261122/token/scores.parquet"
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
SHIFTS = ("full", "u_other", "u_np", "u_e180_matched", "stats_map")


def rr25(frame: pl.DataFrame, col: str) -> pl.DataFrame:
    best = frame.group_by("qid").agg(t=pl.col(col).filter("is_true").max())
    return (frame.join(best, on="qid").group_by("qid")
            .agg(rank=(pl.col(col) > pl.col("t")).sum() + 1, listed=pl.col("t").is_not_null().first())
            .select("qid", pl.when(pl.col("listed") & (pl.col("rank") <= 25)).then(1 / pl.col("rank"))
                    .otherwise(0.0).alias(col)))


if __name__ == "__main__":
    shift_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    shifts = np.load(shift_dir / "shifts.npz")
    row_of = {int(s): k for k, s in enumerate(shifts["spec_ids"])}
    roster = pl.read_parquet(ROSTER)
    pool = pl.read_parquet(POOL, columns=["is_true"])[np.load(POOL_ROW)]
    pools = pl.read_parquet(QUERIES, columns=["qid", "pool", "family"]).with_columns(pl.col("qid").cast(pl.UInt32))
    rows = roster.with_columns(pool["is_true"]).join(pools, on="qid", how="left", maintain_order="left")
    keep = (rows["pool"] == "np").to_numpy()
    cands = roster.filter(pl.Series(keep))
    queries = read_queries(D / "splits/queries.parquet").with_columns(pl.col("qid").cast(pl.UInt32)).filter(
        pl.col("qid").is_in(cands["qid"].unique().implode())).select("qid", "spectra")
    device = torch.device("cuda")
    model, cfg = score.load_inverse(CKPT, device, "unknown", domain="timstof")
    store = SpectrumStore()
    original = score.encode_query_spectra
    current = {"shift": None}

    def shifted(model_, spectra_, ids, *args, **kwargs):
        emb, *rest = original(model_, spectra_, ids, *args, **kwargs)
        if current["shift"] is not None:
            add = current["shift"][[row_of[int(s)] for s in ids]]
            emb = emb + torch.from_numpy(np.ascontiguousarray(add)).to(emb.device, emb.dtype)
        return (emb, *rest)

    score.encode_query_spectra = shifted
    stored = pl.read_parquet(TOKEN, columns=["inv_mean_timstof", "inv_mean_qtof"]).filter(pl.Series(keep))
    frame = rows.filter(pl.Series(keep)).select("qid", "ik14", "is_true", "family").with_columns(
        stored["inv_mean_timstof"].alias("stored_timstof"), stored["inv_mean_qtof"].alias("stored_qtof"))
    with usage.Scope(whole=True) as scope:
        for name in ("none", *SHIFTS):
            current["shift"] = None if name == "none" else shifts[name]
            s = score.score_joint(model, cfg, cands, queries, store, device, 4)
            assert s.select("qid", "ik14").equals(cands.select("qid", "ik14"))
            frame = frame.with_columns(s["inv_mean"].alias(name))
            print(name, flush=True)
    score.encode_query_spectra = original
    parity = {"none_vs_stored_timstof": float((frame["none"] - frame["stored_timstof"]).abs().max()),
              "full_vs_stored_qtof": float((frame["full"] - frame["stored_qtof"]).abs().max())}
    print("parity", parity, flush=True)
    rr = rr25(frame, "none")
    for c in (*SHIFTS, "stored_qtof", "stored_timstof"):
        rr = rr.join(rr25(frame, c), on="qid")
    gain = float((rr["full"] - rr["none"]).mean())
    report = {"parity_max_abs": parity, "rr25": {c: round(float(rr[c].mean()), 4) for c in rr.columns[1:]},
              "share_of_full_gain": {c: round(float((rr[c] - rr["none"]).mean()) / gain, 4) for c in SHIFTS},
              "queries": rr.height}
    # family bootstrap of each share
    fam = frame.group_by("qid").agg(pl.col("family").first())
    rr = rr.join(fam, on="qid")
    rng = np.random.default_rng(0)
    families = rr["family"].unique().to_numpy()
    groups = {f: g for (f,), g in rr.group_by("family")}
    boot = {c: [] for c in SHIFTS}
    for _ in range(1000):
        pick = pl.concat([groups[f] for f in rng.choice(families, len(families))])
        g = float((pick["full"] - pick["none"]).mean())
        for c in SHIFTS:
            boot[c].append(float((pick[c] - pick["none"]).mean()) / g)
    report["share_ci90"] = {c: [round(float(v), 4) for v in np.quantile(boot[c], [.05, .95])] for c in SHIFTS}
    report["usage"] = scope.report()
    frame.write_parquet(out / "scores.parquet")
    (out / "counterfactual.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)
    # the rescore's own batching noise is up to .08 (score SD about 10); RR must agree too
    rr_gap = max(abs(report["rr25"]["full"] - report["rr25"]["stored_qtof"]),
                 abs(report["rr25"]["none"] - report["rr25"]["stored_timstof"]))
    if parity["full_vs_stored_qtof"] > 0.25 or parity["none_vs_stored_timstof"] > 0.25 or rr_gap > 0.01:
        raise SystemExit(f"parity failed ({parity}, RR gap {rr_gap:.4f}): the shifted rescore does not reproduce "
                         "the token rescore")
