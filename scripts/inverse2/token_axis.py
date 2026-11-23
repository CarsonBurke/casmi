"""The token's common shift u as a candidate-side axis (the structure-or-calibration record, the lead's addition): a
shift u common to every spectrum embedding reorders candidates by a(c) = scale * <z_mol(c), u>, the same in every
query. This rescores the whole roster (every pool) with W1's v3_frag under timstof, with no shift and with each
constant u added to every spectrum embedding, through `score_joint`'s own path (as `token_counterfactual.py`). The
score is linear in the unnormalised embedding, so shifted minus unshifted is a(c), and a structure's a must agree
across the queries it is listed on (asserted within the rescore's noise).

u: u_other (e180 and pub's mean per-query shift), u_np, u_e180, u_pub, recomputed from token_shift's embeddings.
AUC of a(c), high = lifted by qtof: e180 training structure (exact member), corpus origin (`in_library`) against
catalogue (neither in the library nor generated), truth against decoys by pool. Pooled, and the mean within query
(families resampled); the timstof score's own truth AUC as the reference.
usage: token_axis.py SHIFT_DIR OUT_DIR"""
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
QUERIES = D / "tmp/ranker_20261121/queries.parquet"
POOL, POOL_ROW = D / "eval_v2g/pool.parquet", D / "tmp/anatomy_20261120/s2/pool_row.npy"
AXES = ("u_other", "u_np", "u_e180", "u_pub")
NOISE, BOOT = 0.25, 1000
rng = np.random.default_rng(0)


def pool_shifts(emb: np.lib.npyio.NpzFile, pools: pl.DataFrame) -> dict[str, np.ndarray]:
    """Each pool's mean per-query qtof - timstof shift, as token_shift.py computes it."""
    ds = emb["qtof"] - emb["timstof"]
    uq, inv = np.unique(emb["qid"], return_inverse=True)
    dq = np.stack([np.bincount(inv, ds[:, j]) for j in range(ds.shape[1])], 1) / np.bincount(inv)[:, None]
    qpool = pl.DataFrame({"qid": uq.astype(np.uint32)}).join(pools, on="qid", how="left")["pool"].to_numpy()
    u = {f"u_{p}": dq[qpool == p].mean(0) for p in ("np", "e180", "pub")}
    u["u_other"] = dq[qpool != "np"].mean(0)
    return u


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """P(x of a positive > x of a negative), ties half."""
    r = pl.Series(x).rank("average").to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def within(frame: pl.DataFrame, col: str, label: str) -> dict:
    """Mean over queries with both classes of the within-query AUC, a 90% interval resampling families."""
    per = (frame.filter(pl.col(label).any().over("qid") & (~pl.col(label)).any().over("qid"))
           .with_columns(r=pl.col(col).rank("average").over("qid"))
           .group_by("qid").agg(pl.col("family").first(), n1=pl.col(label).sum(), n=pl.len(),
                                s=pl.col("r").filter(pl.col(label)).sum()))
    per = per.with_columns(a=(pl.col("s") - pl.col("n1") * (pl.col("n1") + 1) / 2)
                           / (pl.col("n1") * (pl.col("n") - pl.col("n1"))))
    if per.is_empty():
        return {"mean": None, "n": 0}
    a, fam = per["a"].to_numpy(), per["family"].to_numpy()
    _, g = np.unique(fam, return_inverse=True)
    sums, counts = np.bincount(g, a), np.bincount(g)
    boot = [sums[p].sum() / counts[p].sum() for p in (rng.integers(0, len(sums), len(sums)) for _ in range(BOOT))]
    return {"mean": round(float(a.mean()), 4), "ci90": [round(float(v), 4) for v in np.quantile(boot, [.05, .95])],
            "queries": per.height}


if __name__ == "__main__":
    shift_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pools = pl.read_parquet(QUERIES, columns=["qid", "pool", "family"]).with_columns(pl.col("qid").cast(pl.UInt32))
    u = pool_shifts(np.load(shift_dir / "embeddings.npz"), pools.select("qid", "pool"))
    cands = pl.read_parquet(ROSTER)
    meta = pl.read_parquet(POOL, columns=["qid", "ik14", "is_true", "in_library", "generated"])[np.load(POOL_ROW)]
    assert (meta["ik14"] == cands["ik14"]).all() and (meta["qid"].cast(pl.UInt32) == cands["qid"]).all()
    queries = read_queries(D / "splits/queries.parquet").with_columns(pl.col("qid").cast(pl.UInt32)).filter(
        pl.col("qid").is_in(cands["qid"].unique().implode())).select("qid", "spectra")
    device = torch.device("cuda")
    model, cfg = score.load_inverse(CKPT, device, "unknown", domain="timstof")
    scale = model.scale().item()  # reported: a(c) is in score units, scale * <z_mol(c), u>
    store = SpectrumStore()
    original = score.encode_query_spectra
    current = {"shift": None}

    def shifted(model_, spectra_, ids, *args, **kwargs):
        emb, *rest = original(model_, spectra_, ids, *args, **kwargs)
        if current["shift"] is not None:
            emb = emb + current["shift"].to(emb.device, emb.dtype)
        return (emb, *rest)

    score.encode_query_spectra = shifted
    frame = cands.select("qid", "ik14").hstack(meta.select("is_true", "in_library", "generated")).join(
        pools, on="qid", how="left", maintain_order="left")
    with usage.Scope(whole=True) as scope:
        for name in ("none", *AXES):
            current["shift"] = None if name == "none" else torch.from_numpy(u[name])
            s = score.score_joint(model, cfg, cands, queries, store, device, 4)
            assert s.select("qid", "ik14").equals(cands.select("qid", "ik14"))
            frame = frame.with_columns(s["inv_mean"].alias(name))
            print(name, flush=True)
    score.encode_query_spectra = original
    frame = frame.with_columns((pl.col(a) - pl.col("none")).alias(f"a_{a}") for a in AXES)
    # a(c) must not depend on the query: its spread over a structure's listings is the rescore's noise
    spread = frame.group_by("ik14").agg((pl.col(f"a_{a}").max() - pl.col(f"a_{a}").min()).alias(a) for a in AXES)
    report = {"rows": frame.height, "scale": round(scale, 4),
              "u_norm": {a: round(float(np.linalg.norm(u[a])), 4) for a in AXES},
              "a_spread_max_over_listings": {a: round(float(spread[a].max()), 4) for a in AXES},
              "a_sd": {a: round(float(frame[f"a_{a}"].std()), 4) for a in AXES},
              "a_corr": {f"{a}_{b}": round(float(np.corrcoef(frame[f"a_{a}"], frame[f"a_{b}"])[0, 1]), 4)
                         for i, a in enumerate(AXES) for b in AXES[i + 1:]}}
    multi = frame.group_by("ik14").len().filter(pl.col("len") > 1)["ik14"]
    spread = spread.filter(pl.col("ik14").is_in(multi.implode()))
    report["a_spread_q999_over_listings"] = {a: round(float(spread[a].quantile(.999)), 4) for a in AXES}
    report["structures_listed_twice_or_more"] = spread.height
    # labels: an e180 training structure (token_sides' membership), corpus against catalogue origin, truth
    m = pl.read_parquet(D / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib", "high_res"]).with_row_index("spec")
    trained = m.filter(pl.col("high_res") & ~pl.col("mol_id").is_in(np.load(D / "splits/train_excluded_mols.npy").tolist())
                       & ~pl.col("spec").is_in(np.load(D / "splits/train_excluded_spectra.npy").tolist()))
    e180_mols = trained.filter(pl.col("lib") == "enveda-180")["mol_id"].unique()
    e180_keys = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "key"]).filter(
        pl.col("mol_id").is_in(e180_mols.implode()))["key"]
    frame = frame.with_columns(member=pl.col("ik14").is_in(e180_keys.implode()),
                               corpus=pl.col("in_library").fill_null(False),
                               catalogue=~pl.col("in_library").fill_null(False) & ~pl.col("generated").fill_null(False))
    reads = {}
    for a in ("none", *(f"a_{x}" for x in AXES)):
        r = {"member": {"pooled": round(auc(frame[a].to_numpy(), frame["member"].to_numpy()), 4),
                        "within": within(frame, a, "member"), "rows": int(frame["member"].sum())}}
        origin = frame.filter(pl.col("corpus") | pl.col("catalogue"))
        r["corpus_vs_catalogue"] = {"pooled": round(auc(origin[a].to_numpy(), origin["corpus"].to_numpy()), 4),
                                    "within": within(origin, a, "corpus"), "corpus_rows": int(origin["corpus"].sum()),
                                    "catalogue_rows": int(origin["catalogue"].sum())}
        for p in ("np", "e180", "pub"):
            f = frame.filter(pl.col("pool") == p)
            r[f"truth_{p}"] = {"pooled": round(auc(f[a].to_numpy(), f["is_true"].to_numpy()), 4),
                               "within": within(f, a, "is_true")}
            r[f"member_{p}"] = {"within": within(f, a, "member")}
            fo = f.filter(pl.col("corpus") | pl.col("catalogue"))
            r[f"corpus_{p}"] = {"within": within(fo, a, "corpus")}
        reads[a] = r
    report["auc"] = reads
    report["usage"] = scope.report()
    frame.write_parquet(out / "axis.parquet")
    (out / "axis.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)
    worst = max(report["a_spread_q999_over_listings"].values())
    if worst > NOISE:
        raise SystemExit(f"a(c) differs by {worst:.3f} (99.9th percentile) across one structure's listings: the "
                         "shift does not enter the score linearly, as assumed")
