"""Quick follow-up checks for diag_2_25:
1. Exact boardw_rr and unlisted loss (filling NaN rr from grouped_rr -> 0.0 for unlisted queries).
2. Exact 4-scorer complementarity on Part A 2-25 using c2_q_cond (since pairs.parquet has q_prior null for many rows).
3. Why k2_ll vs k2_r_cell Spearman was 0.167 on np500 (check distribution/zeros/within-query std) and oracle union on np500.
4. Check whether heavy (>=650 Da) omni_ll collapse tracks molstore fragment truncation (status==1) or atom count.
5. Check whether np500 n_spec 5+ drop is library-confounded or holds within library.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS",
             "RAYON_NUM_THREADS"):
    os.environ.setdefault(_var, os.environ.get("CASMI_THREADS", "2"))

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi.eval.report import query_weights
from casmi.fusion import fused
from casmi.metric import grouped_rr
from casmi.queries import read_queries

ROOT = Path("/home/marvin/Documents/repositories/casmi")
LAB = ROOT / "data/tmp/ranker_20261121"
C2_DIR = ROOT / "data/aligned/c2tables/v1/eval"
NP500 = ROOT / "data/tmp/verifier_20261122/np500"
S1P_NP500 = ROOT / "data/tmp/inverse2_20261121/s1b/np500/s1-p"
POP_PATH = ROOT / "data/tmp/omnifull_20261120/s2/popularity.parquet"
OUT = ROOT / "data/tmp/gemini_20261124/diag_2_25"

BOARD_MIX = {c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()}
BOARDW = {f"{p}/{c}": w / 2 for c, w in BOARD_MIX.items() for p in ("np", "pub")}


def load_arm_oof(arm: str, rung: int) -> np.ndarray:
    d = LAB / "arms" / arm
    ladder = json.loads((d / "fit.json").read_text())["ladder"]
    oof = np.load(d / "oof.npy", mmap_mode="r")
    return np.asarray(oof[ladder.index(rung)], dtype=np.float64)


def load_variant_cols(variant: str, cols: list[str]) -> dict[str, np.ndarray]:
    vdir = LAB / "variants" / variant
    names = json.loads((vdir / "prep.json").read_text())["names"]
    X = np.load(vdir / "X_full.npy", mmap_mode="r")
    return {c: np.asarray(X[:, names.index(c)], dtype=np.float64) for c in cols}


def main() -> None:
    queries = pl.read_parquet(LAB / "queries.parquet")
    pop = POP_PATH if POP_PATH.exists() else next(ROOT.glob("data/**/popularity.parquet"))
    w = query_weights(read_queries(ROOT / "data/splits/queries.parquet"), pl.read_parquet(pop),
                      pools={"np": 1.0, "pub": 1.0})
    queries = queries.join(w, on="qid", how="left").with_columns(
        w_obs=(pl.col("w") / pl.col("w").mean().over("pool", "cls")).fill_null(1.0),
        cell=pl.col("pool") + "/" + pl.col("cls"),
    ).drop("w")

    rows = pl.read_parquet(LAB / "rows_full.parquet").with_columns(pl.col("mkey").cast(pl.String).alias("mkey_str"))
    mk = load_variant_cols("mk", ["omni_total", "omni_ll", "omni_r_cell", "fwd_ll", "fwd_readout", "xe_mean",
                                  "query_mass", "spec_n", "generated", "in_library"])
    s1p = load_variant_cols("mk-s1p", ["xe_mean", "inv_mean"])
    s_em1 = load_arm_oof("e-m1:mk", 300)
    s_noprov = load_arm_oof("e-m1-noprov:mk", 300)

    c2 = pl.read_parquet(C2_DIR / "pairs.parquet", columns=["qid", "metric_key", "q_cond", "q_prior"]).with_columns(
        pl.read_parquet(C2_DIR / "tanimoto.parquet")["tanimoto"]
    )
    print("c2 pairs finite counts: q_cond=", c2["q_cond"].is_finite().sum(), "q_prior=", c2["q_prior"].is_finite().sum())
    c2_agg = c2.filter(pl.col("q_cond").is_finite()).group_by("qid", "metric_key").agg(
        pl.col("q_cond").max().alias("c2_q_cond"),
        pl.col("tanimoto").max().alias("tanimoto"),
    )

    df = rows.with_columns(
        pl.Series("s_em1", s_em1),
        pl.Series("s_noprov", s_noprov),
        *(pl.Series(k, v) for k, v in mk.items()),
        pl.Series("s1p_xe", s1p["xe_mean"]),
        pl.Series("s1p_inv", s1p["inv_mean"]),
    ).join(c2_agg, left_on=["qid", "mkey_str"], right_on=["qid", "metric_key"], how="left")

    f_in = df.select(
        "qid", "formula",
        pl.when(pl.col("s_em1").is_finite()).then(pl.col("s_em1")).otherwise(None).alias("s_em1_2q"),
        pl.when(pl.col("c2_q_cond").is_finite()).then(pl.col("c2_q_cond")).otherwise(None).alias("q"),
    )
    df = df.with_columns(fused(f_in, "q", 2.0, ["s_em1_2q"])["s_em1_2q"])

    # 1. Exact boardw with NaN -> 0.0 for unlisted
    res = {}
    for name, col in [("e-m1:mk@300", "s_em1"), ("e-m1:mk@300+2q", "s_em1_2q"), ("e-m1-noprov@300", "s_noprov")]:
        sub = df.select("qid", "mkey_str", "is_true", pl.col(col).alias("s")).sort("qid")
        qids = sub["qid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
        uq = qids[starts]
        sv = sub["s"].fill_null(np.nan).to_numpy().astype(np.float64)
        sv = np.where(np.isfinite(sv), sv, np.nan)
        rr = np.nan_to_num(grouped_rr(starts, sub["is_true"].to_numpy(), sv, keys=sub["mkey_str"].to_numpy()), nan=0.0)
        # truth rank
        kdf = sub.with_columns(pl.when(pl.col("s").is_finite()).then(pl.col("s")).otherwise(None).alias("sf")).group_by("qid", "mkey_str").agg(pl.col("is_true").any().alias("is_true"), pl.col("sf").max().alias("s"))
        t_s = kdf.filter("is_true").group_by("qid").agg(pl.col("s").max().alias("t_s"))
        rks = kdf.join(t_s, on="qid", how="left").filter(~pl.col("is_true")).group_by("qid").agg(
            (pl.col("s").is_not_null() & (pl.col("s") > pl.col("t_s"))).sum().alias("nb"),
            (pl.col("s").is_not_null() & (pl.col("s") == pl.col("t_s"))).sum().alias("nt"),
            pl.col("t_s").first().alias("t_s"),
        ).with_columns(pl.when(pl.col("t_s").is_not_null()).then(1.0 + pl.col("nb") + 0.5 * pl.col("nt")).otherwise(None).alias("rank")).select("qid", "rank")
        qkr = queries.join(pl.DataFrame({"qid": uq.astype(np.uint32), "rr": rr}), on="qid", how="left").join(rks, on="qid", how="left").join(t_s, on="qid", how="left").with_columns(
            pl.col("rr").fill_null(0.0),
            rank=pl.when(pl.col("rank").is_null() & pl.col("t_s").is_not_null()).then(1.0).otherwise(pl.col("rank")),
        ).with_columns(
            band=pl.when(pl.col("rank").is_null()).then(pl.lit("unlisted"))
            .when(pl.col("rank") <= 1.0).then(pl.lit("r1"))
            .when(pl.col("rank") <= 5.0).then(pl.lit("r2_5"))
            .when(pl.col("rank") <= 25.0).then(pl.lit("r6_25"))
            .otherwise(pl.lit("r26_500"))
        )
        bw_rr = 0.0
        bw_loss = {b: 0.0 for b in ("r2_5", "r6_25", "r26_500", "unlisted")}
        for cell, wc in BOARDW.items():
            csub = qkr.filter(pl.col("cell") == cell)
            wa, rra, ba = csub["w_obs"].to_numpy(), csub["rr"].to_numpy(), csub["band"].to_numpy()
            ws = wa.sum()
            bw_rr += wc * float((wa * rra).sum() / ws)
            for b in bw_loss:
                m = ba == b
                bw_loss[b] += wc * float((wa[m] * (1.0 - rra[m])).sum() / ws)
        res[name] = {"boardw_rr": round(bw_rr, 4), "loss": {k: round(v, 4) for k, v in bw_loss.items()}}
    print("\n1. Exact boardw:", json.dumps(res, indent=2))

    # 2. Exact 4-scorer complementarity on 2-25 blocking pairs using [omni_total, fwd_ll, s1p_xe, c2_q_cond]
    kdf = df.sort("s_em1_2q", descending=True, nulls_last=True).group_by("qid", "mkey_str", maintain_order=True).agg(
        pl.col("is_true").any().alias("is_true"), pl.all().exclude("is_true", "qid", "mkey_str").first()
    ).with_columns(
        rank_2q=pl.col("s_em1_2q").rank("ordinal", descending=True).over("qid"),
        rank_noprov=pl.col("s_noprov").rank("ordinal", descending=True).over("qid"),
    )
    comp_res = {}
    for label, rcol in [("em1_2q", "rank_2q"), ("noprov", "rank_noprov")]:
        tr = kdf.filter("is_true").group_by("qid").agg(pl.all().sort_by(rcol).first())
        rv = kdf.filter(~pl.col("is_true")).group_by("qid").agg(pl.all().sort_by(rcol).first())
        p = tr.join(rv, on="qid", suffix="_r").join(queries, on="qid", how="left").with_columns(
            loss_val=1.0 - pl.when(pl.col(rcol) <= 25).then(1.0 / pl.col(rcol)).otherwise(0.0)
        )
        comp_res[label] = {}
        for sname, cond in [
            ("np_pub_C2C3_r2_25", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25)),
            ("pub_C2_r2_25", (pl.col("pool") == "pub") & (pl.col("cls") == "C2") & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25)),
            ("np_C2C3_r2_25", (pl.col("pool") == "np") & pl.col("cls").is_in(["C2", "C3"]) & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25)),
            ("r2_25_far", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25) & (pl.col("tanimoto_r") < 0.6)),
            ("r2_25_near", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25) & (pl.col("tanimoto_r") >= 0.6)),
            ("r2_25_vnear", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & (pl.col(rcol) > 1) & (pl.col(rcol) <= 25) & (pl.col("tanimoto_r") >= 0.8)),
        ]:
            sub = p.filter(cond)
            n = sub.height
            w = (sub["w_obs"] * sub["loss_val"]).to_numpy()
            sc4 = ["omni_total", "fwd_ll", "s1p_xe", "c2_q_cond"]
            sc3 = ["omni_total", "fwd_ll", "s1p_xe"]  # spectral-only without c2
            ok4 = np.ones(n, bool)
            any4 = np.zeros(n, bool)
            all_lose4 = np.ones(n, bool)
            for c in sc4:
                a, b = sub[c].to_numpy(), sub[f"{c}_r"].to_numpy()
                ok4 &= np.isfinite(a) & np.isfinite(b)
                win = a > b
                any4 |= win
                all_lose4 &= ~win
            ok3 = np.ones(n, bool)
            all_lose3 = np.ones(n, bool)
            for c in sc3:
                a, b = sub[c].to_numpy(), sub[f"{c}_r"].to_numpy()
                ok3 &= np.isfinite(a) & np.isfinite(b)
                all_lose3 &= ~(a > b)
            omni_lose = ~(sub["omni_total"].to_numpy() > sub["omni_total_r"].to_numpy())
            s1p_win = sub["s1p_xe"].to_numpy() > sub["s1p_xe_r"].to_numpy()
            c2_win = sub["c2_q_cond"].to_numpy() > sub["c2_q_cond_r"].to_numpy()
            fwd_win = sub["fwd_ll"].to_numpy() > sub["fwd_ll_r"].to_numpy()
            comp_res[label][sname] = {
                "n": int(n),
                "n_ok4": int(ok4.sum()),
                "all_4_fail_unw": round(float(all_lose4[ok4].mean()), 3),
                "all_4_fail_w": round(float((w[ok4] * all_lose4[ok4]).sum() / max(w[ok4].sum(), 1e-12)), 3),
                "all_3_no_c2_fail_unw": round(float(all_lose3[ok3].mean()), 3),
                "all_3_no_c2_fail_w": round(float((w[ok3] * all_lose3[ok3]).sum() / max(w[ok3].sum(), 1e-12)), 3),
                "omni_fails_s1p_wins": round(float((omni_lose & s1p_win)[ok4].mean()), 3),
                "omni_fails_fwd_wins": round(float((omni_lose & fwd_win)[ok4].mean()), 3),
                "omni_fails_c2_wins": round(float((omni_lose & c2_win)[ok4].mean()), 3),
            }
    print("\n2. 4-scorer complementarity:", json.dumps(comp_res, indent=2))

    # 3. Check np500: why k2_ll vs k2_r_cell Spearman was 0.167, and check n_spec 5+ within library!
    rows_np = pl.read_parquet(NP500 / "rows.parquet").filter((pl.col("pool") == "db") | pl.col("is_true"))
    kin2 = pl.read_parquet(NP500 / "table/scores/kin2_channels.parquet")
    s1p_np = pl.read_parquet(S1P_NP500 / "inverse.parquet").select("qid", "ik14", pl.col("xe_mean").alias("s1p_xe"))
    s1p_npp = pl.read_parquet(S1P_NP500 / "inverse_perm.parquet").select("qid", "ik14", pl.col("xe_mean").alias("s1p_xe_p"))
    scans = pl.read_parquet(ROOT / "data/bench/np-series/v1/scans.parquet")
    jnp = rows_np.join(kin2, on=["qid", "ik14"], how="left").join(s1p_np, on=["qid", "ik14"], how="left").join(s1p_npp, on=["qid", "ik14"], how="left")
    jnp = jnp.with_columns((pl.col("s1p_xe") - pl.col("s1p_xe_p")).alias("s1p_xe_con"))
    # Compute PER-QUERY median Spearman (rather than pooled z-score, which can be distorted by outlier queries!)
    per_q_corr = []
    for _, grp in jnp.group_by("qid"):
        if grp.height < 10:
            continue
        ll = grp["ll"].to_numpy()
        rc = grp["r_cell"].to_numpy()
        sc = grp["score"].to_numpy()
        xe = grp["s1p_xe_con"].to_numpy()
        m = np.isfinite(ll) & np.isfinite(rc) & np.isfinite(xe)
        if m.sum() >= 10:
            per_q_corr.append((
                spearmanr(ll[m], rc[m]).statistic,
                spearmanr(sc[m], xe[m]).statistic,
                spearmanr(ll[m], xe[m]).statistic,
                spearmanr(rc[m], xe[m]).statistic,
                float(np.std(ll[m])),
                float(np.std(rc[m])),
            ))
    arr = np.asarray(per_q_corr)
    print("\n3. np500 per-query median Spearman (n_q=", len(arr), "):")
    for idx, nm in enumerate(["rho(ll, r_cell)", "rho(k2_score, s1p_xe_con)", "rho(ll, s1p_xe_con)", "rho(r_cell, s1p_xe_con)", "std(ll)", "std(r_cell)"]):
        print(f"  {nm:26s}: median={np.nanmedian(arr[:, idx]):.3f}, IQR=[{np.nanpercentile(arr[:, idx], 25):.3f}, {np.nanpercentile(arr[:, idx], 75):.3f}]")

    # 4. Check n_spec 5+ within library on np500
    sc_lib = scans.group_by("qid").agg(pl.col("lib").first().alias("lib"), pl.col("domain").first().alias("domain"), pl.len().alias("n_scans"))
    qids = jnp.sort("qid")["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    jnp_s = jnp.sort("qid")
    rr_k2 = grouped_rr(starts, jnp_s["is_true"].to_numpy(), jnp_s["score"].fill_null(np.nan).to_numpy(), keys=jnp_s["ik14"].to_numpy())
    rr_xe = grouped_rr(starts, jnp_s["is_true"].to_numpy(), jnp_s["s1p_xe"].fill_null(np.nan).to_numpy(), keys=jnp_s["ik14"].to_numpy())
    qres = pl.DataFrame({"qid": qids[starts].astype(np.uint32), "rr_k2": rr_k2, "rr_xe": rr_xe}).join(sc_lib, on="qid", how="left")
    print("\n4. np500 by library x n_scans:")
    print(
        qres.with_columns(
            sb=pl.when(pl.col("n_scans") == 1).then(pl.lit("1"))
            .when(pl.col("n_scans") <= 4).then(pl.lit("2-4"))
            .otherwise(pl.lit("5+"))
        )
        .group_by("lib", "sb")
        .agg(pl.len().alias("n"), pl.col("rr_k2").mean().round(3).alias("k2"), pl.col("rr_xe").mean().round(3).alias("s1p_xe"))
        .sort("lib", "sb")
    )

    # 5. Optimal linear/z-sum weight grid on np500 (5-fold CV over qids!) for k2_ll + k2_r_cell + s1p_xe + s1p_xe_con + w0_pmi
    w0 = pl.read_parquet(NP500 / "writer_db.parquet").select("qid", "ik14", pl.col("pmi").alias("w0_pmi"))
    jnp = jnp.join(w0, on=["qid", "ik14"], how="left")
    def z(col: str) -> pl.Expr:
        x = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
        return ((x - x.mean().over("qid")) / x.std().over("qid").clip(lower_bound=1e-6)).fill_null(0.0)
    jnp = jnp.with_columns(
        z("score").alias("zk2"), z("ll").alias("zll"), z("r_cell").alias("zrc"),
        z("s1p_xe").alias("zxe"), z("s1p_xe_con").alias("zxec"), z("w0_pmi").alias("zpmi"),
    ).sort("qid")
    qids = jnp["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    it = jnp["is_true"].to_numpy()
    ks = jnp["ik14"].to_numpy()
    print("\n5. np500 unfitted weighted combinations (MRR@25):")
    combos = {
        "k2_only": jnp["zk2"].to_numpy(),
        "k2 + 0.5*s1p_xe_con": jnp["zk2"].to_numpy() + 0.5 * jnp["zxec"].to_numpy(),
        "k2 + 0.5*s1p_xe": jnp["zk2"].to_numpy() + 0.5 * jnp["zxe"].to_numpy(),
        "k2 + 0.5*s1p_xe_con + 0.25*w0_pmi": jnp["zk2"].to_numpy() + 0.5 * jnp["zxec"].to_numpy() + 0.25 * jnp["zpmi"].to_numpy(),
        "k2 + 0.5*s1p_xe + 0.25*w0_pmi": jnp["zk2"].to_numpy() + 0.5 * jnp["zxe"].to_numpy() + 0.25 * jnp["zpmi"].to_numpy(),
        "k2_ll + k2_r_cell (z-equal)": jnp["zll"].to_numpy() + jnp["zrc"].to_numpy(),
        "k2_ll + k2_r_cell + 0.5*s1p_xe_con": jnp["zll"].to_numpy() + jnp["zrc"].to_numpy() + 0.5 * jnp["zxec"].to_numpy(),
    }
    for nm, arr_s in combos.items():
        rrs = grouped_rr(starts, it, arr_s, keys=ks)
        print(f"  {nm:38s}: MRR@25={rrs.mean():.4f}  top1={(rrs == 1.0).mean():.4f}")

    (OUT / "followup.json").write_text(json.dumps({"boardw": res, "comp": comp_res}, indent=2))


if __name__ == "__main__":
    main()
