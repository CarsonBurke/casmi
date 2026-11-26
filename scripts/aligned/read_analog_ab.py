"""Paired CPU evaluation read across all 5 Stage 2 panels comparing `analog_s0` modes
(`analog_mixed`, `analog_noe180`, `blind`, `placebo`) against `lossless_s0` baseline:
  1. S1 (`dev.jsonl` slice + blind)
  2. `boardw +2q` (raw & debumped, plus `e180/C2` guard)
  3. `np500` DB same-formula (MRR@25, Top-1, PMI, right-minus-perm, top30 SD)
  4. `clean_z` (`all`, `z_np`, `z_other` RR@25, Top-1, PMI)
  5. `h1` CASMI 2022 (fused RR@25, same-formula q RR@25, PMI, top30 SD)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ranker"))
import lab  # noqa: E402

from casmi.aligned.holdout import NOVEL_Z  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack, key_ids  # noqa: E402
from casmi.e2s.kread import ranks, rr_top1  # noqa: E402
from casmi.fusion import fused  # noqa: E402

DRAWS = 2000
MODES = ("analog_mixed", "analog_noe180", "blind", "placebo")
PAIRS = (
    ("analog_mixed", "lossless_s0"),
    ("analog_noe180", "lossless_s0"),
    ("blind", "lossless_s0"),
    ("analog_mixed", "blind"),
    ("analog_noe180", "blind"),
    ("analog_mixed", "placebo"),
    ("analog_noe180", "placebo"),
    ("analog_noe180", "analog_mixed"),
)


def _boot_ci(x: np.ndarray, seed: int = 0) -> list[float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(DRAWS, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return [float(x.mean()), float(lo), float(hi)]


def _query_rr_from_df(df: pl.DataFrame, score_col: str, true_col: str = "is_true") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = df.sort("qid", maintain_order=True)
    qids = df["qid"].unique(maintain_order=True).to_numpy()
    q_map = {int(q): i for i, q in enumerate(qids.tolist())}
    q = np.array([q_map[int(x)] for x in df["qid"].to_list()], dtype=np.int64)
    is_true = df[true_col].to_numpy().astype(bool)
    sc = df[score_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    truth = np.full(len(qids), np.nan)
    truth[q[is_true]] = sc[is_true]
    sc_adj = np.where(np.isnan(sc) & ~is_true, truth[q], sc)
    better, tied, ok = ranks(sc_adj, q, is_true, ~is_true, len(qids))
    rr, top1 = rr_top1(better, tied)
    return qids, np.where(ok, rr, 0.0), np.where(ok, top1, 0.0)


def _density_shift_sd(df: pl.DataFrame, full_col: str = "writer_canon", t30_col: str = "writer_top30") -> dict | None:
    if t30_col not in df.columns:
        return None
    sub = df.select("qid", full=pl.col(full_col).cast(pl.Float64), t30=pl.col(t30_col).cast(pl.Float64)).drop_nulls()
    g = sub.group_by("qid").agg(
        diff=(pl.col("full") - pl.col("t30")).mean(),
        sd=pl.col("full").std(),
        corr=pl.corr("full", "t30"),
    ).filter(pl.col("sd") > 1e-6)
    shift_sd = (g["diff"] / g["sd"]).to_numpy()
    return {
        "queries": g.height,
        "mean_shift_sd": _boot_ci(shift_sd),
        "abs_mean_shift_sd": float(abs(np.nanmean(shift_sd))),
        "median_corr": float(g["corr"].median()),
    }


def _arm_dirs(analog_eval: Path, baseline_eval: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if baseline_eval.exists():
        out["lossless_s0"] = baseline_eval
    for m in MODES:
        p = analog_eval / m
        if p.exists():
            out[m] = p
    return out


def read_s1(analog_run: Path, baseline_run: Path) -> dict:
    out = {}
    for name, run in (("lossless_s0", baseline_run), ("analog_s0", analog_run)):
        p = run / "dev.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if not recs:
            continue
        last = recs[-1]
        entry = {
            "step": last["step"],
            "nll": last["nll"],
            "evidence": last["evidence"],
            "e180_evidence": last["e180"]["evidence"],
            "other_evidence": last["other"]["evidence"],
            "s1_slice_own_rr_sel": last["s1"]["slice"]["own"]["rr"]["sel"],
            "s1_slice_own_rr_e180": last["s1"]["slice"]["own"]["rr"]["e180"],
            "s1_slice_own_rr_other": last["s1"]["slice"]["own"]["rr"]["other"],
            "s1_slice_pmi_rr_sel": last["s1"]["slice"]["pmi"]["rr"]["sel"],
        }
        if "blind" in last["s1"]:
            entry["s1_blind_own_rr_sel"] = last["s1"]["blind"]["own"]["rr"]["sel"]
            entry["s1_blind_own_rr_e180"] = last["s1"]["blind"]["own"]["rr"]["e180"]
            entry["s1_blind_own_rr_other"] = last["s1"]["blind"]["own"]["rr"]["other"]
        out[name] = entry
    return out


def read_boardw(arm_dirs: dict[str, Path], holdout_p: Path) -> dict:
    b, listed, idx, keep, other_bench, q = lab.read_base("all")
    R = lab.R
    n = len(b.rows["key"])
    qi = np.repeat(np.arange(len(b.queries)), np.diff(b.query_off))
    fc = np.asarray(b.rows["formula_code"])
    rc = R.to_bench(b, lab.scores_of("e-m1:mk@300"), listed, idx)

    truth_keys = np.asarray(b.queries["truth_key"].fill_null("").to_numpy(), dtype="S14")
    keys = np.asarray(b.rows["key"])
    is_truth = (keys != b"") & (keys == truth_keys[qi])
    added_df = pl.read_parquet(ROOT / "data/aligned/wpack2/prior_added.parquet")
    added_keys = np.asarray(added_df.filter(pl.col("set") == "eval")["key"].to_list(), dtype="S14")
    pk = np.load(ROOT / "data/aligned/wpack2/prior_key.npy", mmap_mode="r")
    ks = keys.astype("U14")
    valid_k = np.char.str_len(ks) == 14
    in_corpus = np.zeros(n, dtype=bool)
    if valid_k.any():
        vh = key_ids(pl.Series(ks[valid_k]))
        in_corpus[valid_k] = np.isin(vh, pk) & ~np.isin(vh, key_ids(added_df["key"]))
    held_keys = np.asarray(pl.read_parquet(holdout_p)["key"].to_list(), dtype="S14") if holdout_p.exists() else np.array([], dtype="S14")
    exposed_q_served = np.isin(truth_keys, added_keys)
    exposed_q_arm = exposed_q_served & ~np.isin(truth_keys, held_keys)
    cands = pl.read_parquet(R.assemble(lab.NET), columns=["in_coconut", "in_lotus"])
    member = np.zeros(n, dtype=bool)
    member[listed] = (cands["in_coconut"].fill_null(False) | cands["in_lotus"].fill_null(False)).to_numpy()[idx]

    def fuse(s: np.ndarray, qv: np.ndarray) -> np.ndarray:
        ok = np.isfinite(s)
        tt = pl.DataFrame({"qid": qi[ok], "formula": fc[ok], "s": s[ok], "q": qv[ok]}).with_columns(pl.col("q").fill_nan(None))
        out = np.full(len(s), np.nan)
        out[ok] = fused(tt, "q", 2.0, ["s"])["s"].to_numpy()
        return out

    def debump_arm(qv: np.ndarray, exp_q: np.ndarray) -> tuple[np.ndarray, dict]:
        on = np.isfinite(rc) & np.isfinite(qv)
        t = pl.DataFrame({"g_q": qi, "g_f": fc, "q": np.where(on, qv, np.nan)}).with_columns(pl.col("q").fill_nan(None))
        stats = t.select(mu=pl.col("q").mean().over(["g_q", "g_f"]), sd=pl.col("q").std().over(["g_q", "g_f"]))
        mu, sd = stats["mu"].to_numpy(), stats["sd"].fill_null(0).to_numpy()
        sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
        zq = (qv - mu) / sd
        rival = on & ~is_truth & (keys != b"")
        bumps, rho = {}, {}
        for cname, sel in (("np_member", rival & member), ("pubchem_only", rival & ~member)):
            d = pl.DataFrame({"g_q": qi[sel], "g_f": fc[sel], "z": zq[sel], "inc": in_corpus[sel].astype(np.float64)})
            g = (
                d.group_by(["g_q", "g_f"])
                .agg(
                    zi=pl.col("z").filter(pl.col("inc") == 1).mean(),
                    zo=pl.col("z").filter(pl.col("inc") == 0).mean(),
                    ni=pl.col("inc").sum(),
                    no=(1 - pl.col("inc")).sum(),
                )
                .filter((pl.col("ni") > 0) & (pl.col("no") > 0))
                .with_columns(diff=pl.col("zi") - pl.col("zo"))
            )
            per_q = g.group_by("g_q").agg(pl.col("diff").mean())["diff"].to_numpy()
            bumps[cname] = float(np.mean(per_q)) if len(per_q) else 0.0
            rho[cname] = float(in_corpus[sel].mean())
        bz = np.where(member, max(bumps["np_member"], 0.0), max(bumps["pubchem_only"], 0.0))
        exposed = is_truth & exp_q[qi]
        return np.where(exposed, qv - bz * sd, qv), {"bumps": bumps, "rho": rho, "exposed_q": int(exp_q.sum())}

    scores = {"rc_no_q": rc}
    debump_info: dict = {}
    for arm, adir in arm_dirs.items():
        p = adir / "w1_all_q.parquet"
        if p.exists():
            qs = pl.read_parquet(p)["q"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            qb = R.to_bench(b, qs, listed, idx)
            scores[arm] = fuse(rc, qb)
            qb_m, debump_info[arm] = debump_arm(qb, exposed_q_arm)
            scores[f"{arm}_debumped"] = fuse(rc, qb_m)

    per = pl.concat([lab.query_rr(b, scores, "all"), q], how="horizontal")
    cell, fam, qw = per["cell"].to_numpy(), per["family"].to_numpy(), per["w_obs"].to_numpy()
    res: dict = {"arms": {}, "pairs": {}, "cells": {}, "debump": debump_info}
    for name in scores:
        x = per[name].to_numpy()
        res["arms"][name] = {mname: lab.mix_mean(x, per, mix) for mname, mix in lab.mixes(True).items()}
        res["cells"][name] = {c: float(np.average(x[cell == c], weights=qw[cell == c])) for c in sorted(set(cell))}

    all_pairs = list(PAIRS) + [(f"{a}_debumped", f"{c}_debumped") for a, c in PAIRS]
    for a, c_arm in all_pairs:
        if a in scores and c_arm in scores:
            d = (per[a] - per[c_arm]).to_numpy()[:, None]
            key = f"{a} - {c_arm}"
            res["pairs"][key] = {}
            for mname, mix in lab.mixes(True).items():
                m = np.isin(cell, list(mix))
                boot = lab.cluster_boot(d[m], cell[m], fam[m], mix, DRAWS, qw=qw[m])[:, 0]
                res["pairs"][key][mname] = [lab.mix_mean(d[:, 0], per, mix), *np.quantile(boot, (0.025, 0.975)).tolist()]
            res["pairs"][key]["cells"] = {}
            for cname in ("np/C1", "np/C2", "pub/C1", "pub/C2", "e180/C2"):
                m = cell == cname
                boot = lab.cluster_boot(d[m], np.zeros(m.sum(), np.int8), fam[m], {0: 1.0}, DRAWS, qw=qw[m])[:, 0]
                res["pairs"][key]["cells"][cname] = [float(np.average(d[m, 0], weights=qw[m])), *np.quantile(boot, (0.025, 0.975)).tolist()]
    return res


def read_np500(arm_dirs: dict[str, Path]) -> dict:
    dfs = {arm: pl.read_parquet(d / "np500_db.parquet") for arm, d in arm_dirs.items() if (d / "np500_db.parquet").exists()}
    res: dict = {"arms": {}, "pairs": {}}
    per_arm = {}
    for arm, df in dfs.items():
        qids, rr, top1 = _query_rr_from_df(df, "writer_canon", "is_true")
        truth = df.filter("is_true").sort("qid", maintain_order=True)
        pmi = truth["writer_pmi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        rmp = (truth["writer_canon"].cast(pl.Float64) - truth["writer_perm"].cast(pl.Float64)).fill_null(np.nan).to_numpy() if "writer_perm" in df.columns else None
        per_arm[arm] = {"rr": rr, "top1": top1, "pmi": pmi}
        entry = {
            "n": len(qids),
            "mrr25": _boot_ci(rr),
            "top1": _boot_ci(top1),
            "truth_pmi_nats": _boot_ci(pmi),
        }
        if rmp is not None:
            entry["right_minus_perm_nats"] = _boot_ci(rmp)
        t30 = _density_shift_sd(df)
        if t30 is not None:
            entry["top30_shift"] = t30
        res["arms"][arm] = entry
    for a, b in PAIRS:
        if a in per_arm and b in per_arm:
            res["pairs"][f"{a} - {b}"] = {k: _boot_ci(per_arm[a][k] - per_arm[b][k]) for k in ("rr", "top1", "pmi")}
    return res


def read_clean_z(arm_dirs: dict[str, Path]) -> dict:
    pack = WriterPack()
    hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"])).select(
        pl.col("qid").cast(pl.UInt32), "pool"
    )
    dfs = {arm: pl.read_parquet(d / "clean_z.parquet") for arm, d in arm_dirs.items() if (d / "clean_z.parquet").exists()}
    res: dict = {"arms": {}, "pairs": {}}
    per_arm: dict[str, dict[str, dict[str, np.ndarray]]] = {arm: {} for arm in dfs}
    for arm, df in dfs.items():
        dfp = df.join(hq, on="qid", how="left")
        res["arms"][arm] = {}
        for split, sub in (("all", dfp), ("z_np", dfp.filter(pl.col("pool") == "z_np")), ("z_other", dfp.filter(pl.col("pool") == "z_other"))):
            qids, rr, top1 = _query_rr_from_df(sub, "writer_canon", "is_true")
            truth = sub.filter("is_true").sort("qid", maintain_order=True)
            pmi = truth["writer_pmi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            per_arm[arm][split] = {"rr": rr, "top1": top1, "pmi": pmi}
            res["arms"][arm][split] = {"n": len(qids), "rr25": _boot_ci(rr), "top1": _boot_ci(top1), "truth_pmi_nats": _boot_ci(pmi)}
    for a, b in PAIRS:
        if a in per_arm and b in per_arm:
            res["pairs"][f"{a} - {b}"] = {
                split: {k: _boot_ci(per_arm[a][split][k] - per_arm[b][split][k]) for k in ("rr", "top1", "pmi")}
                for split in ("all", "z_np", "z_other")
            }
    return res


def read_h1(arm_dirs: dict[str, Path]) -> dict:
    dfs = {arm: pl.read_parquet(d / "h1.parquet") for arm, d in arm_dirs.items() if (d / "h1.parquet").exists()}
    res: dict = {"arms": {}, "pairs": {}}
    per_arm = {}
    for arm, df in dfs.items():
        f_df = df.with_columns(
            arm_fused=fused(df.select("qid", "formula", s="stage2", q="writer_canon"), "q", 2.0, ["s"])["s"]
        )
        _, rr_f, t1_f = _query_rr_from_df(f_df, "arm_fused", "positive")
        truth_f = df.filter("positive").select("qid", tf="formula")
        sf = df.join(truth_f, on="qid", how="inner").filter(pl.col("formula") == pl.col("tf"))
        _, rr_sf, t1_sf = _query_rr_from_df(sf, "writer_canon", "positive")
        truth = df.filter("positive").sort("qid", maintain_order=True)
        pmi = truth["writer_pmi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        per_arm[arm] = {"fused_rr": rr_f, "fused_top1": t1_f, "sf_rr": rr_sf, "pmi": pmi}
        entry = {
            "n": len(rr_f),
            "fused_rr25": _boot_ci(rr_f),
            "fused_top1": _boot_ci(t1_f),
            "same_formula_q_rr25": _boot_ci(rr_sf),
            "truth_pmi_nats": _boot_ci(pmi),
        }
        t30 = _density_shift_sd(df)
        if t30 is not None:
            entry["top30_shift"] = t30
        res["arms"][arm] = entry
    for a, b in PAIRS:
        if a in per_arm and b in per_arm:
            res["pairs"][f"{a} - {b}"] = {k: _boot_ci(per_arm[a][k] - per_arm[b][k]) for k in ("fused_rr", "fused_top1", "sf_rr", "pmi")}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analog-eval", type=Path, required=True)
    ap.add_argument("--analog-run", type=Path, required=True)
    ap.add_argument("--baseline-eval", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/eval/lossless_s0")
    ap.add_argument("--baseline-run", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/runs/lossless_s0")
    ap.add_argument("--holdout", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    arm_dirs = _arm_dirs(args.analog_eval, args.baseline_eval)
    out = {
        "s1": read_s1(args.analog_run, args.baseline_run),
        "boardw": read_boardw(arm_dirs, args.holdout),
        "np500": read_np500(arm_dirs),
        "clean_z": read_clean_z(arm_dirs),
        "h1": read_h1(arm_dirs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
