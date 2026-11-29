"""Compare compact zero-tuning E2E-TTA production policies across all 5 panels (5,000-draw paired bootstrap)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi.metric import grouped_rr
from scripts.e2e_tta.eval_e2e_tta import ARCH_NP500, EVAL_DIR, _bag_meta_for_panel
from scripts.iso_unified.evaluate import paired

DATA = Path("data")
E2E_DIR = DATA / "tmp/e2e_tta_20261129/e2e"
LL_DIR = DATA / "tmp/e2e_tta_20261129/e2e_llonly"


def load_merged_panel(panel: str) -> pl.DataFrame:
    df = pl.read_parquet(E2E_DIR / f"{panel}.parquet")
    if panel != "w1":
        ll_df = pl.read_parquet(LL_DIR / f"{panel}.parquet")
        key_cols = ["bag_id", "qid", "ik14"] if "bag_id" in df.columns else ["qid", "ik14"]
        new_cols = [c for c in ll_df.columns if c not in df.columns]
        df = df.join(ll_df.select(*key_cols, *new_cols), on=key_cols, how="left", validate="1:1")
    return df


def build_policies(df: pl.DataFrame, id_col: str, meta_map: dict[int, dict]) -> dict[str, np.ndarray]:
    ids = df[id_col].to_numpy().astype(np.int64)
    is_step = np.array([meta_map.get(int(i), {}).get("ce_cat") == "stepped" for i in ids], dtype=bool)
    is_single = np.array([meta_map.get(int(i), {}).get("ce_cat") == "single" for i in ids], dtype=bool)

    s0 = df["s_stock"].to_numpy().astype(np.float64)
    s_sig3 = df["s_llonly_sig3_ppmm2"].to_numpy().astype(np.float64)
    s_sig3_gs = df["s_llonly_grass_soft_01_sig3_ppmm2"].to_numpy().astype(np.float64)
    s_sig2_gs = df["s_llonly_grass_soft_01_sig2_ppmm2"].to_numpy().astype(np.float64)
    s_gsoft = df["s_grass_soft_01"].to_numpy().astype(np.float64)
    s_slow = df["s_step_low_pi"].to_numpy().astype(np.float64)
    s_snan = df["s_step_nan"].to_numpy().astype(np.float64)
    s_sig2_full = df["s_sig2_ppmm2"].to_numpy().astype(np.float64)
    s_step_mix = np.where(is_step, 0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan, s_sig3)
    s_step_stock = np.where(is_step, 0.4 * s0 + 0.3 * s_slow + 0.3 * s_snan, s0)

    return {
        "stock": s0,
        "P1_sig3_step": s_step_mix,
        "P2_sig3_llgs_step": np.where(is_step, 0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan, 0.5 * s_sig3 + 0.5 * s_sig3_gs),
        "P2b_sig3_llgs2_step": np.where(is_step, 0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan, 0.5 * s_sig3 + 0.5 * s_sig2_gs),
        "P3_sig3_fullgs_step": np.where(is_step, 0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan, 0.5 * s_sig3 + 0.5 * s_gsoft),
        "P4_regime_sig3_gs_step": np.where(
            is_step,
            0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan,
            np.where(is_single, 0.5 * s_sig3 + 0.5 * s_gsoft, s_sig3),
        ),
        "P4b_regime_s0_gs_step": np.where(
            is_step,
            0.4 * s0 + 0.3 * s_slow + 0.3 * s_snan,
            np.where(is_single, 0.5 * s0 + 0.5 * s_gsoft, s_sig3),
        ),
        "P5_soft_mix_all": 0.4 * s_step_mix + 0.3 * s_sig3_gs + 0.3 * s_step_stock,
        "P6_stock_sig3_5050_step": np.where(is_step, 0.4 * s0 + 0.3 * s_slow + 0.3 * s_snan, 0.5 * s0 + 0.5 * s_sig3),
        "P7_sig3_sig2full_step": np.where(is_step, 0.4 * s_sig3 + 0.3 * s_slow + 0.3 * s_snan, 0.5 * s_sig3 + 0.5 * s_sig2_full),
    }


def eval_bag_panel(panel: str) -> dict:
    df = load_merged_panel(panel)
    _, meta_map = _bag_meta_for_panel(panel)
    lbl = pl.read_parquet(EVAL_DIR / panel / "lists_s3.parquet")
    bags = pl.read_parquet(EVAL_DIR / panel / "bags.parquet")
    if "variant" in bags.columns and panel != "w1":
        bags = bags.filter(variant="primary")
    m = (
        df.join(lbl.select("bag_id", "ik14", "is_true", "key"), on=["bag_id", "ik14"], how="inner")
        .join(
            bags.select([c for c in ("bag_id", "family", "pool", "mass", "cls", "bag_has_truth") if c in bags.columns]),
            on="bag_id",
            how="inner",
        )
        .sort(["bag_id", "ik14"])
    )
    pols = build_policies(m, "bag_id", meta_map)
    ids = m["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    truth = m["is_true"].to_numpy()
    keys = m["key"].to_numpy()
    fam = m["family"].to_numpy()[starts]
    rr = {k: np.nan_to_num(grouped_rr(starts, truth, v, keys)) for k, v in pols.items()}

    strata = [("ALL", np.ones(len(starts), bool))]
    if panel == "w1":
        pools = m["pool"].to_numpy()[starts]
        is_step = np.array([meta_map[int(b)]["ce_cat"] == "stepped" for b in ids[starts]])
        disj_ids = set(pl.read_parquet("data/tmp/stage2_v6_20261127/control/rr-w1-disjoint-shelf.parquet")["qid"].to_list())
        qids_s = m["qid"].to_numpy()[starts]
        is_disj = np.array([int(q) in disj_ids for q in qids_s])
        strata.extend([
            ("W1_disj_1713", is_disj),
            ("EnvNP_250", pools == "np"),
            ("EnvNP_step", (pools == "np") & is_step),
            ("EnvNP_sng", (pools == "np") & (~is_step)),
            ("W1_pub", pools == "pub"),
            ("W1_e180", pools == "e180"),
        ])
    elif panel == "np500-k128":
        doms = np.array([meta_map[int(b)]["dom_cat"] for b in ids[starts]])
        strata.extend([("timsTOF", doms == "timstof"), ("QTOF", doms == "qtof")])
    elif panel == "h1-k128":
        masses = m["mass"].to_numpy()[starts]
        strata.append(("heavy>=550", masses >= 550.0))

    res = {}
    for sname, mk in strata:
        if mk.sum() == 0:
            continue
        print(f"\n=== {panel} :: {sname} (n={int(mk.sum())}, stock={rr['stock'][mk].mean():.5f}) ===", flush=True)
        res[sname] = {"n": int(mk.sum()), "stock": round(float(rr["stock"][mk].mean()), 5), "methods": {}}
        for k in pols:
            if k == "stock":
                continue
            d = paired(rr[k][mk] - rr["stock"][mk], fam[mk], draws=5000)
            sig = "*" if d["ci95"][0] > 0 else ("!" if d["ci95"][1] < 0 else " ")
            print(f"  {sig} {k:26s}: {rr[k][mk].mean():.5f} ({d['delta']:+.5f}) {[round(z, 5) for z in d['ci95']]}", flush=True)
            res[sname]["methods"][k] = {
                "mrr25": round(float(rr[k][mk].mean()), 5),
                "delta": round(float(d["delta"]), 5),
                "ci95": [round(float(z), 5) for z in d["ci95"]],
            }
    return res


def main() -> None:
    report = {}
    for p in ("h1-k128", "np500-k128", "w1"):
        report[p] = eval_bag_panel(p)

    def load_sg(sub: str):
        sc = load_merged_panel(f"np500-{sub}")
        _, mm = _bag_meta_for_panel(f"np500-{sub}")
        tab = pl.read_parquet(ARCH_NP500 / sub / "table.parquet", columns=["qid", "ik14", "is_true"])
        qdf = pl.read_parquet(EVAL_DIR / "np500-k128/bags.parquet").filter(variant="primary").select("qid", "family").unique("qid")
        m = sc.join(tab, on=["qid", "ik14"], how="inner").join(qdf, on="qid", how="left").sort(["qid", "ik14"])
        ids = m["qid"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
        ends = np.r_[starts[1:], len(ids)]
        return m, mm, starts, ends, m["is_true"].to_numpy(), m["ik14"].to_numpy(), m["family"].fill_null("unk").to_numpy()[starts]

    mr, mmr, str_, enr, trr, kr, famr = load_sg("table")
    mp, mmp, stp, enp, trp, kp, famp = load_sg("table_perm")
    pol_r = build_policies(mr, "qid", mmr)
    pol_p = build_policies(mp, "qid", mmp)
    rr0 = np.nan_to_num(grouped_rr(str_, trr, pol_r["stock"], kr))
    report["swapguard_k64"] = {}
    print("\n=== SwapGuard K64 (500q; gate perm<=0.10000, rho<=0.25) ===", flush=True)
    for k in pol_r:
        rrr = np.nan_to_num(grouped_rr(str_, trr, pol_r[k], kr))
        rrp = np.nan_to_num(grouped_rr(stp, trp, pol_p[k], kp))
        rhos = [
            spearmanr(pol_r[k][a:b], pol_p[k][a:b]).statistic
            for a, b in zip(str_, enr)
            if np.std(pol_r[k][a:b]) > 1e-12 and np.std(pol_p[k][a:b]) > 1e-12
        ]
        med_rho = float(np.nanmedian(rhos))
        d = paired(rrr - rr0, famr, draws=5000) if k != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
        pm = float(rrp.mean())
        gate = "PASS" if (pm <= 0.100 and med_rho <= 0.25) else "FAIL"
        sig = "*" if d["ci95"][0] > 0 else ("!" if d["ci95"][1] < 0 else " ")
        print(
            f"  {sig} {k:26s}: right={rrr.mean():.5f} ({d['delta']:+.5f}) {[round(z, 5) for z in d['ci95']]} | perm={pm:.5f} {gate} | rho={med_rho:+.4f}",
            flush=True,
        )
        report["swapguard_k64"][k] = {
            "right": round(float(rrr.mean()), 5),
            "delta": round(float(d["delta"]), 5),
            "ci95": [round(float(z), 5) for z in d["ci95"]],
            "perm": round(pm, 5),
            "rho": round(med_rho, 4),
            "pass": bool(pm <= 0.100 and med_rho <= 0.25),
        }

    out = DATA / "tmp/e2e_tta_20261129/e2e_policy_compare.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
