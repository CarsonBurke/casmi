"""Mechanistic diagnostic: (1) c2 reliability (pmi, q, agreement) across W1/H1/NP500;
(2) why naive z(e2e/tc/fwd40) lost on W1 (tail inversion vs C1/C2/C3 breakdown vs scored-head-only fusion).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import compile_cache, fusion
from casmi.absent import slotfill
from casmi.v8_unify.replay import (
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
    replay_v7fix_baseline,
    within_formula_reorder_slots,
)

DATA = Path("/home/marvin/Documents/repositories/casmi/data")


def _safe_z_within_formula(df: pl.DataFrame, col: str, *, unscored_fill: str = "zero") -> np.ndarray:
    """Within-(qid, formula) standardization.

    If ``unscored_fill == 'min'``, null rows are placed below the minimum finite z in their group
    instead of at 0 (preventing unscored tail rows from overtaking scored K128 rows).
    """
    if col not in df.columns:
        return np.zeros(df.height, dtype=np.float64)
    x = pl.col(col)
    mu = x.mean().over("qid", "formula")
    sd = x.std().over("qid", "formula").fill_null(0.0).replace(0.0, 1.0)
    z = (x - mu) / sd
    if unscored_fill == "zero":
        return df.select(z.fill_null(0.0)).to_series().to_numpy()
    if unscored_fill == "min":
        zmin = z.min().over("qid", "formula").fill_null(0.0) - 0.5
        return df.select(pl.when(x.is_not_null()).then(z).otherwise(zmin)).to_series().to_numpy()
    raise ValueError(unscored_fill)


def _eval_within(panel, fn, workers: int) -> np.ndarray:
    slots = panel.slots
    listed_mask = (~slots["written"]).to_numpy()
    sub = slots.filter(~pl.col("written"))
    w = np.zeros(slots.height, dtype=np.float64)
    w[listed_mask] = fn(sub)
    mod = within_formula_reorder_slots(slots, w, rank_cols=("release", "s"))
    weights = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)
    filled = slotfill.serve(mod, weights)
    ordered = slots.select("qid", "ik14").join(
        filled.select("qid", "ik14", "slot_fill"),
        on=["qid", "ik14"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    issued, panel.key_map = issue_top25_from_scores(
        slots, ordered["slot_fill"].to_numpy(), panel.key_map, workers=workers
    )
    rr, _, panel.key_map = eval_issued_rr(issued, panel.owners, panel.key_map, workers=workers)
    return rr


def main() -> None:
    workers = min(compile_cache.grant(), 4)
    panels = {
        "h1": load_h1_panel(DATA),
        "np500": load_np500_panel(DATA),
        "w1": load_w1_held_panel(DATA),
    }

    print("=== PART 1: Query-level c2 & s2 signal distributions (listed top-20 per query) ===")
    for name, p in panels.items():
        top20 = (
            p.slots.filter(~pl.col("written"))
            .sort(["qid", "s2"], descending=[False, True])
            .group_by("qid")
            .head(20)
        )
        qstats = top20.group_by("qid").agg(
            q_max=pl.col("q").max(),
            prior_max=pl.col("prior").max(),
            pmi_max=pl.col("pmi").max(),
            pmi_med=pl.col("pmi").median(),
            s2_gap=pl.col("s2").max() - pl.col("s2").sort(descending=True).slice(1, 1).first(),
            f0_max=pl.col("f0").max(),
            corr_s2_q=pl.corr("s2", "q", method="spearman"),
            corr_s2_pmi=pl.corr("s2", "pmi", method="spearman"),
            n_q_fin=pl.col("q").is_finite().sum(),
        )
        print(f"\n[{name.upper()}] n_q={qstats.height}")
        for col in ("q_max", "prior_max", "pmi_max", "pmi_med", "s2_gap", "f0_max", "corr_s2_q", "corr_s2_pmi"):
            s = qstats[col].drop_nulls().drop_nans()
            if s.len():
                print(
                    f"  {col:12s}: p10={s.quantile(0.1):+7.3f} p50={s.quantile(0.5):+7.3f} p90={s.quantile(0.9):+7.3f} mean={s.mean():+7.3f}"
                )

    print("\n=== PART 2: Fix unscored-tail inversion & test scored-head-only physics on W1 + H1 ===")
    for name in ("h1", "w1"):
        p = panels[name]
        base_scores = replay_v7fix_baseline(p.slots, DATA / SLOT_WEIGHTS_REL)
        base_iss, p.key_map = issue_top25_from_scores(p.slots, base_scores, p.key_map, workers=workers)
        rr_base, _, p.key_map = eval_issued_rr(base_iss, p.owners, p.key_map, workers=workers)
        fams = p.owners["family"].to_numpy()

        # Check raw (un-z-scored) s2 vs z(s2) + c2 + physics with min-fill (no tail inversion!) and with gated c2!
        def s2_plus_phys(d: pl.DataFrame, w_q: float, w_pmi: float, w_e2e: float, w_tc: float, w_fwd: float, fill: str, use_raw_s2: bool):
            base = d["s2"].to_numpy() if use_raw_s2 else _safe_z_within_formula(d, "s2", unscored_fill="zero")
            out = base.copy()
            if w_q:
                out = out + w_q * _safe_z_within_formula(d, "q", unscored_fill="zero")
            if w_pmi:
                out = out + w_pmi * _safe_z_within_formula(d, "pmi", unscored_fill="zero")
            if w_e2e:
                out = out + w_e2e * _safe_z_within_formula(d, "e2e_score", unscored_fill=fill)
            if w_tc:
                out = out + w_tc * _safe_z_within_formula(d, "tc_rag", unscored_fill=fill)
            if w_fwd:
                out = out + w_fwd * _safe_z_within_formula(d, "fwd40_ll", unscored_fill=fill)
            return out

        print(f"\n[{name.upper()}] base={rr_base.mean():.5f}")
        configs = [
            ("z_s2 + 1.5*q + 0.5*tc (all-covered)", lambda d: s2_plus_phys(d, 1.5, 0.0, 0.0, 0.5, 0.0, "min", False)),
            ("z_s2 + 1.5*q + 0.5*e2e + 0.4*tc + 0.3*fwd (min-fill)", lambda d: s2_plus_phys(d, 1.5, 0.0, 0.5, 0.4, 0.3, "min", False)),
            ("raw_s2 + 1.5*q + 0.5*e2e + 0.4*tc + 0.3*fwd (min-fill)", lambda d: s2_plus_phys(d, 1.5, 0.0, 0.5, 0.4, 0.3, "min", True)),
            ("raw_s2 + 1.0*q + 0.5*e2e + 0.4*tc + 0.3*fwd (min-fill)", lambda d: s2_plus_phys(d, 1.0, 0.0, 0.5, 0.4, 0.3, "min", True)),
            ("raw_s2 + 0.5*q + 0.5*e2e + 0.4*tc + 0.3*fwd (min-fill)", lambda d: s2_plus_phys(d, 0.5, 0.0, 0.5, 0.4, 0.3, "min", True)),
            ("raw_s2 + 1.0*z_q (no phys)", lambda d: s2_plus_phys(d, 1.0, 0.0, 0.0, 0.0, 0.0, "min", True)),
            ("raw_s2 + 0.5*z_q + 0.5*z_pmi + 0.5*e2e + 0.4*tc + 0.3*fwd", lambda d: s2_plus_phys(d, 0.5, 0.5, 0.5, 0.4, 0.3, "min", True)),
        ]
        for label, fn in configs:
            rr = _eval_within(p, fn, workers)
            res = paired_family_bootstrap(rr_base, rr, fams, draws=1000)
            extra = ""
            if name == "w1":
                parts = []
                for cls in ("C1", "C2", "C3"):
                    m = (p.owners["cls"] == cls).to_numpy()
                    parts.append(f"{cls}:{float((rr[m]-rr_base[m]).mean()):+.4f}")
                dm = p.owners["is_disjoint"].to_numpy()
                parts.append(f"disj:{float((rr[dm]-rr_base[dm]).mean()):+.4f}")
                extra = " | " + " ".join(parts)
            print(f"  {label:58s}: {res['arm']:.5f} (Δ={res['delta']:+.5f} [{res['ci95'][0]:+.4f},{res['ci95'][1]:+.4f}]){extra}", flush=True)


if __name__ == "__main__":
    main()
