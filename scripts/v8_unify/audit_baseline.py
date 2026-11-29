"""Verify exact literal v7-fix parity on W1 held-fold, H1, and NP500, and diagnose c2's H1 vs NP500 split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import compile_cache, fusion, usage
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


def _within_formula_eval(panel, score_expr_fn, label: str, workers: int) -> tuple[np.ndarray, dict]:
    """Re-run exact v7-fix slot_fill + literal issuance after replacing z(s2) + 2*z(c2_q) on listed rows."""
    slots = panel.slots
    listed_mask = (~slots["written"]).to_numpy()
    sub = slots.filter(~pl.col("written"))
    within_listed = score_expr_fn(sub)
    full_within = np.zeros(slots.height, dtype=np.float64)
    full_within[listed_mask] = within_listed

    mod = within_formula_reorder_slots(slots, full_within, rank_cols=("release", "s"))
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
    return rr, {"label": label, "mrr": float(rr.mean())}


def _z_within_formula(df: pl.DataFrame, col: str) -> np.ndarray:
    return df.select(fusion.z(col)).to_series().to_numpy()


def main() -> None:
    workers = min(compile_cache.grant(), 4)
    with usage.Scope() as scope:
        for name, loader in (("h1", load_h1_panel), ("np500", load_np500_panel), ("w1", load_w1_held_panel)):
            print(f"\n================ {name.upper()} ================", flush=True)
            panel = loader(DATA)
            print(f"Loaded {name}: slots={panel.slots.height}, owners={panel.owners.height}, engines={panel.attached_engines}", flush=True)

            # 1. Exact literal baseline parity check
            base_scores = replay_v7fix_baseline(panel.slots, DATA / SLOT_WEIGHTS_REL)
            re_issued, panel.key_map = issue_top25_from_scores(panel.slots, base_scores, panel.key_map, workers=workers)
            rr_re, _, panel.key_map = eval_issued_rr(re_issued, panel.owners, panel.key_map, workers=workers)
            rr_arch, _, panel.key_map = eval_issued_rr(panel.base_issued, panel.owners, panel.key_map, workers=workers)
            max_diff = float(np.max(np.abs(rr_re - rr_arch)))
            n_diff = int((np.abs(rr_re - rr_arch) > 1e-12).sum())
            print(f"EXACT PARITY: archived={rr_arch.mean():.5f} replay={rr_re.mean():.5f} max_diff={max_diff:.2e} n_diff={n_diff}/{len(rr_re)}", flush=True)
            if "archive_rr" in panel.owners.columns:
                a_rr = panel.owners["archive_rr"].to_numpy()
                print(f"  vs archive_rr col: mean={a_rr.mean():.5f} max_diff={np.max(np.abs(rr_re - a_rr)):.2e}", flush=True)

            # Check release - s identity on listed rows
            l = panel.slots.filter(~pl.col("written"))
            print(f"  listed release-s max_abs={float((l['release'] - l['s']).abs().max()):.2e}", flush=True)

            # 2. Mechanistic c2 decomposition (replacing z(s2) + 2*z(q) within formula, keeping slot_fill fixed)
            fams = panel.owners["family"].to_numpy()
            probes = [
                ("s2_only (0*c2)", lambda d: _z_within_formula(d, "s2")),
                ("v7fix_approx (s2 + 2*q)", lambda d: _z_within_formula(d, "s2") + 2.0 * _z_within_formula(d, "q")),
                ("s2 + 1.0*q", lambda d: _z_within_formula(d, "s2") + 1.0 * _z_within_formula(d, "q")),
                ("s2 + 0.5*q", lambda d: _z_within_formula(d, "s2") + 0.5 * _z_within_formula(d, "q")),
                ("s2 + 1.5*pmi + 0*prior", lambda d: _z_within_formula(d, "s2") + 1.5 * _z_within_formula(d, "pmi")),
                ("s2 + 1.0*pmi + 0*prior", lambda d: _z_within_formula(d, "s2") + 1.0 * _z_within_formula(d, "pmi")),
                ("s2 + 1.0*pmi + 0.5*prior", lambda d: _z_within_formula(d, "s2") + 1.0 * _z_within_formula(d, "pmi") + 0.5 * _z_within_formula(d, "prior")),
                ("s2 + 1.0*pmi + 0.5*f0", lambda d: _z_within_formula(d, "s2") + 1.0 * _z_within_formula(d, "pmi") + 0.5 * _z_within_formula(d, "f0")),
                ("s2 + 0.8*q + 0.8*e2e + 0.6*tc + 0.6*fwd40", lambda d: (
                    _z_within_formula(d, "s2")
                    + 0.8 * _z_within_formula(d, "q")
                    + (0.8 * _z_within_formula(d, "e2e_score") if "e2e_score" in d.columns else 0.0)
                    + (0.6 * _z_within_formula(d, "tc_rag") if "tc_rag" in d.columns else 0.0)
                    + (0.6 * _z_within_formula(d, "fwd40_ll") if "fwd40_ll" in d.columns else 0.0)
                )),
                ("s2 + 0.8*pmi + 0.3*prior + 0.8*e2e + 0.6*tc + 0.6*fwd40", lambda d: (
                    _z_within_formula(d, "s2")
                    + 0.8 * _z_within_formula(d, "pmi")
                    + 0.3 * _z_within_formula(d, "prior")
                    + (0.8 * _z_within_formula(d, "e2e_score") if "e2e_score" in d.columns else 0.0)
                    + (0.6 * _z_within_formula(d, "tc_rag") if "tc_rag" in d.columns else 0.0)
                    + (0.6 * _z_within_formula(d, "fwd40_ll") if "fwd40_ll" in d.columns else 0.0)
                )),
            ]
            for label, fn in probes:
                rr_arm, _ = _within_formula_eval(panel, fn, label, workers)
                res = paired_family_bootstrap(rr_re, rr_arm, fams, draws=2000)
                extra = ""
                if name == "w1":
                    dm = panel.owners["is_disjoint"].to_numpy()
                    res_d = paired_family_bootstrap(rr_re[dm], rr_arm[dm], fams[dm], draws=2000)
                    extra = f" | disj={res_d['arm']:.5f} ({res_d['delta']:+.5f})"
                print(
                    f"  {label:56s}: {res['arm']:.5f} (Δ={res['delta']:+.5f} [{res['ci95'][0]:+.5f},{res['ci95'][1]:+.5f}] R/H={res['rescues']}/{res['harms']}){extra}",
                    flush=True,
                )
        print("\nUsage:", json.dumps(scope.report(), indent=1), flush=True)


if __name__ == "__main__":
    main()
