"""Decisive 45-second test of `(1 - g)` OOD-gated `IonizeBayes` (`v3_pres_minor`, `v3_bpi_pres`, `hyb_v1bpi_v3pres`)
on live `v12-Unify` (`configs/v12_unify_bundle.json`) across W1 (ALL/EnvNP/DP/Form), H1, NP500, and SwapGuard.

Tests whether gating `IonizeBayes` by `v12`'s existing OOD reliability gate `(1 - g)` (just like
`w_pq_ood * (1 - g) * resid_phys_q`) preserves `W1 ALL` (`0` head loss) while capturing the `+0.0019..+0.0032`
OOD lifts on `H1`, `NP500`, `NP500 has_neg`, `NP500 [M+Na]+`, and `W1 EnvNP`.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    load_bundle,
    make_family_folds,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    apply_plugins,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.physics.audit_ionize_v11_v12 import _build_obs_from_parquet  # noqa: E402
from scripts.physics.eval_ionize_pre_arm2 import _score_and_rr  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    DATA,
    SEV2_5M_V28_NAMES,
    _attach_fh_and_specuni,
    _load_specuni_panel_df,
    _v11_plugins,
)


def _attach_ood_gated_ionize(slots: pl.DataFrame, bundle, cols: tuple[str, ...]) -> pl.DataFrame:
    """Precompute `(1 - g) * z_within_formula(c)` using v12's exact Arm1 OOD gate `g`."""
    sl = slots.drop("e2e_p_absent") if "e2e_p_absent" in slots.columns else slots
    mem_mask = ((~sl["written"]) & sl["member"]).to_numpy()
    _, _, _, g_mem = bundle.arm1_within_formula.score_listed_with_gate(sl.filter(pl.Series(mem_mask)))
    g_full = np.full(sl.height, 0.5, dtype=np.float64)
    g_full[mem_mask] = g_mem
    ood = 1.0 - g_full

    new_cols = []
    for c in cols:
        x = pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)
        sd = x.std().over("qid", "formula").fill_null(0.0).fill_nan(0.0)
        z = (
            slots.select(
                pl.when(sd > 1e-4)
                .then(((x - x.mean().over("qid", "formula")) / sd).clip(-3.0, 3.0))
                .otherwise(0.0)
                .fill_null(0.0)
                .fill_nan(0.0)
            )
            .to_series()
            .to_numpy()
        )
        # Note: decision.py re-standardizes `ionize_*` by its std over (qid, formula) — which would cancel a
        # per-query constant `(1 - g)`! So we test exact `(1 - g)` scaling by injecting a non-re-standardized
        # `sd_neural_resid`-style centered column OR monkey-patching a clean wrapper.
        new_cols.append(pl.Series(f"ood_{c}", ood * z, dtype=pl.Float64))
    return slots.with_columns(new_cols)


def _score_v12_with_ood_ionize(
    slots: pl.DataFrame,
    owners: pl.DataFrame,
    bundle,
    sf_weights: slotfill.Weights,
    ood_col: str,
    w: float,
    key_map: dict[str, str],
    workers: int,
) -> tuple[np.ndarray, dict[str, str]]:
    """Apply `w * ood_col` (exact `(1 - g) * z_ionize`, zero re-normalization!) directly inside v12 Arm1."""
    # `sd_neural_resid` branch in decision.py centers to zero mean within (qid, formula) WITHOUT dividing by std!
    # So renaming `ood_col` -> `sd_neural_resid` gives exact `(1 - g) * z_ionize` inside BOTH cf and wf_anchor!
    sl = slots.with_columns(pl.col(ood_col).alias("sd_neural_resid"))
    a1 = bundle.arm1_within_formula
    wf_anc = copy.deepcopy(a1.wf_anchor_model)
    wf_anc["extra_plugin_cols"] = list(wf_anc["extra_plugin_cols"]) + ["sd_neural_resid"]
    wf_anc["extra_plugin_weights"] = list(wf_anc["extra_plugin_weights"]) + [float(w)]
    b_mod = dataclasses.replace(
        bundle,
        arm1_within_formula=dataclasses.replace(
            a1,
            extra_plugin_cols=tuple(a1.extra_plugin_cols) + ("sd_neural_resid",),
            extra_plugin_weights=tuple(a1.extra_plugin_weights) + (float(w),),
            wf_anchor_model=wf_anc,
        ),
    )
    return _score_and_rr(sl, owners, b_mod, sf_weights, key_map, workers)


def main() -> None:
    cache_dir = DATA / "tmp/v11_unify_20261203/caches"
    work_dir = DATA / "tmp/physics_trackd_20261203"
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v12_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v12_unify_bundle.json"))
    v28_dir = cache_dir / "su1m_v28"
    cols = ("ionize_v3_pres_minor", "ionize_v3_bpi_pres", "ionize_hyb_v1bpi_v3pres", "ionize_v1_bpi")
    t0 = time.monotonic()

    with Scope():
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1.slots, _ = apply_plugins(w1.slots, _v11_plugins(cache_dir, "w1"))
        w1.slots = _attach_fh_and_specuni(w1.slots, cache_dir / "fh_w1.parquet", _load_specuni_panel_df(cache_dir, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        w1.slots = w1.slots.join(pl.read_parquet(work_dir / "ionize_cache_w1.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")
        w1.slots = _attach_ood_gated_ionize(w1.slots, v12_bundle, cols)

        h1 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(cache_dir, "h1"))
        h1.slots = _attach_fh_and_specuni(h1.slots, cache_dir / "fh_h1.parquet", _load_specuni_panel_df(cache_dir, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        h1.slots = h1.slots.join(pl.read_parquet(work_dir / "ionize_cache_h1.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")
        h1.slots = _attach_ood_gated_ionize(h1.slots, v12_bundle, cols)

        np5 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(cache_dir, "np500"))
        np5.slots = _attach_fh_and_specuni(np5.slots, cache_dir / "fh_np500.parquet", _load_specuni_panel_df(cache_dir, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir))
        np5.slots = np5.slots.join(pl.read_parquet(work_dir / "ionize_cache_np500.parquet"), on=["qid", "ik14"], how="left", maintain_order="left")
        np5.slots = _attach_ood_gated_ionize(np5.slots, v12_bundle, cols)

        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        w1_qdf = w1_qdf.filter(pl.col("qid").is_in(w1.owners["qid"].to_list()))
        _, w1_meta = _build_obs_from_parquet(w1_qdf, DATA / "corpus/spectra.parquet", None, is_corpus=True)
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        _, np_meta = _build_obs_from_parquet(np_qdf, DATA / "bench/np-series/input-v1/input/spectra.parquet", DATA / "bench/np-series/input-v1/input/spectra_store")

        w1_qids = w1.owners["qid"].to_numpy()
        w1_fam = w1.owners["family"].to_numpy()
        w1_folds = make_family_folds(w1_fam, n_folds=5, seed=20261129)
        m_envnp = (w1.owners["pool"] == "np").to_numpy()
        m_dp = np.array([w1_meta[int(q)]["dual_pol"] for q in w1_qids], dtype=bool)
        m_fm = np.array([w1_meta[int(q)]["has_formate"] for q in w1_qids], dtype=bool)
        h1_fam = h1.owners["family"].to_numpy()
        np_fam = np5.owners["family"].to_numpy()
        m_npneg = np.array([np_meta[int(q)]["has_neg"] for q in np5.owners["qid"].to_numpy()], dtype=bool)
        m_npna = np.array([np_meta[int(q)]["has_na"] for q in np5.owners["qid"].to_numpy()], dtype=bool)

        key_map: dict[str, str] = {}
        b_w1, key_map = _score_and_rr(w1.slots, w1.owners, v12_bundle, sf_weights, key_map, 4)
        b_h1, key_map = _score_and_rr(h1.slots, h1.owners, v12_bundle, sf_weights, key_map, 4)
        b_np, key_map = _score_and_rr(np5.slots, np5.owners, v12_bundle, sf_weights, key_map, 4)

        out = {}
        ws = (0.0, 0.15, 0.30, 0.50, 0.75)
        for c in cols:
            oc = f"ood_{c}"
            grid = {0.0: b_w1}
            for w in ws[1:]:
                grid[w], key_map = _score_v12_with_ood_ionize(w1.slots, w1.owners, v12_bundle, sf_weights, oc, w, key_map, 4)
            oof = np.zeros_like(b_w1)
            fws = []
            for f in range(5):
                tr, va = w1_folds != f, w1_folds == f
                bw = max(ws, key=lambda w: float(grid[w][tr].mean()))
                fws.append(bw)
                oof[va] = grid[bw][va]
            full_w = max(ws, key=lambda w: float(grid[w].mean()))
            eval_w = full_w if full_w > 0.0 else 0.50
            h1_n, key_map = _score_v12_with_ood_ionize(h1.slots, h1.owners, v12_bundle, sf_weights, oc, eval_w, key_map, 4)
            np_n, key_map = _score_v12_with_ood_ionize(np5.slots, np5.owners, v12_bundle, sf_weights, oc, eval_w, key_map, 4)

            res = {
                "fold_ws": fws,
                "full_w": full_w,
                "eval_w": eval_w,
                "w1_oof": paired_family_bootstrap(b_w1, oof, w1_fam, draws=5000, seed=0),
                "w1_w": paired_family_bootstrap(b_w1, grid[eval_w], w1_fam, draws=5000, seed=1),
                "envnp": paired_family_bootstrap(b_w1[m_envnp], grid[eval_w][m_envnp], w1_fam[m_envnp], draws=5000, seed=2),
                "dp": paired_family_bootstrap(b_w1[m_dp], grid[eval_w][m_dp], w1_fam[m_dp], draws=5000, seed=3),
                "form": paired_family_bootstrap(b_w1[m_fm], grid[eval_w][m_fm], w1_fam[m_fm], draws=5000, seed=4),
                "h1": paired_family_bootstrap(b_h1, h1_n, h1_fam, draws=5000, seed=5),
                "np500": paired_family_bootstrap(b_np, np_n, np_fam, draws=5000, seed=6),
                "np_neg": paired_family_bootstrap(b_np[m_npneg], np_n[m_npneg], np_fam[m_npneg], draws=5000, seed=7),
                "np_na": paired_family_bootstrap(b_np[m_npna], np_n[m_npna], np_fam[m_npna], draws=5000, seed=8),
            }
            out[c] = res
            print(
                f"  [OOD-(1-g) v12] {c:24s} w={full_w:.2f}({eval_w:.2f}) folds={fws}\n"
                f"    W1_oof={res['w1_oof']['delta']:+.5f}{res['w1_oof']['ci95']} | W1_w={res['w1_w']['delta']:+.5f}{res['w1_w']['ci95']} R/H={res['w1_w']['rescues']}/{res['w1_w']['harms']} HG/HL={res['w1_w']['head_gained']}/{res['w1_w']['head_lost']}\n"
                f"    EnvNP={res['envnp']['delta']:+.5f} DP={res['dp']['delta']:+.5f} Form={res['form']['delta']:+.5f} | "
                f"H1={res['h1']['delta']:+.5f}{res['h1']['ci95']} R/H={res['h1']['rescues']}/{res['h1']['harms']} | "
                f"NP={res['np500']['delta']:+.5f}{res['np500']['ci95']} R/H={res['np500']['rescues']}/{res['np500']['harms']} NPneg={res['np_neg']['delta']:+.5f} NPna={res['np_na']['delta']:+.5f}",
                flush=True,
            )

    (work_dir / "part1d_v12_ood_gate.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
