"""Live `v10-Native` head-to-head, drift forensics, 3-way Head-1 diversity, and ensemble replay for `SpecUni v29-CleanScratch`.

Splices `v29_clean_v26_sev2_pf3` live `v10-Native` (`SpecEmbed-v2` 406k + `PF3 0.70`) per-model tapes
with cached bit-identical-slate tapes from:
  - `data/tmp/specuni_v28_scratch_20261203/live_v10/{h1,np500}` (`v28_scratch_v26_sev2_pf3`)
  - `data/tmp/specuni_v27_physics12k_sev2_20261202/live_v10_h2h/{h1,np500}` (`v26_physics_sev2_pf3`)
  - `data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h/{h1,np500}` (`v21_zeroce_peakduel_sev2_pf3`, `data10x_v1_sev2_pf3`)
  - `data/tmp/specuni_stage2b_sev2_all4_20261202/{live_h1_sg/h1,live_np500/np500}` (`v7_arch_sev2_pf3`, `v25_freshtrunk_sev2_pf3`, `data10x_v3_sev2_pf3`, `v23_scale384_sev2_pf3`)

Strict compliance: ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[2]
_REPO_ROOT = (
    _HERE
    if (_HERE / "data/library").exists()
    else (_HERE.parents[1] if len(_HERE.parents) > 1 and (_HERE.parents[1] / "data/library").exists() else _HERE)
)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.v8_unify.replay import (  # noqa: E402
    load_h1_panel,
    load_np500_panel,
)
from casmi.v8_unify.replay import paired_family_bootstrap as paired_family_bootstrap_v8  # noqa: E402
from scripts.specuni.analyze_v27_live import (  # noqa: E402
    _drift_forensics,
    _load_per_model,
    _score_live_arm,
)
from scripts.specuni.analyze_v28_live import (  # noqa: E402
    _assert_same_slate,
    _live_corr,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Analyze live v10-Native results for SpecUni v29-CleanScratch")
    ap.add_argument("--v29-live-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v29_clean_scratch_20261203/live_v10")
    ap.add_argument("--v28-live-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v28_scratch_20261203/live_v10")
    ap.add_argument("--v27-live-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v27_physics12k_sev2_20261202/live_v10_h2h")
    ap.add_argument("--sev2-406k-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h")
    ap.add_argument("--sev2-all4-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_stage2b_sev2_all4_20261202")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "data/tmp/specuni_v29_clean_scratch_20261203/live_v10_analysis.json")
    args = ap.parse_args(argv)

    h1_owners = load_h1_panel(_REPO_ROOT / "data").owners
    np_owners = load_np500_panel(_REPO_ROOT / "data").owners

    V29 = "v29_clean_v26_sev2_pf3"
    V28 = "v28_scratch_v26_sev2_pf3"
    V26 = "v26_physics_sev2_pf3"
    V21 = "v21_zeroce_peakduel_sev2_pf3"
    D10X1 = "data10x_v1_sev2_pf3"
    D10X3 = "data10x_v3_sev2_pf3"
    V7 = "v7_arch_sev2_pf3"
    V23 = "v23_scale384_sev2_pf3"
    V25 = "v25_freshtrunk_sev2_pf3"

    arms: dict[str, list[str]] = {
        "solo_v29_sev2": [V29],
        "solo_v28_sev2": [V28],
        "solo_v26_sev2": [V26],
        "solo_d10x1_sev2": [D10X1],
        "solo_v7_sev2": [V7],
        "pair_v29_v28": [V29, V28],
        "pair_v29_v26": [V29, V26],
        "pair_v29_d10x1": [V29, D10X1],
        "pair_v29_v7": [V29, V7],
        "pair_v28_v26": [V28, V26],
        "pair_v28_d10x1": [V28, D10X1],
        "tri_v29_v28_v26": [V29, V28, V26],
        "tri_v29_v28_d10x1": [V29, V28, D10X1],
        "tri_v29_v26_d10x1": [V29, V26, D10X1],
        "tri_v28_v26_d10x1": [V28, V26, D10X1],
        "quad_v29_v28_v26_d10x1": [V29, V28, V26, D10X1],
        "quad_v29_v28_d10x1_v7": [V29, V28, D10X1, V7],
        "quad_v28_v26_d10x1_v7": [V28, V26, D10X1, V7],
        "quint_v29_v28_v26_d10x1_v7": [V29, V28, V26, D10X1, V7],
        "sev2_5m_v25": [D10X1, V7, V23, D10X3, V25],
        "sev2_5m_v25_plus_v29": [V29, D10X1, V7, V23, D10X3, V25],
        "sev2_5m_v25_plus_v28": [V28, D10X1, V7, V23, D10X3, V25],
        "sev2_5m_v25_plus_v28_v29": [V29, V28, D10X1, V7, V23, D10X3, V25],
        "sev2_6m_plus_v28_v26": [V28, V26, D10X1, V7, D10X3, V25],
        "sev2_7m_plus_v29_v28_v26": [V29, V28, V26, D10X1, V7, D10X3, V25],
        "sev2_8m_all": [V29, V28, V26, V21, D10X1, V7, D10X3, V25],
    }

    report: dict = {"panels": {}}
    panel_specs = (
        ("h1", h1_owners, args.sev2_all4_dir / "live_h1_sg/h1"),
        ("np500", np_owners, args.sev2_all4_dir / "live_np500/np500"),
    )

    for pname, owners, all4_pdir in panel_specs:
        pdir_v29 = args.v29_live_dir / pname
        if not (pdir_v29 / "per_model.npz").is_file():
            continue
        slate = pl.read_parquet(pdir_v29 / "scored_slate.parquet")
        pm = _load_per_model(pdir_v29 / "per_model.npz")

        for src_label, src_dir in (
            ("v28", args.v28_live_dir / pname),
            ("v27", args.v27_live_dir / pname),
            ("sev2_406k", args.sev2_406k_dir / pname),
            ("sev2_all4", all4_pdir),
        ):
            if (src_dir / "per_model.npz").is_file() and (src_dir / "scored_slate.parquet").is_file():
                s_other = pl.read_parquet(src_dir / "scored_slate.parquet")
                _assert_same_slate(slate, s_other, f"{pname}:{src_label}")
                for k, v in _load_per_model(src_dir / "per_model.npz").items():
                    if k not in pm:
                        pm[k] = v

        drift: dict = {}
        for k in (V29, V28, V26, D10X1, V7):
            if k in pm:
                drift[k] = _drift_forensics(slate, owners, pm[k]["rag"], pm[k]["norag"], pm[k]["p_absent"])

        corrs: dict = {}
        if V29 in pm:
            for rk in (V28, V26, D10X1, V7):
                if rk in pm:
                    corrs[f"v29_vs_{rk}"] = {
                        fld: _live_corr(slate, pm[V29][fld], pm[rk][fld])
                        for fld in ("fwd", "norag", "rag")
                    }
        if V28 in pm and V26 in pm:
            corrs[f"v28_vs_{V26}"] = {
                fld: _live_corr(slate, pm[V28][fld], pm[V26][fld])
                for fld in ("fwd", "norag", "rag")
            }

        arm_res: dict = {}
        per_q_def: dict[str, np.ndarray] = {}
        fams = owners["truth_key"].to_numpy()
        for aname, keys in arms.items():
            if not all(k in pm for k in keys):
                continue
            r_def, rr_def = _score_live_arm(slate, owners, pm, keys, workers=4, use_norag=False)
            r_nr, _ = _score_live_arm(slate, owners, pm, keys, workers=4, use_norag=True)
            r_c5, _ = _score_live_arm(slate, owners, pm, keys, workers=4, rag_delta_cap=5.0, use_norag=False)
            arm_res[aname] = {
                "def_mrr25": r_def["mrr25"],
                "def_t1": r_def["top1"],
                "cap5_mrr25": r_c5["mrr25"],
                "norag_mrr25": r_nr["mrr25"],
                "rag_lift": round(r_def["mrr25"] - r_nr["mrr25"], 5),
                "models": keys,
            }
            per_q_def[aname] = rr_def

        boots: dict = {}
        for label, a_k, b_k in (
            ("solo_v29_vs_v28", "solo_v29_sev2", "solo_v28_sev2"),
            ("solo_v29_vs_v26", "solo_v29_sev2", "solo_v26_sev2"),
            ("pair_v29_v28_vs_v28", "pair_v29_v28", "solo_v28_sev2"),
            ("pair_v29_v26_vs_v26", "pair_v29_v26", "solo_v26_sev2"),
            ("tri_v29_v28_v26_vs_pair_v28_v26", "tri_v29_v28_v26", "pair_v28_v26"),
            ("tri_v29_v28_d10x1_vs_tri_v28_v26_d10x1", "tri_v29_v28_d10x1", "tri_v28_v26_d10x1"),
            ("quad_v29_v28_v26_d10x1_vs_tri_v28_v26_d10x1", "quad_v29_v28_v26_d10x1", "tri_v28_v26_d10x1"),
            ("quint_v29_v28_v26_d10x1_v7_vs_quad_v28_v26_d10x1_v7", "quint_v29_v28_v26_d10x1_v7", "quad_v28_v26_d10x1_v7"),
            ("sev2_5m_v25_plus_v28_v29_vs_sev2_5m_v25", "sev2_5m_v25_plus_v28_v29", "sev2_5m_v25"),
            ("sev2_5m_v25_plus_v28_v29_vs_sev2_5m_v25_plus_v28", "sev2_5m_v25_plus_v28_v29", "sev2_5m_v25_plus_v28"),
            ("sev2_7m_plus_v29_v28_v26_vs_sev2_6m_plus_v28_v26", "sev2_7m_plus_v29_v28_v26", "sev2_6m_plus_v28_v26"),
            ("sev2_7m_plus_v29_v28_v26_vs_sev2_5m_v25", "sev2_7m_plus_v29_v28_v26", "sev2_5m_v25"),
        ):
            if a_k in per_q_def and b_k in per_q_def:
                boots[label] = paired_family_bootstrap_v8(per_q_def[b_k], per_q_def[a_k], fams)

        report["panels"][pname] = {
            "n_rows": slate.height,
            "available_models": sorted(pm.keys()),
            "drift_forensics": drift,
            "live_pairwise_corr": corrs,
            "arms": arm_res,
            "paired_bootstraps": boots,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[analyze_v29_live] wrote {args.out}", flush=True)
    for pname, pdata in report["panels"].items():
        print(f"\n=== LIVE {pname.upper()} ({pdata['n_rows']} rows) ===", flush=True)
        for aname, arec in pdata["arms"].items():
            print(
                f"  {aname:36s} def={arec['def_mrr25']:.5f} (T1 {arec['def_t1']*100:5.2f}%) "
                f"norag={arec['norag_mrr25']:.5f} lift={arec['rag_lift']:+.5f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
