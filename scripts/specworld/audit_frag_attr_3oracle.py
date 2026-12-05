"""Clean-slate 3-oracle decomposition of exact-formula isomer discrimination ceiling vs formula & recall misses
on H1-k128, NP500-k128, and W1 (strict_2736, C1, C2, C3, EnvNP) against SpecUni v29 NoRAG & v30 Stage2a Clean.

Zero sealed H2 access, zero NIST, zero pc_sids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.specworld.data import check_unsealed  # noqa: E402


def _compute_3oracle_panel(
    panel_name: str,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    scores_df: pl.DataFrame,
    score_col: str,
    *,
    id_col: str = "bag_id",
) -> dict:
    """Exact 3-oracle decomposition separating:
      - actual_mrr25: current scorer MRR@25
      - oracle_exact_formula_mrr25: MRR@25 if ALL exact-formula rivals (`formula == truth_formula`) lost to truth
        (only wrong-formula rivals that beat truth remain ahead)
      - oracle_formula_mrr25: MRR@25 if ALL wrong-formula rivals lost to truth
        (only exact-formula rivals that beat truth remain ahead)
      - oracle_recall_mrr25: 1.0 if truth in slate else 0.0 (ceiling)
    Thus:
      - `exact_formula_within_channel_gain = oracle_exact_formula_mrr25 - actual_mrr25` (exact-formula isomer opp!)
      - `cross_formula_gain = oracle_formula_mrr25 - actual_mrr25`
      - `recall_gap = 1.0 - oracle_recall_mrr25`
    """
    n_q = bags_df.height
    truth_f = bags_df.select(id_col, pl.col("truth_formula").cast(pl.String))
    sc_sub = scores_df.select(id_col, "ik14", pl.col(score_col).cast(pl.Float64).alias("_sc"))
    joined = (
        cands_df.select(id_col, "ik14", pl.col("formula").cast(pl.String), pl.col("is_true").cast(pl.Boolean))
        .join(truth_f, on=id_col, how="inner")
        .join(sc_sub, on=[id_col, "ik14"], how="left")
        .with_columns(
            pl.col("_sc").fill_null(-1e9),
            (pl.col("formula") == pl.col("truth_formula")).alias("same_formula"),
        )
    )
    # Deduplicate by (id_col, ik14) taking best score (matching metric_key semantics)
    dedup = joined.group_by([id_col, "ik14"]).agg(
        pl.col("_sc").max().alias("_sc"),
        pl.col("is_true").any().alias("is_true"),
        pl.col("same_formula").any().alias("same_formula"),
    )

    actual_sum = 0.0
    oracle_sf_sum = 0.0
    oracle_xf_sum = 0.0
    recall_sum = 0.0
    n_truth_present = 0
    n_beaten_by_sf_only = 0
    n_beaten_by_xf_any = 0
    n_has_sf_rivals = 0
    sf_rival_counts: list[int] = []

    for _, g in dedup.group_by(id_col, maintain_order=False):
        t_mask = g["is_true"].to_numpy()
        if not t_mask.any():
            continue
        n_truth_present += 1
        recall_sum += 1.0
        sc = g["_sc"].to_numpy()
        sf = g["same_formula"].to_numpy()
        t_sc = float(sc[t_mask].max())
        # Strict ties broken pessimistically/ordinally: count strictly better + half ties? Match ordinal rank:
        neg = ~t_mask
        n_sf_rivals = int((neg & sf).sum())
        sf_rival_counts.append(n_sf_rivals)
        if n_sf_rivals > 0:
            n_has_sf_rivals += 1
        better_all = int((neg & (sc > t_sc)).sum())
        better_sf = int((neg & sf & (sc > t_sc)).sum())
        better_xf = int((neg & (~sf) & (sc > t_sc)).sum())

        rk_actual = 1 + better_all
        rk_oracle_sf = 1 + better_xf   # if exact-formula isomer discrimination were perfect!
        rk_oracle_xf = 1 + better_sf   # if formula discrimination were perfect!

        actual_sum += (1.0 / rk_actual) if rk_actual <= 25 else 0.0
        oracle_sf_sum += (1.0 / rk_oracle_sf) if rk_oracle_sf <= 25 else 0.0
        oracle_xf_sum += (1.0 / rk_oracle_xf) if rk_oracle_xf <= 25 else 0.0
        if better_sf > 0 and better_xf == 0:
            n_beaten_by_sf_only += 1
        if better_xf > 0:
            n_beaten_by_xf_any += 1

    denom = float(max(1, n_q))
    act = actual_sum / denom
    osf = oracle_sf_sum / denom
    oxf = oracle_xf_sum / denom
    rec = recall_sum / denom
    return {
        "panel": panel_name,
        "score_col": score_col,
        "n_queries": n_q,
        "n_truth_present": n_truth_present,
        "recall_ceiling": round(rec, 5),
        "recall_miss_gap": round(1.0 - rec, 5),
        "actual_mrr25": round(act, 5),
        "oracle_perfect_exact_formula_mrr25": round(osf, 5),
        "exact_formula_opp_bound": round(osf - act, 5),
        "oracle_perfect_cross_formula_mrr25": round(oxf, 5),
        "cross_formula_opp_bound": round(oxf - act, 5),
        "total_ranking_gap": round(rec - act, 5),
        "exact_formula_share_of_ranking_gap": round((osf - act) / max(rec - act, 1e-9), 4),
        "n_has_sf_rivals": n_has_sf_rivals,
        "median_sf_rivals": float(np.median(sf_rival_counts)) if sf_rival_counts else 0.0,
        "n_beaten_by_sf_only": n_beaten_by_sf_only,
        "n_beaten_by_xf_any": n_beaten_by_xf_any,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=_DATA_ROOT / "data/tmp/frag_attr_scorer_v1_20261205/audit_3oracle.json",
    )
    args = ap.parse_args()
    out_p = check_unsealed(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    data = _DATA_ROOT / "data"
    v29_dir = data / "tmp/specuni_v30_libopen2_recip_c1v4_20261205/v29_norag_ref"
    v30_dir = data / "tmp/specuni_v30_libopen2_recip_c1v4_20261205/gate_v30_s2a_clean"

    report: dict = {"models": {}}
    panel_specs = [
        (
            "H1-k128",
            data / "tmp/iso_unified_20261124/eval/h1-k128",
            v29_dir / "v29_h1.parquet",
            v30_dir / "v30_s2a_clean_h1.parquet",
            True,
        ),
        (
            "NP500-k128",
            data / "tmp/iso_unified_20261124/eval/np500-k128",
            v29_dir / "v29_np500.parquet",
            v30_dir / "v30_s2a_clean_np500.parquet",
            True,
        ),
        (
            "W1-strict2736",
            data / "tmp/iso_unified_20261124/eval/w1",
            v29_dir / "v29_w1.parquet",
            v30_dir / "v30_s2a_clean_w1.parquet",
            False,
        ),
    ]

    for mtag, idx in (("v29_norag", 2), ("v30_s2a_clean", 3)):
        report["models"][mtag] = {}
        for pname, ev_dir, p29, p30, filter_primary in panel_specs:
            sc_path = p29 if idx == 2 else p30
            bags = pl.read_parquet(ev_dir / "bags.parquet")
            if filter_primary and "variant" in bags.columns:
                bags = bags.filter(pl.col("variant") == "primary")
            elif pname == "W1-strict2736":
                # strict_2736 drops the 14 non-strict bags matching SpecUni eval
                sc_tmp = pl.read_parquet(sc_path, columns=["bag_id"]).unique()
                bags = bags.join(sc_tmp, on="bag_id", how="inner")
            cands = pl.read_parquet(ev_dir / "lists_s3.parquet")
            scores = pl.read_parquet(sc_path)
            for scol in ("specuni_score", "specuni_ll_fwd"):
                key = f"{pname}__{scol}"
                report["models"][mtag][key] = _compute_3oracle_panel(pname, bags, cands, scores, scol)
            if pname == "W1-strict2736":
                for sname, expr in (
                    ("W1-C2", pl.col("cls") == "C2"),
                    ("W1-C3", pl.col("cls") == "C3"),
                    ("W1-EnvNP", pl.col("pool") == "np"),
                    ("W1-C1", pl.col("cls") == "C1"),
                ):
                    sub_b = bags.filter(expr)
                    for scol in ("specuni_score", "specuni_ll_fwd"):
                        report["models"][mtag][f"{sname}__{scol}"] = _compute_3oracle_panel(
                            sname, sub_b, cands, scores, scol
                        )

    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_p}")
    for mtag, d in report["models"].items():
        print(f"\n=== {mtag} ===")
        for k, v in d.items():
            if k.endswith("__specuni_score") or k.startswith(("H1-k128", "NP500-k128", "W1-strict2736")):
                print(
                    f"  {k:34s} | act={v['actual_mrr25']:.5f} | +SF_opp={v['exact_formula_opp_bound']:+.5f} "
                    f"(-> {v['oracle_perfect_exact_formula_mrr25']:.5f}) | +XF_opp={v['cross_formula_opp_bound']:+.5f} "
                    f"| rec={v['recall_ceiling']:.5f} | SF_share={v['exact_formula_share_of_ranking_gap']:.1%} "
                    f"| med_SF_riv={v['median_sf_rivals']:.0f}"
                )


if __name__ == "__main__":
    main()
