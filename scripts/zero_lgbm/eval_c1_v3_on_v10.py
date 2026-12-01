"""Evaluate C1NeuralMatcher v3 operating points on top of v8_unify bundles (v10-pure-neural vs v9.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi import compile_cache  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.isoformer.c1_matcher import compute_c1_fusion_boost  # noqa: E402
from casmi.v8_unify.decision import load_bundle, score_bundle  # noqa: E402
from casmi.v8_unify.plugins import build_plugin_manifest  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    issue_top25_from_scores,
    load_w1_held_panel,
)

MAIN_DATA = Path("/home/marvin/Documents/repositories/casmi/data")
C1_V3_W1 = MAIN_DATA / "tmp/c1_matcher_v3_20261201/w1_c1_scores.parquet"

OPERATING_POINTS = (
    ("base_no_c1", None),
    ("p3_prob0.90_w35", {"prob_thresh": 0.90, "weight": 35.0, "min_peaks": 3, "margin_mode": "none"}),
    ("add_p0.80_w35", {"prob_thresh": 0.80, "weight": 35.0, "min_peaks": 2, "margin_mode": "none"}),
    ("soft_p0.60_s0.25_w40", {"prob_thresh": 0.60, "weight": 40.0, "min_peaks": 2, "margin_mode": "soft", "margin_scale": 0.25}),
)


def _slice_metrics(owners: pl.DataFrame, rr: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    out["w1_all"] = round(float(np.mean(rr)), 5)
    disj = owners["is_disjoint"].to_numpy()
    out["w1_disj"] = round(float(np.mean(rr[disj])), 5)
    # Disjoint class-mix
    sub_o = owners.filter(pl.Series(disj))
    cls_arr = sub_o["cls"].to_numpy()
    w_mix = np.zeros(len(cls_arr), dtype=np.float64)
    for c, sh in (("C1", 0.16), ("C2", 0.45), ("C3", 0.39)):
        cm = cls_arr == c
        if cm.any():
            w_mix[cm] = sh / cm.sum()
    out["w1_dmix"] = round(float(np.dot(w_mix, rr[disj]) / max(w_mix.sum(), 1e-12)), 5)
    for col in ("weight_median", "weight_host_median"):
        if col in owners.columns:
            w = owners[col].fill_null(0.0).to_numpy().astype(np.float64)
            vd = (w > 0) & disj
            if vd.any():
                out["w1_dchem"] = round(float(np.dot(w[vd], rr[vd]) / w[vd].sum()), 5)
                break
    c1_m = (owners["cls"] == "C1").to_numpy()
    out["w1_c1"] = round(float(np.mean(rr[c1_m])), 5)
    if "pool" in owners.columns:
        np_m = (owners["pool"] == "np").to_numpy()
        if np_m.any():
            out["env_np250"] = round(float(np.mean(rr[np_m])), 5)
        e180_m = (owners["pool"] == "e180").to_numpy()
        if e180_m.any():
            out["e180"] = round(float(np.mean(rr[e180_m])), 5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--specuni-dir", type=Path, required=True)
    ap.add_argument("--s1u-dir", type=Path, default=None)
    ap.add_argument("--fwd5-dir", type=Path, default=None)
    ap.add_argument("--c1-w1", type=Path, default=C1_V3_W1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    workers = min(compile_cache.grant(), 4)
    extra = build_plugin_manifest(
        specuni={"w1": args.specuni_dir / "w1.parquet"},
        s1u=({"w1": args.s1u_dir / "w1.parquet"} if args.s1u_dir is not None else None),
        forward_v5=({"w1": args.fwd5_dir / "w1.parquet"} if args.fwd5_dir is not None else None),
    )["w1"]

    w1 = load_w1_held_panel(MAIN_DATA, extra_plugins=extra)
    sf_weights = slotfill.Weights.load(MAIN_DATA / SLOT_WEIGHTS_REL)
    bundle = load_bundle(args.bundle)
    base_scores, _ = score_bundle(w1.slots, bundle, sf_weights, arm="arm2")

    c1_raw = pl.read_parquet(args.c1_w1)
    c1_ik = (
        c1_raw.with_columns(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("key").str.slice(0, 14).alias("ik14"),
        )
        .group_by(["bag_id", "ik14"])
        .agg(
            pl.col("c1_prob").max(),
            pl.col("c1_max_n_matched").max(),
        )
    )

    results = {"bundle": str(args.bundle), "operating_points": {}}
    key_map: dict[str, str] = {}
    for op_name, cfg in OPERATING_POINTS:
        if cfg is None:
            sc = base_scores
        else:
            boost_df = compute_c1_fusion_boost(c1_ik, **cfg).rename({"bag_id": "qid"})
            joined = w1.slots.select("qid", "ik14").join(
                boost_df.select("qid", "ik14", "_boost"), on=["qid", "ik14"], how="left", maintain_order="left"
            )
            sc = base_scores + joined["_boost"].fill_null(0.0).to_numpy()
        iss, key_map = issue_top25_from_scores(w1.slots, sc, key_map, workers=workers)
        rr, _, key_map = eval_issued_rr(iss, w1.owners, key_map, workers=workers)
        m = _slice_metrics(w1.owners, rr)
        results["operating_points"][op_name] = m
        print(f"  [{op_name:22s}] {m}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
