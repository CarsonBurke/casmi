"""Paired readout of a PoE arm against a matched reference arm (both OOF per-query RR from casmi.studies.poe).

    compare.py ARM_OOF.npy REF_OOF.npy [--shortlist ...]
Prints the headline and LB-mix deltas (pool x class stratified bootstrap CI), cells and route strata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from casmi.studies import poe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    q = (pl.read_parquet(poe.QUERIES).with_columns(pl.col("wh").fill_null(0.0))
         .join(pl.read_parquet(poe.FOLDS), on="qid", how="inner").sort("qid"))
    arm, ref = np.load(args.arm), np.load(args.ref)
    t = pl.read_parquet(poe.SHORT, columns=["qid", "ik14", "is_true", "n_routes", "guided_routes"]).sort("qid", "ik14")
    routes = poe.route_count(t, q["qid"].to_numpy())
    r = poe.readout(q, arm, ref) | {"strata": poe.strata(q, routes, arm, ref)}
    m = r["lb_mix"]
    print(f"headline {r['headline']:.4f} vs ref {r['ref_headline']:.4f}: {r['delta']:+.4f} "
          f"[{r['delta_ci90'][0]:+.4f}, {r['delta_ci90'][1]:+.4f}] P {r['p_gt0']:.2f}")
    print(f"LB mix   {m['headline']:.4f} vs ref {m['ref_headline']:.4f}: {m['delta']:+.4f} "
          f"[{m['delta_ci90'][0]:+.4f}, {m['delta_ci90'][1]:+.4f}] P {m['p_gt0']:.2f}")
    for group in ("cells", "novelty"):
        for c, v in r[group].items():
            print(f"   {c:10s} mass {v['mass']:.3f} arm {v['arm']:.4f} ref {v['ref']:.4f} {v['delta']:+.4f}")
    # Unweighted per-stratum paired deltas with a bootstrap SE, including e180 (zero headline weight).
    rng = np.random.default_rng(0)
    for (pool, cls), g in q.with_row_index("i").group_by("pool", "cls", maintain_order=True):
        i = g["i"].to_numpy()
        d = arm[i] - ref[i]
        bs = rng.choice(d, (2000, len(d))).mean(1)
        print(f"   {pool}/{cls:3s} n {len(i):4d} arm {arm[i].mean():.4f} ref {ref[i].mean():.4f} "
              f"{d.mean():+.4f} (90% [{np.quantile(bs, .05):+.4f}, {np.quantile(bs, .95):+.4f}]; changed {np.mean(d != 0):.2f})")
    if args.json:
        args.json.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
