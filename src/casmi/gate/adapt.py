"""Adapt the gate's absent-truth prior to a test population from its own unlabelled posteriors.

    python -m casmi.gate.adapt /abs/data/bench/v3 /abs/data/tmp/gate_20261120/run2

The gate is a posterior P(truth not among the catalogue rows | evidence) fitted at its training share of such
queries. Under label shift (the evidence given present/absent is fixed, only the share moves) the posterior odds
scale by the prior odds ratio, and the test share is the fixed point of mean adjusted posterior (Saerens, Latinne
and Decaestecker 2002) over the test queries: no labels needed. A served lab supplies its own queries.

Reads per held-out population, all on the release's ordered rows and against the archived .510 order:
  trained   the gate as fitted
  em        prior moved to the EM estimate from that population's own gate outputs
  oracle    prior moved to the population's true share (the ceiling of any prior estimate)
Populations: each held-out panel of the leave-one-panel-out fits (a lab the gate never saw), and dev reweighted to
fixed absent shares (labels set the weights, the EM sees only weighted posteriors).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.bench import Bench
from casmi.gate.run import PREVALENCE, Reader, weighted_interval

ITERATIONS = 1000


def logit(p: np.ndarray | float) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def em_share(gate: np.ndarray, train_share: np.ndarray, weights: np.ndarray | None = None) -> float:
    """The population share of absent truths that the adjusted posteriors reproduce on average."""
    w = np.ones(len(gate)) if weights is None else weights
    base = logit(np.clip(gate, 1e-12, 1 - 1e-12)) - logit(train_share)
    share = float(np.average(gate, weights=w))
    for _ in range(ITERATIONS):
        new = float(np.average(1 / (1 + np.exp(-(base + logit(share)))), weights=w))
        if abs(new - share) < 1e-10:
            break
        share = new
    return share


def shifted(scores: np.ndarray, written: np.ndarray, row_query: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Row scores with each query's write channel moved by its log prior-odds shift (catalogue rows unchanged)."""
    return np.where(written, scores + shift[row_query], scores)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("run", type=Path, help="a casmi.gate.run output directory")
    args = ap.parse_args()
    root = json.loads((args.pack / "binding.json").read_text())
    bench = Bench(args.pack / "dev", Path(root["request"]["data"]))
    reader = Reader(bench)
    result = json.loads((args.run / "result.json").read_text())
    q = pl.read_parquet(args.run / "per_query.parquet")
    absent = q["absent"].to_numpy()
    panel = q["panel"].to_numpy()
    strata = q["stratum"].to_numpy()
    written = bench.rows["written"]
    row_query = np.repeat(np.arange(len(q)), np.diff(bench.query_off))
    release = q["rr_release"].to_numpy()
    out = {"panels": {}, "prevalence": []}
    for name in ("nomem_lopo", "full_lopo", "const_lopo"):
        scores = np.load(args.run / f"scores_{name}.npy")
        gate = q[f"absent_{name}"].to_numpy()
        train_share = np.empty(len(q))
        for fit in result["variants"][name]["fits"]:
            train_share[panel == fit["split"]] = fit["train_absent_share"]
        # Each held-out lab adapts on its own queries.
        shares = {"trained": train_share.copy(), "em": np.empty(len(q)), "oracle": np.empty(len(q))}
        for p in ("pub", "np", "e180"):
            m = panel == p
            shares["em"][m] = em_share(gate[m], train_share[m])
            shares["oracle"][m] = absent[m].mean()
            out["panels"].setdefault(name, {})[p] = {
                "train_share": float(train_share[m][0]), "em_share": float(shares["em"][m][0]),
                "true_share": float(absent[m].mean()), "mean_gate": float(gate[m].mean())}
        rr = {mode: reader.rr(shifted(scores, written, row_query, logit(s) - logit(train_share)))
              for mode, s in shares.items()}
        if not np.allclose(rr["trained"], q[f"rr_{name}"].to_numpy()):
            raise ValueError(f"{name}: re-read differs from the run's own read")
        for mode, values in rr.items():
            for p in ("all", "pub", "np", "e180"):
                m = np.ones(len(q), bool) if p == "all" else panel == p
                mean, ci = weighted_interval(values[m] - release[m], np.ones(m.sum()), strata[m])
                out["panels"][name].setdefault("reads", []).append(
                    {"mode": mode, "panel": p, "rr": float(values[m].mean()), "delta_release": mean, "ci95": list(ci)})
        # Dev reweighted to a fixed absent share: EM sees the weighted gate outputs of the whole population.
        base = absent.mean()
        for target in PREVALENCE:
            w = np.where(absent, target / base, (1 - target) / (1 - base))
            est = np.full(len(q), em_share(gate, train_share, w))
            row = {"variant": name, "absent_share": target, "em_share": float(est[0])}
            for mode, s in (("trained", train_share), ("em", est), ("oracle", np.full(len(q), target))):
                values = reader.rr(shifted(scores, written, row_query, logit(s) - logit(train_share)))
                mean, ci = weighted_interval(values - release, w, strata)
                row[mode] = {"delta_release": mean, "ci95": list(ci)}
            out["prevalence"].append(row)
    receipt.write(args.run / "adapt.json", out)
    for name, block in out["panels"].items():
        print(name, {p: (round(v["train_share"], 3), round(v["em_share"], 3), round(v["true_share"], 3))
                     for p, v in block.items() if p != "reads"})
        for r in block["reads"]:
            print(f"   {r['mode']:8} {r['panel']:5} {r['delta_release']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")
    for row in out["prevalence"]:
        print(row["variant"], row["absent_share"], round(row["em_share"], 3),
              {m: round(row[m]["delta_release"], 4) for m in ("trained", "em", "oracle")})


if __name__ == "__main__":
    main()
