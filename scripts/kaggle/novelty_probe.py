"""Size novelty probes: .510's answers only where a runtime novelty gate g is low, or only its far answers.

g, as the notebook can compute it without new models: the median, over a query's first 10 issued .510 answers, of
each answer's Tanimoto to its nearest training-corpus structure with a different key. That is
`casmi.eval.coverage.library_coverage`, the same function as the truth's band `nn_lib`, against the corpus the
assets already ship (`corpus/structures.parquet`, 274,194 structures). The served stack's own issued list stands in
for judge's kin2 + 2 * inverse top 10.

On eval (2,749 queries, the exact .510 lists from Astra's roster) this reports how g tracks the truth's band
(Spearman with nn_lib, by pool), the gate's size and the .510 credit inside it per band, and the probe's prediction,
SD and separation when the board's far-truth share (nn_lib < .4) is eval-like, .10, .20 or .30. Eval's pub mix stands
in for everything else, reweighted between the far and near strata.

Beside the query mask it sizes the row mask on the same function: every answer whose own coverage is at or above the
threshold becomes a placeholder. A matching answer is the truth, so its coverage is the truth's nn_lib and the probe
reads the board's far-truth credit exactly (f * RR_far), with no leak from near truths.

With `--bank` the gate is the judge's own (`casmi.judge.gate` on branch judge, loaded from its file): each answer's
largest Morgan Tanimoto to the judge model's training owners (an answer that is an owner counts 1.0), and the truth's
band is the same measure of the truth (`nn_owner`), the band where R2 found the judge's value (far: < .4). Both
masks then read the judge's own population: the row mask the board's far-from-owner credit exactly.

    python scripts/kaggle/novelty_probe.py [--workers 6] [--bank data/judge/gate/owners_all.npz] [--out FILE]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi.eval.coverage import library_coverage

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ROSTER = DATA / "tmp/toys_20261119/astra/challenge_native_sim/binding"
JUDGE_GATE = Path("/home/marvin/Documents/repositories/casmi/.worktrees/judge/src/casmi/judge/gate.py")
N_BOARD = 133
TOP = 10
FAR = 0.4
GATES = (0.4, 0.5)
FAR_SHARES = (None, 0.10, 0.20, 0.30)  # None: eval's pub share


def judge_gate():
    spec = importlib.util.spec_from_file_location("judge_gate", JUDGE_GATE)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def owner_nearest(smiles: list[str], bank) -> np.ndarray:
    """The judge gate's per-structure measure: largest Tanimoto to any owner, NaN where RDKit cannot parse."""
    gate = judge_gate()
    bits, ok = gate.fingerprints(smiles)
    return np.where(ok, bank.nearest(bits, chunk=128), np.nan)  # 128 x owners float32 temporaries, not 512


def gate_values(workers: int, bank=None) -> pl.DataFrame:
    """Per query g, the median of its first `TOP` issued .510 answers' nearness (NaN-skipping, as the judge's)."""
    keys = ["qid", "source", "ik14", "metric_key"]
    roster = pl.read_parquet(ROSTER / "roster_base.parquet", columns=[*keys, "old_rank"])
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet", columns=[*keys, "issued_smiles"])
    top = (roster.filter(pl.col("old_rank") <= TOP)
           .join(rows, on=keys, how="left", validate="1:1"))
    assert top["issued_smiles"].null_count() == 0
    unique = top.select("ik14", "issued_smiles").unique("ik14")
    if bank is None:
        nn = library_coverage(unique["issued_smiles"].to_list(), unique["ik14"].to_list(), workers)
    else:
        nn = owner_nearest(unique["issued_smiles"].to_list(), bank)
    return (top.join(unique.select("ik14", nn=pl.Series(nn)), on="ik14")
            .group_by("qid").agg(g=pl.col("nn").drop_nans().median(), answers=pl.len()))


def gate_column(kind: str) -> str:
    """A query mask gates on g; a row mask keeps the truth exactly when its own measure is below the threshold."""
    return "g" if kind == "query" else "nn_lib"


GATES_BY_BANK = {False: GATES, True: (0.45, 0.5)}  # the judge's R2 reading: far truths mostly under g ~ .45-.5


def board(x: pl.DataFrame, f: float | None, gate: float, kind: str) -> dict:
    """The probe on a board with far-truth share f (pub mix within each stratum): mean, per-query SD / sqrt(133).
    kind: "query" gates on g, "row" on the truth's own coverage."""
    far = x["nn_lib"].to_numpy() < FAR
    kept = x[gate_column(kind)].to_numpy() < gate
    v = x["rr510"].to_numpy() * kept
    share = far.mean() if f is None else f
    w = np.where(far, share / far.sum(), (1 - share) / (~far).sum())
    mean = float(w @ v)
    return {"far_share": float(share), "probe": mean, "sd": float(np.sqrt(w @ v**2 - mean**2) / np.sqrt(N_BOARD)),
            "gated_share": float(w @ kept), "rr510": float(w @ x["rr510"].to_numpy())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bank", type=Path, help="the judge's owner bank (casmi.judge.gate bank): its gate, not the corpus's")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    owners = args.bank is not None
    out = args.out or DATA / f"tmp/kaggle_20261120/population/novelty_probe{'_owners' if owners else ''}.json"
    bank = judge_gate().Bank.load(args.bank) if owners else None
    queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls", "nn_lib", "smiles"])
    if owners:  # the truth's band under the same measure as the gate
        queries = queries.with_columns(nn_corpus=pl.col("nn_lib"),
                                       nn_lib=pl.Series(owner_nearest(queries["smiles"].to_list(), bank)))
    queries = queries.drop("smiles")
    rr = pl.read_parquet(ROSTER / "joint_incumbents_2750/queried.parquet", columns=["qid", "rr510"])
    df = (gate_values(args.workers, bank).join(queries, on="qid", validate="1:1")
          .join(rr.with_columns(pl.col("qid").cast(queries["qid"].dtype)), on="qid", validate="1:1"))
    tracking = {pool: float(spearmanr(x["g"], x["nn_lib"], nan_policy="omit").statistic)
                for pool, x in [("all", df), *((p, df.filter(pl.col("pool") == p)) for p in ("pub", "np", "e180"))]}
    bands = (df.with_columns(band=pl.col("nn_lib").cut([0.4, 0.5, 0.6, 0.7]))
             .group_by("band").agg(n=pl.len(), rr510=pl.col("rr510").mean(),
                                   **{f"gated_{t}": (pl.col("g") < t).mean() for t in GATES_BY_BANK[owners]})
             .sort("band"))
    pub = df.filter(pl.col("pool") == "pub")
    probes = {}
    for kind, gate in ((k, t) for k in ("query", "row") for t in GATES_BY_BANK[owners]):
        hyps = [board(pub, f, gate, kind) for f in FAR_SHARES]
        sep = {f"{a['far_share']:.3f}-{b['far_share']:.3f}": abs(a["probe"] - b["probe"]) / np.hypot(a["sd"], b["sd"])
               for a, b in combinations(hyps, 2)}
        far, near = pub.filter(pl.col("nn_lib") < FAR), pub.filter(pl.col("nn_lib") >= FAR)
        probes[f"{kind}_{gate}"] = {"hypotheses": hyps, "separation_z": sep,
                             "far_truths_gated": float((far[gate_column(kind)] < gate).mean()),
                             "near_truths_gated": float((near[gate_column(kind)] < gate).mean())}
    g_quantiles = {pool: [float(x["g"].drop_nans().quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
                   for pool, x in [("all", df), *((p, df.filter(pl.col("pool") == p)) for p in ("pub", "np", "e180"))]}
    report = {"gate": "judge owners" if owners else "corpus coverage", "bank": str(args.bank) if owners else None,
              "far_share_by_pool": {p: float((x["nn_lib"] < FAR).mean()) for p, x in
                                    [("all", df), *((p, df.filter(pl.col("pool") == p)) for p in ("pub", "np", "e180"))]},
              "g_quantiles_10_25_50_75_90": g_quantiles, "tracking_spearman_g_vs_nn_lib": tracking,
              "bands": bands.with_columns(pl.col("band").cast(pl.String)).to_dicts(), "probes_pub_mix": probes}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    df.write_parquet(out.with_suffix(".parquet"))
    print(json.dumps(report, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
