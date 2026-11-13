"""Standalone same-formula RR@25 of E2S scores against the frozen references, on identical rows.

    python -m casmi.e2s.measure --scores data/tmp/e2s_20261109/j0/score/scores.parquet

Population and metric are `casmi.studies.fgate_standalone`'s: the frozen A3 shortlist rows of truth-present
formula groups, RR unweighted and expected over ties, a query's supported scores centred and its unsupported rows
neutral, cells np/pub/e180 x C1-C3. Read twice: over every query ("all": a query E2S did not score, more atoms
than its largest bucket, has every row tied) and over the queries whose truth E2S scored ("scored"), where the
references are read on the same queries.

Scores: the references `fwd_ll`, `gf_ll_80`, `fwd_readout` and `joint_mean` (the inverse model's joint score);
`e2s_lr` (the chain-rule likelihood ratio) and its bond part; `e2s_tour_lr` (that with the top rows of each
formula reordered by their tournament, `casmi.e2s.score`); `pll_cond` (no denominator); `pll_uncond` (structure
only: what the ratio must beat to be reading the spectrum); `e2s_swap_lr` (the ratio under another query's
spectra, mass/formula-matched: docs/validation.md); and of a checkpoint with a judge `e2s_judge` (its logit on
the whole candidate), `e2s_tour_judge` (that reordered by the tournament) and `e2s_judge_swap` (under another
query's spectra). Scores the file lacks are left out; the first it has says which rows E2S scored.

Fused (`FUSED`): fixed-weight sums of per-query z-scores (a row a score does not support is put last, at
`UNSCORED`): the forward score with the inverse model's, and those with the judge. No weight is fitted, so no
query selects one; what the judge adds is the second minus the first.

Gate cells (red-team change G): the np/pub C2/C3 macro, e180 C2/C3 apart, and the scaffold-novel e180 C2 and pub
C2 queries: those whose truth's Murcko scaffold no structure has that E2S may train on
(`casmi.e2s.data.held_out_keys`) or that its spectrum trunk trained on (every structure outside
`train_excluded_mols.npy`: C1 truths included, so a scaffold shared only with a C1 truth is not novel).
No query selects an E2S checkpoint, so there is no "unselected" reading.

The gate (`gate`, pre-registered; on the scored queries, the references on the same ones): pass = the np/pub C2/C3
macro of `e2s_lr` at or above `gf_ll_80`'s with the checkpoint's validation `gain_rival` clearly above 0;
fail = more than 0.03 below `fwd_ll`'s with the gain near 0; otherwise undecided. The reading of the gain is the
reader's: it is reported beside the macros (`best.pt`'s validation metrics), not thresholded here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.e2s.data import ROOT, STRUCTURES, held_out_keys
from casmi.receipt import file_digest
from casmi.studies.fgate_standalone import CELLS, PROFILE, QUERIES, SHORT, paired_cells, per_query, rows

REFERENCES = ("fwd_ll", "gf_ll_80", "fwd_readout", "joint_mean")
E2S = ("e2s_lr", "e2s_tour_lr", "e2s_lr_bond", "pll_cond", "pll_uncond", "e2s_swap_lr", "e2s_swap_lr_bond",
       "e2s_judge", "e2s_tour_judge", "e2s_judge_swap")
RANKERS = ("e2s_lr", "e2s_tour_lr", "e2s_judge", "e2s_tour_judge")  # read against the references, paired
# Fixed weights of per-query z-scores; an arm is read where the scores file has its E2S score.
FUSED = {"gf+inv": {"gf_ll_80": 1.0, "joint_mean": 0.5},
         "gf+judge": {"gf_ll_80": 1.0, "e2s_judge": 0.25},
         "gf+inv+judge": {"gf_ll_80": 1.0, "joint_mean": 0.5, "e2s_judge": 0.5}}
UNSCORED = -5.0  # the z-score of a row a score does not support
SCAFFOLDS = ROOT / "data/tmp/e2s_20261109"  # the corpus scaffolds, cached by the corpus file's digest
GATE = "np/pub C2/C3 macro"
FAIL_MARGIN = 0.03


def scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)


def scaffold_novel(splits: Path) -> dict[str, set[int]]:
    """Queries whose truth's Murcko scaffold (stereo dropped; the empty scaffold of an acyclic structure counts
    as one) is no structure's that was trained on: by E2S's own modules ("e2s": the structures outside
    `held_out_keys`), and by those or its spectrum trunk ("trunk": the structures outside
    `train_excluded_mols.npy`, a superset). The corpus scaffolds are cached under `SCAFFOLDS`."""
    cache = SCAFFOLDS / f"scaffolds_{file_digest(STRUCTURES)['sha256'][:16]}.parquet"
    if not cache.exists():
        corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles"])
        tmp = cache.with_suffix(".tmp")
        corpus.select("mol_id", "key", corpus["smiles"].map_elements(scaffold, pl.String).alias("scaffold")).write_parquet(tmp)
        tmp.replace(cache)
    corpus = pl.read_parquet(cache)
    queries = pl.read_parquet(splits / "queries.parquet", columns=["mol_id"]).with_row_index("qid")
    truth = queries.join(corpus.select("mol_id", "scaffold"), on="mol_id", how="left").filter(pl.col("scaffold").is_not_null())
    seen = {"e2s": ~pl.col("key").is_in(held_out_keys(splits).tolist()),
            "trunk": ~pl.col("mol_id").is_in(np.load(splits / "train_excluded_mols.npy").tolist())}
    return {name: set(truth.filter(~pl.col("scaffold").is_in(
        corpus.filter(trained)["scaffold"].drop_nulls().unique().implode()))["qid"].to_list()) for name, trained in seen.items()}


def gate(scored: dict, gain_rival: float | None) -> dict | None:
    """The pre-registered reading of the scored queries' `GATE` macros (see the module docstring); None without
    `e2s_lr`, the score it is registered on."""
    if "e2s_lr" not in scored:
        return None
    e2s, strong, plain = (scored[c][GATE]["rr25"] for c in ("e2s_lr", "gf_ll_80", "fwd_ll"))
    if None in (e2s, strong, plain):
        reading = "not read: a gate cell has no scored query"
    else:
        reading = "pass if gain_rival is clearly above 0" if e2s >= strong else \
            "fail if gain_rival is near 0" if e2s < plain - FAIL_MARGIN else "undecided"
    return {"cell": GATE, "e2s_lr": e2s, "gf_ll_80": strong, "fwd_ll": plain, "val_gain_rival": gain_rival, "reading": reading}


def fused(weights: dict[str, float]) -> pl.Expr:
    """The weighted sum of the scores' z-scores within a query."""
    def z(c: str) -> pl.Expr:
        x = pl.col(c).cast(pl.Float64).fill_nan(None)
        return ((x - x.mean().over("qid")) / x.std().over("qid").fill_null(1.0).clip(1e-6)).fill_null(UNSCORED)

    return pl.sum_horizontal(w * z(c) for c, w in weights.items())


def cells(t: pl.DataFrame, score: str, meta: pl.DataFrame) -> dict:
    """Per-cell mean RR@25 and query count of `score`, the macros, and the scaffold-novel gate cells."""
    r = per_query(t, score).join(meta, on="qid")
    out = {"all": r}
    out |= {f"{p}/{k}": r.filter((pl.col("pool") == p) & (pl.col("cls") == k)) for p, k in CELLS}
    out |= {f"novel {p}/C2": r.filter((pl.col("pool") == p) & (pl.col("cls") == "C2") & pl.col("novel")) for p in ("e180", "pub")}
    out = {name: {"n": cell.height, "rr25": cell["rr"].mean()} for name, cell in out.items()}
    for name, pools in ((GATE, ("np", "pub")), ("e180 C2/C3 macro", ("e180",))):
        values = [out[f"{p}/{k}"]["rr25"] for p in pools for k in ("C2", "C3")]
        out[name] = {"rr25": None if None in values else float(np.mean(values))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--out", type=Path, help="default: measure.json beside the scores")
    args = ap.parse_args()
    scores = pl.read_parquet(args.scores).drop("smiles", "formula")
    names = [c for c in E2S if c in scores.columns]
    if not set(names) & set(RANKERS):
        raise SystemExit(f"{args.scores} has none of {', '.join(RANKERS)}")
    table = rows().drop("smiles")
    t = table.join(pl.read_parquet(SHORT, columns=["qid", "ik14", "fwd_ll", "fwd_readout", "joint_mean"]),
                   on=["qid", "ik14"], how="left", maintain_order="left").join(
        pl.read_parquet(PROFILE).select("qid", "ik14", "gf_ll_80"), on=["qid", "ik14"], how="left", maintain_order="left").join(
        scores, on=["qid", "ik14"], how="left", maintain_order="left")
    assert t.height == table.height, "scores do not join the frozen rows one to one"
    fusions = [name for name, weights in FUSED.items() if set(weights) <= set(t.columns)]
    t = t.with_columns(fused(FUSED[name]).alias(name) for name in fusions)
    novel = scaffold_novel(args.splits)
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls").with_columns(novel=pl.col("qid").is_in(list(novel["trunk"])))
    # Queries whose truth E2S scored (a formula group shares its atom count, so its rows are scored with it).
    scored = t.filter(pl.col("is_true") & pl.col(names[0]).is_not_null())["qid"].unique()
    populations = {"all": t, "scored": t.filter(pl.col("qid").is_in(scored.implode()))}
    result = {"shortlist": str(SHORT.relative_to(ROOT) if SHORT.is_relative_to(ROOT) else SHORT), "rows": t.height, "queries": t["qid"].n_unique(), "scored_queries": len(scored),
              "scored_rows": t.height - t[names[0]].null_count(),
              "scaffold_novel_queries": {name: len(qids) for name, qids in novel.items()}}
    # Share of each cell's queries E2S scores (truth within its largest bucket).
    truths = t.filter(pl.col("is_true")).group_by("qid").agg(scored=pl.col(names[0]).is_not_null().any()).join(meta, on="qid")
    result["scored_share"] = {f"{p}/{k}": truths.filter((pl.col("pool") == p) & (pl.col("cls") == k))["scored"].mean()
                              for p, k in CELLS}
    rng = np.random.default_rng(0)
    for name, frame in populations.items():
        result[name] = {c: cells(frame, c, meta) for c in (*REFERENCES, *names, *fusions)}
        arms = [c for c in RANKERS if c in names]
        against = [(arm, ref) for arm in arms for ref in REFERENCES] + [(arm, arms[0]) for arm in arms[1:]]
        against += [(arm, "gf+inv") for arm in fusions if arm != "gf+inv"]
        result[f"{name} paired_90pct"] = {f"{arm} - {ref}": paired_cells(frame, arm, ref, meta, set(), rng)
                                          for arm, ref in against}
    # What the spectrum adds per row, in nats: on truths and on the rest, under the query's spectra and swapped ones.
    s = populations["scored"].filter(pl.col(names[0]).is_not_null())
    result["ratio_nats"] = {
        c: {"truth": s.filter(pl.col("is_true"))[c].mean(), "other": s.filter(~pl.col("is_true"))[c].mean()}
        for c in names if c.startswith("e2s_")}
    # The checkpoint's validation gain on rival regions, where it carries its metrics (`best.pt`).
    run = args.scores.with_name("score.json")
    metrics = torch.load(json.loads(run.read_text())["ckpt"], map_location="cpu", weights_only=False).get(
        "metrics", {}) if run.exists() else {}
    result["gate"] = gate(result["scored"], metrics.get("gain_rival"))
    out = args.out or args.scores.with_name("measure.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    for name in populations:
        print(f"\n{name} queries of the A3 frozen shortlist ({result['shortlist']}): same-formula RR@25 by cell. "
              "C1 cells are not clean through a frozen inverse trunk (it trained on C1 truths) and are in no gate.")
        keys = list(result[name][names[0]])
        print(" " * 18 + " ".join(f"{k[:11]:>11}" for k in keys))
        for c, by in result[name].items():
            print(f"{c:<18}" + " ".join(f"{by[k]['rr25'] if by[k]['rr25'] is not None else float('nan'):11.4f}" for k in keys))
        print(" " * 18 + " ".join(f"{result[name][names[0]][k].get('n', 0):11d}" for k in keys))
    print(json.dumps({k: result[k] for k in ("shortlist", "rows", "queries", "scored_queries", "scored_rows",
                                             "scored_share", "scaffold_novel_queries", "ratio_nats", "gate")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
