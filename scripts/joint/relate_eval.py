"""How related are the queries of one set, label-free and through their truths (joint line, milestone 1).

Sets: internal eval pools (np = enveda-np-examples, pub, e180) and the visible Kaggle test (the Enveda-180
rehearsal). Spectral links are netseed's frozen modified-cosine scan links (floor .5, sqrt weights, .02 Da, >= 6
matches), reduced to query pairs by their best scan pair. Writes `pairs_<set>.parquet` and `summary.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import formula_mass, parse_formula
from casmi.studies.netseed import TAILORING
from casmi.usage import Scope

from truthrel import Truths

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
NETSEED = DATA / "tmp/netseed_20261110"
THRESHOLDS = (0.6, 0.7, 0.8, 0.9)
DELTA_NAMES = list(TAILORING.values())
DELTA_MASS = np.array([formula_mass(parse_formula(f)) for f in TAILORING])


def delta_label(delta: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Index into DELTA_NAMES of a neutral mass difference (10 ppm of the larger mass, floor 2 mDa); -2 for a
    zero difference, -1 for none."""
    tol = np.maximum(mass * 1e-5, 0.002)
    err = np.abs(np.abs(delta)[:, None] - DELTA_MASS[None, :])
    best = err.argmin(1)
    out = np.where(err[np.arange(len(delta)), best] <= tol, best, -1)
    return np.where(np.abs(delta) <= tol, -2, out)


def query_pairs(kind: str) -> pl.DataFrame:
    links = pl.read_parquet(NETSEED / f"links_{kind}_{kind}.parquet").filter(pl.col("query") != pl.col("neighbour"))
    links = links.with_columns(a=pl.min_horizontal("query", "neighbour"), b=pl.max_horizontal("query", "neighbour"))
    return (links.sort("score", descending=True).group_by("a", "b", maintain_order=True)
            .agg(pl.col("score").first(), pl.col("delta").first().abs(), pl.col("matched").first()))


def summarise(pairs: pl.DataFrame, n: int, truths: Truths | None, members: np.ndarray, rng: np.random.Generator,
              size: int, draws: int) -> dict:
    """Connectivity at subsample `size` (mean over `draws` random subsets) and, with truths, link precision."""
    out: dict = {"n": int(n), "size": int(size)}
    conn = {f"{t}": [] for t in THRESHOLDS} | {f"{t}_delta": [] for t in THRESHOLDS}
    oracle = {"tan70": [], "tan50": [], "edit": [], "scaffold": []}
    a, b = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    score, lab = pairs["score"].to_numpy(), pairs["label"].to_numpy()
    for _ in range(draws):
        pick = rng.choice(members, size=size, replace=False) if size < len(members) else members
        inside = np.isin(a, pick) & np.isin(b, pick)
        for t in THRESHOLDS:
            for suffix, extra in (("", np.ones_like(inside)), ("_delta", lab != -1)):
                keep = inside & (score >= t) & extra
                conn[f"{t}{suffix}"].append(len(np.union1d(a[keep], b[keep])) / size)
        if truths is not None:
            sub = np.sort(pick)
            tan = truths.tan[np.ix_(sub, sub)].copy()
            np.fill_diagonal(tan, np.nan)
            oracle["tan70"].append(float(np.mean(np.nanmax(tan, 1) >= .7)))
            oracle["tan50"].append(float(np.mean(np.nanmax(tan, 1) >= .5)))
            rel = truths.edit_pairs
            ins = np.isin(rel[:, 0], sub) & np.isin(rel[:, 1], sub)
            oracle["edit"].append(len(np.union1d(rel[ins, 0], rel[ins, 1])) / size)
            sc = truths.scaffold_pairs
            ins = np.isin(sc[:, 0], sub) & np.isin(sc[:, 1], sub)
            oracle["scaffold"].append(len(np.union1d(sc[ins, 0], sc[ins, 1])) / size)
    out["linked_share"] = {k: float(np.mean(v)) for k, v in conn.items()}
    if truths is not None:
        out["oracle_related_share"] = {k: float(np.mean(v)) for k, v in oracle.items()}
        prec = {}
        for t in THRESHOLDS:
            for suffix, extra in (("", np.ones(len(a), bool)), ("_delta", lab != -1)):
                keep = (score >= t) & extra
                if keep.sum():
                    prec[f"{t}{suffix}"] = {
                        "pairs": int(keep.sum()),
                        "tan70": float(np.mean(pairs["tanimoto"].to_numpy()[keep] >= .7)),
                        "tan_median": float(np.median(pairs["tanimoto"].to_numpy()[keep])),
                        "edit": float(np.mean(pairs["edit"].to_numpy()[keep])),
                        "scaffold": float(np.mean(pairs["same_scaffold"].to_numpy()[keep])),
                    }
        out["link_precision"] = prec
        rel = truths.edit_pairs
        linked = {(int(x), int(y)) for x, y in zip(a[score >= .6], b[score >= .6], strict=True)}
        out["edit_pairs_total"] = int(len(rel))
        out["edit_pairs_linked_at_.6"] = int(sum((int(x), int(y)) in linked for x, y in rel))
    return out


def with_truth_relations(pairs: pl.DataFrame, truths: Truths) -> pl.DataFrame:
    a, b = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    labels = truths.delta_label(a, b)
    return pairs.with_columns(
        tanimoto=pl.Series(truths.tan[a, b].astype(np.float64)),
        same_scaffold=pl.Series(truths.same_scaffold(a, b)),
        truth_delta=pl.Series(labels, dtype=pl.String),
        edit=pl.Series(truths.edit(a, b, labels)),
    )


def all_truth_relations(truths: Truths, members: np.ndarray) -> None:
    """Every within-set pair one tailoring edit apart, and every same-scaffold pair (oracle relatedness)."""
    ii, jj = np.triu_indices(len(members), 1)
    a, b = members[ii], members[jj]
    labels = truths.delta_label(a, b)
    cand = np.array([lab is not None for lab in labels])
    edit = np.zeros(len(a), bool)
    edit[cand] = truths.edit(a[cand], b[cand], [labels[k] for k in np.flatnonzero(cand)])
    truths.edit_pairs = np.stack([a[edit], b[edit]], 1)
    sc = truths.same_scaffold(a, b)
    truths.scaffold_pairs = np.stack([a[sc], b[sc]], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=50)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    summary: dict = {}
    with Scope() as scope:
        queries = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls", "smiles", "mass"])
        assert queries["qid"].to_list() == list(range(queries.height))
        truths = Truths(queries["smiles"].to_list())
        truths.tan = truths.tanimoto_matrix()
        pool = queries["pool"].to_numpy()
        mass = queries["mass"].to_numpy()
        pairs = query_pairs("eval")
        pairs = pairs.filter(pl.Series(pool[pairs["a"].to_numpy()] == pool[pairs["b"].to_numpy()]))
        pairs = pairs.with_columns(label=pl.Series(delta_label(
            pairs["delta"].to_numpy(), np.maximum(mass[pairs["a"].to_numpy()], mass[pairs["b"].to_numpy()]))))
        pairs = with_truth_relations(pairs, truths)
        pairs = pairs.with_columns(pool=pl.Series(pool[pairs["a"].to_numpy()]))
        pairs.write_parquet(args.out / "pairs_eval.parquet")
        for name in ("np", "pub", "e180"):
            members = np.flatnonzero(pool == name)
            all_truth_relations(truths, members)
            sub = pairs.filter(pl.col("pool") == name)
            for size in sorted({250, min(400, len(members))}):
                summary[f"{name}@{size}"] = summarise(sub, len(members), truths, members, rng, size, args.draws)
            summary[f"{name}@{size}"]["truth_delta_counts_edit_pairs"] = (
                pl.Series(truths.delta_label(truths.edit_pairs[:, 0], truths.edit_pairs[:, 1]), dtype=pl.String)
                .value_counts(sort=True).head(12).to_dicts())
        # Visible test (Enveda-180 rehearsal): label-free only. Neutral masses from the links' own delta.
        test = pl.read_parquet(DATA / "test/queries.parquet")
        tpairs = query_pairs("test")
        tpairs = tpairs.with_columns(label=pl.Series(delta_label(tpairs["delta"].to_numpy(), np.full(tpairs.height, 400.0))))
        tpairs.write_parquet(args.out / "pairs_test.parquet")
        members = np.arange(test.height)
        summary["test_visible@400"] = summarise(tpairs, test.height, None, members, rng, 400, 1)
    summary["usage"] = scope.report()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
