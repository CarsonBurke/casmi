"""Realistic joint scoring on bench v3 np C2: messages from linked neighbours' clean posteriors, cross-fitted.

Label-free at test time. A neighbour j sends its top-k candidates (clean refit xe_mean, z within its roster) with
weights softmax(z / T). A target candidate c gets, per linked neighbour, the message-weighted one-edit relation and
Tanimoto to those candidates, aggregated over the neighbours in a link set (max or sum):

    score(c) = z(c) + lam * E_edit(c) + mu * E_tan(c)

The link set, T, the aggregation, lam and mu are selected per fold on the other folds' queries (5 folds over
truth families: components of the np-ex truth graph under one-edit or Tanimoto >= .7), and the paired delta is
resampled by family. Scopes: all rows and known-only rows (catalogued or truth), each with its own neighbour
messages (a known-only test candidate set means known-only neighbour candidates). Arms (`ARMS`): neighbours speak
with their inverse posterior (`inverse`) or their inverse + catalogue-prior posterior (`stack-messages`); the
`*c1-library` variants let C1 neighbours send their library hit, stood in for by their truth (an upper bracket); and
`oracle` sends every neighbour's truth. Each is read over the bare inverse and over the cross-fitted inverse + prior
stack. Rows outside the per-query top-2000 targets keep their base score.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import grouped_rr

from oracle import directed_links, table
from relate_eval import all_truth_relations
from truthrel import Truths

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
LINK_SETS = {
    ">=.6 delta": (pl.col("score") >= .6) & (pl.col("label") != -1),
    ">=.7 delta": (pl.col("score") >= .7) & (pl.col("label") != -1),
    ">=.6 any": pl.col("score") >= .6,
    ">=.5 any": pl.col("score") >= .5,
}
TEMPERATURES = (0.1, 0.3, 1.0, 3.0)
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
MUS = (0.0, 0.5, 1.0, 2.0, 4.0)
FOLDS = 5
FOLD_SEEDS = 50
PRIOR_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
POOL = Path("/home/marvin/Documents/repositories/casmi/data/eval_v2g/pool.parquet")
DRAWS = 2000


def families(qids: np.ndarray) -> np.ndarray:
    """Family id per np C2 qid: connected components of the np-ex truth graph (one edit or Tanimoto >= .7)."""
    ev = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "smiles"])
    np_ex = ev.filter(pl.col("pool") == "np")
    members = np.arange(len(np_ex))
    truths = Truths(np_ex["smiles"].to_list())
    truths.tan = truths.tanimoto_matrix()
    all_truth_relations(truths, members)
    parent = list(range(len(np_ex)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ii, jj = np.nonzero(np.triu(truths.tan >= .7, 1))
    for a, b in itertools.chain(zip(ii, jj, strict=True), truths.edit_pairs):
        parent[find(int(a))] = find(int(b))
    root = {int(q): find(k) for k, q in enumerate(np_ex["qid"].to_list())}
    return np.array([root[int(q)] for q in qids])


ARMS = {
    # arm: (message source for every neighbour, C1 neighbours send their truth instead)
    "inverse": ("inverse", False),
    "c1-library": ("inverse", True),
    "stack-messages": ("stack", False),
    "stack-c1-library": ("stack", True),
    "oracle": ("truth", True),
}


def messages(rel: pl.DataFrame, structures: pl.DataFrame, scope: str, arm: str, temp: float) -> pl.DataFrame:
    """Per (qid, ordinal, neighbour): message-weighted edit and Tanimoto."""
    source, c1_truth = ARMS[arm]
    s = structures.filter((pl.col("source") == source) & ((pl.col("scope") == scope) | pl.col("scope").is_null()))
    if c1_truth:
        c1 = structures.filter((pl.col("source") == "truth") & (pl.col("neighbour_cls") == "C1"))
        s = pl.concat([s.join(c1.select("qid"), on="qid", how="anti"), c1]) if source != "truth" else s
    s = s.with_columns(w=((pl.col("z") - pl.col("z").max().over("qid")) / temp).exp())
    s = s.with_columns(w=pl.col("w") / pl.col("w").sum().over("qid")).select(neighbour="qid", slot="slot", w="w")
    return (rel.join(s.with_columns(pl.col("neighbour").cast(pl.Int32)), on=["neighbour", "slot"])
            .group_by("qid", "ordinal", "neighbour")
            .agg(e=(pl.col("w") * pl.col("edit")).sum(), t=(pl.col("w") * pl.col("tan").fill_nan(0)).sum()))


class Ranker:
    """grouped_rr over one fixed row set (contiguous qid groups), with the per-call conversions done once."""

    def __init__(self, frame: pl.DataFrame):
        q = frame["qid"].to_numpy()
        self.starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        self.is_true = frame["is_true"].to_numpy()
        self.keys = frame["mkey"].to_numpy()

    def __call__(self, score: np.ndarray) -> np.ndarray:
        return grouped_rr(self.starts, self.is_true, score, self.keys)


def catalogue_prior(frame: pl.DataFrame) -> pl.DataFrame:
    """forensics' catalogue prior (log1p PubChem literature + COCONUT + LOTUS), label-free, joined by pool ordinal."""
    p = (pl.scan_parquet(POOL, row_index_name="ordinal").select("ordinal", "pc_literature", "in_coconut", "in_lotus")
         .join(frame.select("ordinal").lazy(), on="ordinal", how="semi").collect(engine="streaming"))
    p = p.select("ordinal", prior=pl.col("pc_literature").fill_null(0).cast(pl.Float64).log1p()
                 + pl.col("in_coconut").cast(pl.Float64) + pl.col("in_lotus").cast(pl.Float64),
                 truth_literature=pl.col("pc_literature").fill_null(0))
    return frame.join(p, on="ordinal", how="left", maintain_order="left")


def select(grid: np.ndarray, fallback: np.ndarray, train: np.ndarray) -> int | None:
    """The config best on `train`, or None where none beats the fallback score there."""
    best = int(np.argmax(grid[:, train].mean(1)))
    return best if grid[best, train].mean() > fallback[train].mean() else None


def crossfit(grid: np.ndarray, names: list, fallback: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, list]:
    """Per fold, the config best on the other folds; the fallback score where no config beats it there."""
    out = fallback.copy()
    chosen = []
    for k in range(FOLDS):
        best = select(grid, fallback, fold != k)
        if best is not None:
            out[fold == k] = grid[best, fold == k]
        chosen.append(None if best is None else names[best])
    return out, chosen


def family_ci(delta: np.ndarray, fam_idx: np.ndarray, mask: np.ndarray | None = None) -> list[float]:
    """Family-resampled 95% interval of the mean delta over `mask` (all queries by default); the same family draws
    for every arm and stratum (paired)."""
    rng = np.random.default_rng(1)
    n = fam_idx.max() + 1
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n)[fam_idx] for _ in range(DRAWS)])
    w = w * (np.ones(len(delta), bool) if mask is None else mask)
    keep = w.sum(1) > 0
    return [float(x) for x in np.quantile((w * delta).sum(1)[keep] / w.sum(1)[keep], [.025, .975])]


def features(rel, structures, links, frame, scope, arm) -> list:
    """(spec, e, t) per (T, link set, aggregation), aligned to `frame`; zero outside the scope's own target rows."""
    own = frame["in_scope"].to_numpy()
    out = []
    for temp in TEMPERATURES:
        m = messages(rel, structures, scope, arm, temp).join(links, on=["qid", "neighbour"])
        for (lname, cond), agg in itertools.product(LINK_SETS.items(), ("max", "sum")):
            f = m.filter(cond).group_by("qid", "ordinal").agg(getattr(pl.col("e"), agg)(), getattr(pl.col("t"), agg)())
            f = frame.select("qid", "ordinal").join(f, on=["qid", "ordinal"], how="left", maintain_order="left")
            e = f["e"].fill_null(0).fill_nan(0).to_numpy().astype(np.float32) * own
            t = f["t"].fill_null(0).fill_nan(0).to_numpy().astype(np.float32) * own
            out.append(({"links": lname, "agg": agg, "T": temp}, e, t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True, help="realistic_inputs.py output, with rel.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--links", type=Path, help="directed (qid, neighbour, score, label) replacing the eval links (placebo)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    targets = pl.read_parquet(args.inputs / "targets.parquet", columns=["qid", "ordinal", "in_all", "in_known"])
    base_table = (catalogue_prior(table())
                  .join(targets, on=["qid", "ordinal"], how="left", maintain_order="left")
                  .with_columns(pl.col("in_all", "in_known").fill_null(False),
                                z=(pl.col("xe_mean") - pl.col("xe_mean").mean().over("qid")) / pl.col("xe_mean").std().over("qid")))
    structures = pl.read_parquet(args.inputs / "structures.parquet")
    rel = pl.read_parquet(args.inputs / "rel.parquet")
    links = (pl.read_parquet(args.links) if args.links else directed_links()).with_columns(
        pl.col("qid").cast(pl.UInt32), pl.col("neighbour").cast(pl.Int32))
    qids = base_table["qid"].unique(maintain_order=True).to_numpy()
    fam = families(qids)
    fam_ids, fam_idx = np.unique(fam, return_inverse=True)
    folds = [np.random.default_rng(seed).permutation(len(fam_ids))[fam_idx] % FOLDS for seed in range(FOLD_SEEDS)]
    truths = base_table.filter("is_true").group_by("qid", maintain_order=True).agg(
        multi=pl.col("mkey").n_unique() > 1, literature=pl.col("truth_literature").max())
    assert np.array_equal(truths["qid"].to_numpy(), qids)
    multi = truths["multi"].to_numpy()
    lit = truths["literature"].to_numpy()
    strata = {"single truth": ~multi, "multi truth": multi, "truth literature 0": lit == 0,
              "truth literature 1-10": (lit >= 1) & (lit <= 10), "truth literature >10": lit > 10}
    report: dict = {"queries": int(len(qids)), "families": int(len(fam_ids)), "fold_seeds": FOLD_SEEDS,
                    "links": str(args.links or "eval np links"),
                    "strata_sizes": {k: int(v.sum()) for k, v in strata.items()},
                    "grid": {"T": TEMPERATURES, "lam": LAMBDAS, "mu": MUS, "prior": PRIOR_WEIGHTS}}
    per_query = []
    for scope in ("all", "known"):
        frame = (base_table if scope == "all" else base_table.filter(pl.col("cat") | pl.col("is_true"))).with_columns(
            in_scope=pl.col("in_all") if scope == "all" else pl.col("in_known"))
        assert np.array_equal(frame["qid"].unique(maintain_order=True).to_numpy(), qids)
        ranker = Ranker(frame)
        z = frame["z"].to_numpy()
        zp = frame.select(((pl.col("prior") - pl.col("prior").mean().over("qid"))
                           / pl.col("prior").std().over("qid")).fill_nan(0).fill_null(0))["prior"].to_numpy()
        inverse = ranker(z)
        prior_grid = np.stack([ranker(z + w * zp) for w in PRIOR_WEIGHTS])
        stacks = [crossfit(prior_grid, list(PRIOR_WEIGHTS), inverse, fold) for fold in folds]
        weights = {"inverse": [[0.0] * FOLDS for _ in folds],
                   "stack": [[w if w is not None else 0.0 for w in chosen] for _, chosen in stacks]}
        bases = {"inverse": [inverse] * FOLD_SEEDS, "stack": [st for st, _ in stacks]}
        report[f"{scope} | stack"] = {
            "inverse": float(inverse.mean()), "stack": float(np.mean([st.mean() for st, _ in stacks])),
            "stack_seed_sd": float(np.std([st.mean() for st, _ in stacks])), "prior_only": float(ranker(zp).mean()),
            "chosen_prior_seed0": stacks[0][1],
            "insample_prior": {f"{w:g}": float(r.mean()) for w, r in zip(PRIOR_WEIGHTS, prior_grid)}}
        print(scope, "stack", json.dumps(report[f"{scope} | stack"]), flush=True)
        for arm in args.arms:
            feats = features(rel, structures, links, frame, scope, arm)
            grids: dict = {}

            def grid_for(w: float):
                if w not in grids:
                    names, rows = [], []
                    b = z + w * zp
                    for spec, e, t in feats:
                        for lam, mu in itertools.product(LAMBDAS, MUS):
                            if lam == mu == 0:
                                continue
                            names.append(spec | {"lam": lam, "mu": mu, "prior": w})
                            rows.append(ranker(b + lam * e + mu * t))
                    grids[w] = (names, np.stack(rows), ranker(b))
                return grids[w]

            for base_name in ("inverse", "stack"):
                joints, deltas, chosen0 = [], [], None
                for seed, fold in enumerate(folds):
                    joint = np.empty(len(qids))
                    chosen = []
                    for k in range(FOLDS):
                        names, grid, fallback = grid_for(weights[base_name][seed][k])
                        best = select(grid, fallback, fold != k)
                        joint[fold == k] = (fallback if best is None else grid[best])[fold == k]
                        chosen.append(None if best is None else names[best])
                    joints.append(joint)
                    deltas.append(joint - bases[base_name][seed])
                    chosen0 = chosen if seed == 0 else chosen0
                base_rr = np.mean(bases[base_name], 0)
                joint = np.mean(joints, 0)
                delta = np.mean(deltas, 0)  # per query, averaged over fold seeds; every value is out of fold
                names, grid, _ = grid_for(0.0 if base_name == "inverse" else weights["stack"][0][0])
                insample = int(np.argmax(grid.mean(1)))
                seed_means = np.array([d.mean() for d in deltas])
                entry = {"base": float(base_rr.mean()), "joint": float(joint.mean()), "delta": float(delta.mean()),
                         "delta_ci95": family_ci(delta, fam_idx),
                         "delta_over_fold_seeds": {"sd": float(seed_means.std()), "min": float(seed_means.min()),
                                                   "max": float(seed_means.max())},
                         "queries_up": int((delta > 1e-9).sum()), "queries_down": int((delta < -1e-9).sum()),
                         "chosen_seed0": chosen0, "insample_best": {"rr": float(grid[insample].mean()), **names[insample]},
                         "strata": {k: {"n": int(v.sum()), "base": float(base_rr[v].mean()), "joint": float(joint[v].mean()),
                                        "delta": float(delta[v].mean()), "delta_ci95": family_ci(delta, fam_idx, v)}
                                    for k, v in strata.items() if v.any()}}
                report[f"{scope} | {arm} | over {base_name}"] = entry
                per_query.append(pl.DataFrame({"qid": qids, "family": fam, "multi": multi, "literature": lit,
                                               "scope": scope, "arm": arm, "over": base_name, "base": base_rr, "joint": joint}))
                print(scope, arm, base_name, json.dumps({k: v for k, v in entry.items() if k != "chosen_seed0"}), flush=True)
            (args.out / "report.json").write_text(json.dumps(report, indent=1))
    pl.concat(per_query).write_parquet(args.out / "per_query.parquet")


if __name__ == "__main__":
    main()
