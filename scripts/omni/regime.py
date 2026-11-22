"""A regime-aware decision layer over a readout: a query-level posterior over the kind of the truth's row, the
board's population as an explicit prior, and the readout's row scores conditioned on it (ABLATIONS, omni-full,
"a regime-aware decision layer").

Regime. On bench v3 dev a query's class is the kind of its truth's best row: C1 the truth has a library row (R), C2 a
catalogue-flagged row and no library row (F), C3 neither (U, generated only). The posterior is over that kind, on the
queries whose truth is among the rows: the only ones a ranking can serve. Its prior is therefore class share x the
class's generator recall (the share of its truths among the rows), not the class share itself.

Gate. P(k | q): LightGBM multiclass on query summaries, trained balanced over k (so it carries no population prior)
on the trainable queries whose truth is in the rows, out of fold over the readout's truth-formula folds; served
label-shifted to a population pi: P_pi(k | q) proportional to P(k | q) pi(k) / (1/3).
  v1   the probe's summaries: per kind and channel, the best value and its gap to the query's best; kind counts; the
       readout's top row's kind; the query's shape.
  v2   v1 and, per kind, the readout's log-sum-exp mass against the query's, its best-to-second margin, and omni's
       best ll and r_list with their gaps.

Conditioning (one coefficient, as the probes require; the readout keeps its own static prior):
  score = z(readout) + g [log P_pi(kind | q) - log pi(kind)],  g cross-fitted over the folds at the board's point.

Population. A posterior over the absent share: the board's joint posterior (`--posterior`, marginalised to the absent
share) or, without one, a stand-in beta at the board's point (mean .198, sd .07). `point`: pi at its mean. `int`:
log E[P_pi(k | q)] - log E[pi(k)] over it. Read at each absent share in `SHARES`, with each variant's regret against
the share-tuned layer (pi and g set for that share): worst over `SHARES` and over the shares inside the posterior's
central 90%.

Controls and ceilings.
  shuffle  v2's posteriors permuted among the queries of the same true kind, bench cell and fold: the gate's confusion
           in each cell, without its per-query information. Ge - shuffle is what the gate knows about each query beyond its class rates.
  class    the oracle kind, smoothed toward uniform per true class to v2's mean balanced posterior on the truth's kind.
           It never leans a query the wrong way, so it is a class oracle at the gate's confidence, not a noise-matched
           gate (its pre-registered reading, "Gn", was wrong).
  oracle   the oracle kind.

Every read is per pool (np, e180 = Enveda, pub; a pool's mix renormalises the board's class shares over its classes)
as well as at the board's mix, and the gate's R-vs-F separability (AUC of log P(R)/P(F) on C1 + C2) per pool.

    python scripts/omni/regime.py --base S2o-lm --base stage2_q [--posterior board.json]       # CPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readout as ro  # noqa: E402

from casmi.bench.__main__ import query_rr  # noqa: E402

CLASSES = ("C1", "C2", "C3")  # class c's truth is of kind c's index: R, F, U
BOARD = {"C1": .22, "C2": .55, "C3": .19}
SHARES = (.10, .15, .198, .25, .30, .40)
GAMMAS = (0., .05, .1, .15, .2, .3, .45, .6, .8, 1.)
POOLS = ("np", "e180", "pub")
EVIDENCE = ("omni_total", "joint_max", "fwd_ll", "fwd_readout", "c2_q", "lib_sim_max", "lm_llr", "ana_max")
OUT = ro.OUT / "regime"
GATE = dict(objective="multiclass", num_class=3, learning_rate=.05, num_leaves=15, min_data_in_leaf=20,
            feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2, seed=0)


def class_mix(share3: float) -> dict[str, float]:
    """The board's class shares with the absent share set to `share3` (C1:C2 kept at the board's ratio)."""
    rest = 1 - share3
    return {"C1": rest * BOARD["C1"] / (BOARD["C1"] + BOARD["C2"]), "C2": rest * BOARD["C2"] / (BOARD["C1"] + BOARD["C2"]),
            "C3": share3}


class Population:
    """A posterior over the absent share on a .01 grid: `point` is its mean."""

    def __init__(self, grid: np.ndarray, weight: np.ndarray, source: str):
        keep = weight > 0
        self.grid, self.w, self.source = grid[keep], weight[keep] / weight[keep].sum(), source
        self.point = float(self.w @ self.grid)
        cdf = np.cumsum(self.w)
        self.central = (float(self.grid[np.searchsorted(cdf, .05)]), float(self.grid[np.searchsorted(cdf, .95)]))

    @classmethod
    def stand_in(cls) -> Population:
        """A beta with the board's renormalised absent share (.19 / .96) as mean and sd .07."""
        m, v = .198, .07 ** 2
        a, b = m * (m * (1 - m) / v - 1), (1 - m) * (m * (1 - m) / v - 1)
        grid = np.arange(.01, 1, .01)
        return cls(grid, grid ** (a - 1) * (1 - grid) ** (b - 1), "stand-in beta(mean .198, sd .07)")

    @classmethod
    def read(cls, path: Path) -> Population:
        """The board's posterior: JSON with either `absent_share` samples (a list; the joint posterior's draws, so
        marginalising is dropping the other parameters) or `absent_share` as {"grid": [...], "weight": [...]}."""
        a = json.loads(path.read_text())["absent_share"]
        grid = np.arange(.005, 1, .01)
        if isinstance(a, dict):
            w = np.interp(grid, np.asarray(a["grid"], float), np.asarray(a["weight"], float), left=0, right=0)
        else:
            w = np.histogram(np.asarray(a, float), bins=np.arange(0, 1.001, .01))[0].astype(float)
        return cls(grid, w, str(path))

    def summary(self) -> dict:
        return {"source": self.source, "point": self.point, "central90": self.central}


class Table:
    """The readout's shortlist rows with each row's kind, and per query: fold, class, trainability and the truth's kind
    (-1 where no truth is among the rows)."""

    def __init__(self, omni: str = "omni-kin2"):
        self.b = ro.bench()
        self.listed, self.idx = ro.shortlist_index(self.b)
        on = np.zeros(len(self.b.rows["key"]), bool)
        on[self.listed] = True
        self.on = on
        c = pl.read_parquet(ro.assemble(omni), columns=["qid", "is_true", "in_library", "in_pubchem", "in_coconut",
                                                        "in_lotus", "spec_n", "query_mass", "omni_ll", "omni_r_list",
                                                        *EVIDENCE])
        flagged = (c["in_pubchem"] | c["in_coconut"] | c["in_lotus"]).to_numpy()
        self.kind = np.where(c["in_library"].to_numpy(), 0, np.where(flagged, 1, 2))
        self.rows = c.with_columns(kind=pl.Series(self.kind))
        q = self.b.queries
        truth = (self.rows.filter("is_true").group_by("qid").agg(tk=pl.col("kind").min()))
        qs = (q.select("qid", cls=pl.col("stratum").str.split("/").list.get(1))
              .with_columns(ok=pl.Series(ro.trainable(self.b)))
              .join(ro.fold_map(self.b), on="qid", how="left", validate="1:1", maintain_order="left")
              .join(truth, on="qid", how="left", validate="1:1", maintain_order="left"))
        assert (qs["qid"] == q["qid"]).all()
        self.qs = qs
        self.cls = qs["cls"].to_numpy()
        self.fold = qs["fold"].to_numpy()
        self.ok = qs["ok"].to_numpy()
        self.tk = qs["tk"].fill_null(-1).to_numpy()
        self.lab = self.tk >= 0
        self.stratum = q["stratum"].to_numpy()
        self.pool = q["stratum"].str.split("/").list.get(0).to_numpy()
        assert all((self.tk[self.lab & (self.cls == c)] == k).mean() > .99 for k, c in enumerate(CLASSES))
        self.recall = np.array([self.lab[self.cls == c].mean() for c in CLASSES])
        pos = {v: i for i, v in enumerate(q["qid"].to_list())}
        self.rq = np.array([pos[v] for v in self.rows["qid"].to_list()])

    def kind_prior(self, share3: float) -> np.ndarray:
        """pi(k) over the queries whose truth is among the rows: class share x the class's generator recall."""
        t = np.array([class_mix(share3)[c] for c in CLASSES]) * self.recall
        return t / t.sum()

    def base(self, name: str) -> np.ndarray:
        """A base's score on the bench rows (the shortlist's; others NaN): served stage2_q, or a readout arm (+ 2q
        unless it reads c2)."""
        if name == "stage2_q":
            return np.where(self.on, self.b.rows["stage2_q"], np.nan)
        arm = ro.ARMS[name]
        s = ro.to_bench(self.b, np.load(ro.OUT / (ro.network_of(arm, "omni-kin2") or "base") / f"{name}.npy"),
                        self.listed, self.idx)
        return s if {"PMI", "C2P", "C2Q"} & set(arm.keep) else ro.fuse_q(self.b, s)

    def z(self, bench_score: np.ndarray) -> np.ndarray:
        """The base's within-query z-score on the shortlist rows (row order of `rows`)."""
        s = np.empty(self.rows.height)
        s[self.idx] = bench_score[self.listed]
        return (pl.DataFrame({"q": self.rows["qid"], "s": s})
                .select(((pl.col("s") - pl.col("s").mean().over("q")) / pl.col("s").std().over("q")).fill_nan(0)
                        .fill_null(0))["s"].to_numpy())


def summaries(t: Table, z: np.ndarray, version: str) -> np.ndarray:
    """Query summaries (one row per bench query, in query order) for gate `version` (`__doc__`)."""
    c = t.rows.with_columns(z=pl.Series(z))
    scored = version != "nz"  # nz: nothing derived from the readout's scores
    cols = ["z"] * scored + [*EVIDENCE] + (["omni_ll", "omni_r_list"] if version in ("v2", "nz") else [])
    top = c.group_by("qid").agg([pl.col(e).max().alias(f"{e}_q") for e in cols]
                                + [pl.len().alias("n"), pl.col("spec_n").first(), pl.col("query_mass").first(),
                                   pl.col("z").exp().sum().log().alias("mass_q")])
    pk = c.group_by("qid", "kind").agg([pl.col(e).max() for e in cols]
                                       + [pl.len().alias("nk"), pl.col("z").exp().sum().log().alias("mass"),
                                          pl.col("z").top_k(2).sort(descending=True).alias("top2")])
    f = top
    for k in range(3):
        g = pk.filter(pl.col("kind") == k).join(top, on="qid")
        keep = [pl.col("nk").log1p().alias(f"n{k}"),
                *[(pl.col(e) - pl.col(f"{e}_q")).alias(f"{e}_gap{k}") for e in cols],
                *[pl.col(e).alias(f"{e}_max{k}") for e in ("omni_total", "lm_llr", "lib_sim_max")]]
        if version == "v2":
            keep += [(pl.col("mass") - pl.col("mass_q")).alias(f"mass{k}"),
                     (pl.col("top2").list.get(0) - pl.col("top2").list.get(1, null_on_oob=True)).alias(f"margin{k}")]
        if version in ("v2", "nz"):
            keep += [pl.col("omni_ll").alias(f"omni_ll_max{k}")]
        f = f.join(g.select("qid", *keep), on="qid", how="left")
    if scored:
        f = f.join(c.sort("z", descending=True).group_by("qid").agg(pl.col("kind").first().alias("top_kind")),
                   on="qid")
    f = t.qs.select("qid").join(f, on="qid", how="left", maintain_order="left")
    drop = ["qid", *[f"{e}_q" for e in cols], *["mass_q"] * (not scored)]
    return f.drop(drop).to_numpy().astype(float)


def gate(t: Table, x: np.ndarray, focus: np.ndarray | None = None) -> np.ndarray:
    """P(k | q) per query, balanced over k, out of fold: each fold's queries by a gate fitted on the others'
    trainable queries whose truth is among the rows. `focus` (per query, >= 0) weights queries within a kind; the
    kinds stay balanced in total weight."""
    p = np.full((len(x), 3), 1 / 3)
    focus = np.ones(len(x)) if focus is None else focus
    for f in range(ro.FOLDS):
        tr = (t.fold != f) & t.lab & t.ok
        per_kind = np.bincount(t.tk[tr], weights=focus[tr], minlength=3)
        w = focus[tr] / (3 * per_kind[t.tk[tr]])
        m = lgb.train(GATE, lgb.Dataset(x[tr], t.tk[tr], weight=w * tr.sum()), num_boost_round=300)
        p[t.fold == f] = m.predict(x[t.fold == f])
    return p


def smoothed_oracle(t: Table, target: np.ndarray | None) -> np.ndarray:
    """The truth's kind as a balanced posterior; with `target` (per true kind, a mean posterior on it) smoothed
    toward uniform to that mean."""
    p = np.full((len(t.tk), 3), 1 / 3)
    for k in range(3):
        sel = t.tk == k
        a = 1 - 1e-3 if target is None else (target[k] - 1 / 3) / (2 / 3)
        p[sel] = (1 - a) / 3
        p[sel, k] += a
    return p


def shifted(p: np.ndarray, pi: np.ndarray) -> np.ndarray:
    q = p * pi * 3
    return q / q.sum(1, keepdims=True)


def evidence(t: Table, p: np.ndarray, population: Population | float) -> np.ndarray:
    """Per row: log P_pi(kind | q) - log pi(kind), at a fixed absent share or integrated over a `Population`."""
    if isinstance(population, Population):
        pis = np.array([t.kind_prior(s) for s in population.grid])
        pq = sum(wi * shifted(p, pi) for wi, pi in zip(population.w, pis, strict=True))
        pi = population.w @ pis
    else:
        pi = t.kind_prior(population)
        pq = shifted(p, pi)
    return np.log(np.clip(pq[t.rq, t.kind], 1e-9, 1)) - np.log(pi[t.kind])


def per_query(t: Table, base: np.ndarray, z: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """(queries x GAMMAS) RR of z + g ev for each g."""
    scores = {f"g{g}": ro.to_bench(t.b, z + g * ev + 1e-9 * z, t.listed, t.idx) for g in GAMMAS}
    per = query_rr(t.b, scores, "all")
    return per.select(list(scores)).to_numpy()


def mix(rr: np.ndarray, t: Table, share3: float, sel: np.ndarray | None = None) -> float:
    """The board's class mix of a per-query value over `sel`, renormalised over the classes `sel` holds."""
    w = class_mix(share3)
    sel = np.ones(len(rr), bool) if sel is None else sel
    held = [c for c in CLASSES if (sel & (t.cls == c)).any()]
    return sum(w[c] * rr[sel & (t.cls == c)].mean() for c in held) / sum(w[c] for c in held)


def crossfit(t: Table, grid: np.ndarray, share3: float) -> tuple[np.ndarray, list[float]]:
    """Each fold's queries at the g that maximises the other folds' mix at `share3`."""
    out = np.empty(len(grid))
    chosen = []
    for f in range(ro.FOLDS):
        j = max(range(len(GAMMAS)), key=lambda j: mix(grid[:, j], t, share3, t.fold != f))
        chosen.append(GAMMAS[j])
        out[t.fold == f] = grid[t.fold == f, j]
    return out, chosen


def boot(t: Table, sel: np.ndarray, stat, draws: int = 2000) -> list[float]:
    """95% interval of `stat(index)` over `sel`'s queries, resampling within the bench's cells."""
    cells = [x for s in np.unique(t.stratum) if len(x := np.flatnonzero(sel & (t.stratum == s)))]
    rng = np.random.default_rng(0)
    return [float(v) for v in np.percentile(
        [stat(np.concatenate([rng.choice(x, len(x)) for x in cells])) for _ in range(draws)], [2.5, 97.5])]


def read(t: Table, d: np.ndarray, share3: float, sel: np.ndarray) -> dict:
    """A per-query delta over `sel`: its mix at `share3` with a paired interval, and its per-class means."""
    held = [c for c in CLASSES if (sel & (t.cls == c)).any()]
    w = class_mix(share3)
    def stat(i):
        return sum(w[c] * d[i][t.cls[i] == c].mean() for c in held) / sum(w[c] for c in held)
    return {"mix": mix(d, t, share3, sel), "ci": boot(t, sel, stat),
            **{c: float(d[sel & (t.cls == c)].mean()) for c in held}}


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """P(a positive outscores a negative), ties half."""
    r = rankdata(score) - 1
    n1 = pos.sum()
    return float((r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(pos) - n1)))


def gate_quality(t: Table, p: np.ndarray) -> dict:
    """Per pool and overall, on the queries whose truth is among the rows. `natural`: log loss and per-class mean
    posterior on the truth's kind, shifted to the trainable labelled queries' kind shares. Prior-free: the balanced
    confusion (true class x argmax kind), and R-vs-F separability as the AUC of log P(R)/P(F) on C1 + C2 (C1
    positive), with an interval."""
    prior = np.bincount(t.tk[t.lab & t.ok], minlength=3) / (t.lab & t.ok).sum()
    q = shifted(p, prior)
    lr = np.log(p[:, 0]) - np.log(p[:, 1])
    out = {}
    for name in ("all", *POOLS):
        sel = t.lab & ((t.pool == name) if name != "all" else True)
        g = {"n": {c: int((sel & (t.cls == c)).sum()) for c in CLASSES},
             "logloss": float(-np.log(q[sel, t.tk[sel]]).mean()),
             "mean_p_truth_kind": {c: float(q[sel & (t.cls == c), k].mean())
                                   for k, c in enumerate(CLASSES) if (sel & (t.cls == c)).any()},
             "confusion": {c: np.bincount(p[sel & (t.cls == c)].argmax(1), minlength=3).tolist()
                           for c in CLASSES if (sel & (t.cls == c)).any()}}
        rf = sel & (t.tk <= 1)
        if (rf & (t.tk == 0)).any() and (rf & (t.tk == 1)).any():
            g["auc_RvF"] = auc(lr[rf], t.tk[rf] == 0)
            g["auc_RvF_ci"] = boot(t, rf, lambda i: auc(lr[i], t.tk[i] == 0))
        out[name] = g
    return out


def shuffled(t: Table, p: np.ndarray) -> np.ndarray:
    """`p` permuted among the labelled queries of the same true kind, bench cell (pool x class) and fold: the gate's
    confusion in each cell, without its per-query information."""
    out = p.copy()
    rng = np.random.default_rng(0)
    for cell in np.unique(t.stratum):
        for k in range(3):
            for f in range(ro.FOLDS):
                i = np.flatnonzero((t.tk == k) & (t.stratum == cell) & (t.fold == f))
                out[i] = p[rng.permutation(i)]
    return out


def run(base_name: str, t: Table, pop: Population, out: Path) -> dict:
    base = t.base(base_name)
    z = t.z(base)
    base_rr = query_rr(t.b, {"base": base}, "all")["base"].to_numpy()
    np.save(out / f"{base_name}_base.npy", base_rr)
    posts = {v: gate(t, summaries(t, z, v)) for v in ("v1", "v2")}
    posts["shuffle"] = shuffled(t, posts["v2"])
    posts["class"] = smoothed_oracle(t, np.array([posts["v2"][t.tk == k, k].mean() for k in range(3)]))
    posts["oracle"] = smoothed_oracle(t, None)
    for v in ("v1", "v2"):
        np.save(out / f"{base_name}_post_{v}.npy", posts[v])
    sels = {"mix": np.ones(len(t.cls), bool), **{pool: t.pool == pool for pool in POOLS}}
    base_reads = {name: {c: float(base_rr[sel & (t.cls == c)].mean()) for c in CLASSES if (sel & (t.cls == c)).any()}
                  for name, sel in sels.items()}
    result = {"base": base_name, "population": pop.summary(), "recall": t.recall.tolist(),
              "kind_prior_point": t.kind_prior(pop.point).tolist(), "base_rr": base_reads,
              "gate": {v: gate_quality(t, posts[v]) for v in ("v1", "v2", "shuffle", "class")}, "variants": {}}
    grids = {"v1-point": (posts["v1"], pop.point), "v2-point": (posts["v2"], pop.point), "v2-int": (posts["v2"], pop),
             "shuffle": (posts["shuffle"], pop.point), "class": (posts["class"], pop.point),
             "oracle": (posts["oracle"], pop.point)}
    for name, (p, at) in grids.items():
        rr, chosen = crossfit(t, per_query(t, base, z, evidence(t, p, at)), pop.point)
        d = rr - base_rr
        reads = {f"{s:.3f}": read(t, d, s, sels["mix"]) for s in SHARES}
        pools = {pool: {"point": read(t, d, pop.point, sels[pool]),
                        "mix_by_share": {f"{s:.3f}": mix(d, t, s, sels[pool]) for s in SHARES}} for pool in POOLS}
        result["variants"][name] = {"g": chosen, "point": read(t, d, pop.point, sels["mix"]), "reads": reads,
                                    "pools": pools}
        np.save(out / f"{base_name}_{name}.npy", rr)
        print(base_name, name, chosen, {s: round(r["mix"], 4) for s, r in reads.items()},
              {pool: round(x["point"]["mix"], 4) for pool, x in pools.items()}, flush=True)
    # the share-tuned layer: pi and g set for each share (v2), the regret reference
    tuned = {}
    for s in SHARES:
        rr, _ = crossfit(t, per_query(t, base, z, evidence(t, posts["v2"], s)), s)
        tuned[f"{s:.3f}"] = mix(rr - base_rr, t, s)
    inside = [f"{s:.3f}" for s in SHARES if pop.central[0] <= s <= pop.central[1]]
    for name, v in result["variants"].items():
        if name in ("v1-point", "v2-point", "v2-int"):
            v["regret"] = {s: tuned[s] - r["mix"] for s, r in v["reads"].items()}
            v["worst_regret"] = max(v["regret"].values())
            v["worst_regret_central90"] = max(v["regret"][s] for s in inside) if inside else None
    result["tuned"] = tuned
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", action="append", required=True, help="stage2_q or a readout arm (repeatable)")
    ap.add_argument("--posterior", type=Path, help="the board's posterior (`Population.read`); default the stand-in")
    args = ap.parse_args()
    pop = Population.read(args.posterior) if args.posterior else Population.stand_in()
    out = OUT if not args.posterior else OUT / args.posterior.stem
    out.mkdir(parents=True, exist_ok=True)
    t = Table()
    for name in args.base:
        r = run(name, t, pop, out)
        (out / f"{name}.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: r[k] for k in ("base", "population", "base_rr", "gate", "tuned")}, indent=1), flush=True)
        for v, x in r["variants"].items():
            print(v, "g", x["g"], "worst regret", x.get("worst_regret"), x.get("worst_regret_central90"),
                  {s: (round(y["mix"], 4), [round(c, 4) for c in y["ci"]]) for s, y in x["reads"].items()}, flush=True)


if __name__ == "__main__":
    main()
