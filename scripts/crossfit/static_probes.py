from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT, judge, lists, roster
from casmi.core.metric import expected_rr

PUBLIC = {"prior": 0.121, "np_first": 0.173, "np_last": 0.010}
SAMPLE = 4000
SEED = 20261212


def strata(table: pl.DataFrame, literature: np.ndarray) -> pl.DataFrame:
    one = table.filter(~pl.col("store_dropped")).unique("mol_id", keep="first", maintain_order=True)
    lit = pl.Series(literature[one["bag"].to_numpy()])
    source = pl.when(pl.col("libs").list.contains("enveda-180")).then(pl.lit("e180")).when(pl.col("libs").list.contains("enveda-np-examples")).then(pl.lit("npx")).otherwise(pl.lit("public"))
    kind = pl.when("synth").then(pl.lit("synth")).when("np").then(pl.lit("np")).otherwise(pl.lit("other"))
    return one.with_columns(annotated=lit > 0, source=source, kind=kind).with_columns(
        stratum=pl.when("absent").then(pl.format("absent|{}|{}", "kind", "source"))
        .when(pl.col("kind") == "np").then(pl.format("np|{}|{}", pl.when("annotated").then(pl.lit("annotated")).otherwise(pl.lit("unannotated")), "source"))
        .otherwise(pl.format("{}|{}", "kind", "source")))


def probes(source: lists.Lists, bags: np.ndarray) -> dict[str, np.ndarray]:
    names = source.cat.manifest["prior"]
    col = {n: names.index(n) for n in ("log1p_pc_literature", "log1p_pc_patents", "log1p_pc_synonyms", "in_coconut", "in_lotus")}
    n = source.cat.n
    scans, mass = source.view(bags, None)
    out = {k: np.zeros(len(bags)) for k in PUBLIC}
    where = {b: i for i, b in enumerate(bags.tolist())}
    for part in source.plan(bags, mass, 128, 300_000):
        b = source.batch(bags[part], scans[part], mass[part])
        stored = b.rows < n
        prior = b.prior.astype(np.float64)
        base = prior[:, col["log1p_pc_literature"]] + prior[:, col["log1p_pc_patents"]] + 0.5 * prior[:, col["log1p_pc_synonyms"]]
        member = (prior[:, col["in_coconut"]] > 0) | (prior[:, col["in_lotus"]] > 0)
        ident = np.full(len(b.rows), -1, np.int64)
        ident[stored] = np.asarray(source.cat.ident[b.rows[stored]])
        score = {"prior": base, "np_first": 100.0 * member + base, "np_last": -100.0 * member + base}
        for i, bag in enumerate(b.bag.tolist()):
            truth = source.truth_row[bag]
            lo, hi = b.lo[i, 0], b.hi[i, 0]
            if truth < 0 or truth >= n or b.target[i] < 0 or lo == hi:
                continue
            keys, inverse = np.unique(ident[lo:hi], return_inverse=True)
            own = inverse[b.target[i] - lo]
            for name, s in score.items():
                best = np.full(len(keys), -np.inf)
                np.maximum.at(best, inverse, s[lo:hi])
                better = int((best > best[own]).sum())
                tied = int((best == best[own]).sum()) - 1
                out[name][where[bag]] = expected_rr(np.array([better]), np.array([tied]))[0]
    return out


def feasible(cells: dict[str, dict[str, float]], groups: dict[str, list[str]], size: int, draws: int = 400_000) -> dict:
    rng = np.random.default_rng(SEED)
    names = list(groups)
    w = rng.dirichlet(np.full(len(names), 0.5), draws)
    value = np.array([[np.mean([cells[c][p] for c in groups[g]]) if groups[g] else 0.0 for p in PUBLIC] for g in names])
    second = np.array([[np.mean([cells[c][p + "_sq"] for c in groups[g]]) if groups[g] else 0.0 for p in PUBLIC] for g in names])
    mean = w @ value
    se = np.sqrt(np.maximum(w @ second - mean**2, 1e-6) / size)
    z = (mean - np.array(list(PUBLIC.values()))) / se
    logw = -0.5 * (z**2).sum(1)
    p = np.exp(logw - logw.max())
    p /= p.sum()
    order = {g: np.argsort(w[:, i]) for i, g in enumerate(names)}

    def interval(i, g):
        c = np.cumsum(p[order[g]])
        return [float(w[order[g], i][np.searchsorted(c, q)]) for q in (0.05, 0.5, 0.95)]

    best = int(np.argmax(logw))
    return {"public_size": size, "effective_draws": float(1 / (p**2).sum()), "weights_q05_q50_q95": {g: interval(i, g) for i, g in enumerate(names)},
            "best": {"weights": dict(zip(names, w[best].tolist(), strict=True)), "predicted": dict(zip(PUBLIC, mean[best].tolist(), strict=True))},
            "correlation": {f"{a}~{b}": float(np.cov(w[:, i], w[:, j], aweights=p)[0, 1] / np.sqrt(np.cov(w[:, i], aweights=p) * np.cov(w[:, j], aweights=p)))
                            for i, a in enumerate(names) for j, b in enumerate(names) if i < j}}


if __name__ == "__main__":
    table = roster.load()
    source = lists.Lists(lists.instrument_ppm(table, np.arange(table.height)), table)
    names = source.cat.manifest["prior"]
    literature = np.zeros(table.height)
    have = np.flatnonzero(source.truth_row >= 0)
    order = np.argsort(source.truth_row[have])
    literature[have[order]] = np.asarray(source.cat.prior[source.truth_row[have][order]])[:, names.index("log1p_pc_literature")]
    s = strata(table, literature)
    rng = np.random.default_rng(SEED)
    picked = np.sort(np.concatenate([rng.permutation(g["bag"].to_numpy())[:SAMPLE] for _, g in s.filter(~pl.col("absent")).group_by("stratum")]))
    rr = probes(source, picked)
    frame = s.filter(pl.col("bag").is_in(picked.tolist())).sort("bag").with_columns(**{k: pl.Series(v) for k, v in rr.items()})
    sizes = dict(s.group_by("stratum").len().sort("stratum").rows())
    cells = {}
    for (name,), g in frame.group_by("stratum"):
        report = judge.headline(g["cluster"].to_numpy(), np.full(g.height, name), {k: g[k].to_numpy() for k in PUBLIC}, {})["cells"][name]
        cells[name] = {"molecules": sizes[name], "scored": g.height, **{k: v[0] for k, v in report["rr"].items()},
                       **{k + "_ci": v[1:] for k, v in report["rr"].items()}, **{k + "_sq": float((g[k].to_numpy() ** 2).mean()) for k in PUBLIC}}
    groups = {
        "np_annotated": [c for c in cells if c.startswith("np|annotated")], "np_unannotated": [c for c in cells if c.startswith("np|unannotated")],
        "other_public": ["other|public"], "other_e180": ["other|e180"], "absent": []}
    out = {"public": PUBLIC, "strata": dict(sorted(cells.items())), "absent_molecules": {k: v for k, v in sizes.items() if k.startswith("absent")},
           "mixture": {str(n): feasible(cells, groups, n) for n in (133, 200)}}
    (OUT / "static_probes.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, c in sorted(cells.items()):
        print(name, c["molecules"], c["scored"], *(f"{k} {c[k]:.4f} [{c[k + '_ci'][0]:.4f},{c[k + '_ci'][1]:.4f}]" for k in PUBLIC))
    print(json.dumps(out["mixture"]))
