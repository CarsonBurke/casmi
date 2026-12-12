"""Cross-fit the write gate by truth-formula fold and read it on the bench against the archived .510 order.

    python -m casmi.gate.run /abs/data/bench/v3 --out /abs/data/tmp/gate_20261120

Variants differ only in the query evidence the channel offsets read (`casmi.gate.data.GROUPS`):
  const    no query evidence: one global split of mass between catalogue, writes and neither
  full     every group
  nomem    every group but catalogue membership, popularity and retrieval provenance
  member   membership alone (how far the shortcut goes by itself)
Each is cross-fitted over truth-formula folds; `*_lopo` instead leaves a whole panel out (a different lab and
selection, the closest offline stand-in for a fresh test lab). L2 comes from inner formula folds on each split's
training queries. Outputs per variant:
held-out log P for every bench row (NaN outside the release's ordered rows), the gate per query, coefficients,
and paired query-bootstrap reads per panel and class.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.bench import Bench
from casmi.bench.__main__ import paired_intervals, projected_rr
from casmi.gate import model
from casmi.gate.data import FOLDS, GROUPS, WRITE_FEATURES, Items, load

# (variant, splits) tasks: every variant cross-fitted by formula; the transfer read leaves a whole panel out.
VARIANTS: dict[str, tuple[str, ...]] = {
    "const": (),
    "full": tuple(c for g in GROUPS.values() for c in g),
    "nomem": tuple(c for name, g in GROUPS.items() if name != "membership" for c in g),
    "member": GROUPS["membership"],
    # Within-query contrasts only: no absolute score level, size or acquisition count, which move with the lab.
    "relative": ("c_gap12", "c_gap15", "c_mass25", "c_formulas25", "c_formula_gap", "w_gap_best", "w_cat_top_vs_best",
                 "w_sampled12", "w_log_distinct", "w_top_listed", "w_listed10", "w_pmi_best"),
}
TASKS = [*((v, "formula") for v in ("const", "full", "nomem", "member", "relative")),
         *((v, "panel") for v in ("const", "full", "nomem", "relative"))]
CONTRASTS = (("full", "release"), ("nomem", "release"), ("relative", "release"), ("const", "release"),
             ("member", "release"), ("no_insert", "release"), ("full", "nomem"), ("full", "const"), ("nomem", "const"),
             ("nomem", "relative"), ("full_lopo", "release"), ("nomem_lopo", "release"), ("relative_lopo", "release"),
             ("const_lopo", "release"), ("full_lopo", "const_lopo"), ("nomem_lopo", "const_lopo"),
             ("full_lopo", "nomem_lopo"), ("relative_lopo", "nomem_lopo"), ("oracle_shift", "release"))
L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
DRAWS = 2000
WORKERS, WORKER_THREADS = 4, 2  # the 8-worker budget
PREVALENCE = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)


def lists_for(items: Items, columns: tuple[str, ...], train: np.ndarray) -> model.Lists:
    """Standardised evidence; centring and scale from the training queries (and their write items) only."""
    h = items.h.select(columns).to_numpy() if columns else np.zeros((len(items.h), 0))
    mu, sd = h[train].mean(0), h[train].std(0)
    h = (h - mu) / np.where(sd > 0, sd, 1.0)
    w_train = train[items.w_q]
    wmu, wsd = items.w_x[w_train].mean(0), items.w_x[w_train].std(0)
    w_x = (items.w_x - wmu) / np.where(wsd > 0, wsd, 1.0)
    c_sd = items.cat_x[train[items.cat_q]].std(0)
    return model.Lists(items.cat_x / c_sd, items.cat_q, items.cat_y, w_x, items.w_q, items.w_y, h)


def choose_l2(lists: model.Lists, folds: np.ndarray, train: np.ndarray) -> tuple[float, dict]:
    """The L2 strength with the best inner held-out NLL, the inner folds being `folds` restricted to `train`."""
    inner = {}
    for l2 in L2_GRID:
        nll = []
        for f in np.unique(folds[train]):
            p, _ = model.fit(lists.subset(train & (folds != f)), l2)
            nll.append(model.query_nll(p, lists.subset(train & (folds == f))))
        inner[l2] = float(np.concatenate(nll).mean())
    return min(inner, key=inner.get), inner


Split = tuple[str, np.ndarray, np.ndarray]  # name, held-out queries, training queries


def formula_splits(items: Items) -> list[Split]:
    folds = items.queries["fold"].to_numpy()
    return [(f"fold{f}", folds == f, folds != f) for f in range(FOLDS)]


def panel_splits(items: Items) -> list[Split]:
    """Leave one panel (lab and selection) out; training also drops every query sharing a truth formula with it."""
    panel = items.queries["panel"].to_numpy()
    formula = items.queries["truth_formula"].to_numpy()
    out = []
    for name in ("pub", "np", "e180"):
        test = panel == name
        out.append((name, test, ~test & ~np.isin(formula, formula[test])))
    return out


SPLITS = {"formula": formula_splits, "panel": panel_splits}


def heldout(items: Items, columns: tuple[str, ...], splits: str) -> dict:
    """Held-out log P of every item: each split fits on its training queries (L2 by inner formula folds there) and
    predicts its held-out ones, which partition the queries."""
    folds = items.queries["fold"].to_numpy()
    n = len(folds)
    lp_cat, lp_w, lp_null = np.full(len(items.cat_q), np.nan), np.full(len(items.w_q), np.nan), np.full(n, np.nan)
    nll, train_share = np.full(n, np.nan), np.full(n, np.nan)
    absent = np.bincount(items.cat_q, items.cat_y, n) == 0
    record = []
    for name, test, train in SPLITS[splits](items):
        lists = lists_for(items, columns, train)
        l2, inner = choose_l2(lists, folds, train)
        p, info = model.fit(lists.subset(train), l2)
        if not p.theta_c[1] < 0:
            raise RuntimeError(f"{name}: the rank coefficient reached its bound; tied rows would leave release order")
        held = lists.subset(test)
        lp = model.log_probs(p, held)
        lp_cat[test[items.cat_q]] = lp.cat
        lp_w[test[items.w_q]] = lp.w
        lp_null[test] = lp.null
        nll[test] = model.query_nll(p, held)
        train_share[test] = absent[train].mean()
        record.append({"split": name, "train_queries": int(train.sum()), "test_queries": int(test.sum()),
                       "train_absent_share": float(absent[train].mean()), "l2": l2, "inner_nll": inner,
                       "fit": info, "packed": p.pack().tolist(), "theta_c": p.theta_c.tolist(),
                       "theta_w": dict(zip(WRITE_FEATURES, p.theta_w.tolist(), strict=True)),
                       "beta_w": dict(zip(columns, p.beta_w.tolist(), strict=True)), "beta_0": dict(zip(columns, p.beta_0.tolist(), strict=True)),
                       "a_w": p.a_w, "a_0": p.a_0})
    if np.isnan(lp_null).any():
        raise RuntimeError("the splits do not cover every query")
    p_writes = np.bincount(items.w_q, np.exp(lp_w), n)
    return {"lp_cat": lp_cat, "lp_w": lp_w, "lp_null": lp_null, "nll": nll, "fits": record, "train_share": train_share,
            "p_writes": p_writes, "absent": p_writes + np.exp(lp_null), "usage": usage.process()}


def task_name(variant: str, splits: str) -> str:
    return variant if splits == "formula" else f"{variant}_lopo"


def _threads(n: int) -> None:
    threadpool_limits(n)


def row_scores(items: Items, total: int, lp_cat: np.ndarray, lp_w: np.ndarray) -> np.ndarray:
    out = np.full(total, np.nan)
    out[items.cat_row] = lp_cat
    out[items.w_row] = lp_w
    return out


class Reader:
    """Per-query RR@25 for packed row scores, through the bench's read cache (roster `all`)."""

    def __init__(self, bench: Bench):
        self.mask = bench.row_mask("all")
        self.projection = [np.load(bench.read_cache / f"all_{name}.npy", mmap_mode="r")
                           for name in ("row_to_key", "key_off", "key_truth")]
        self.baseline = pl.read_parquet(bench.read_cache / "incumbents_all.parquet")
        if not self.baseline["query_id"].equals(bench.queries["query_id"]):
            raise ValueError("incumbent query order differs from the bench")

    def rr(self, scores: np.ndarray) -> np.ndarray:
        return projected_rr(*self.projection, scores[self.mask])[0]


def paired(a: np.ndarray, b: np.ndarray, cells: pl.DataFrame, weights: np.ndarray | None = None) -> list[dict]:
    """Mean of a - b per panel and class with a stratified paired query bootstrap (the bench's own when unweighted)."""
    out = []
    groups = [("all", None, np.ones(len(a), bool))]
    for panel in ("pub", "np", "e180"):
        pm = (cells["panel"] == panel).to_numpy()
        groups.append((panel, None, pm))
        for cls in ("C1", "C2", "C3"):
            m = pm & (cells["cls"] == cls).to_numpy()
            if m.any():
                groups.append((panel, cls, m))
    for cls in ("C1", "C2", "C3"):
        groups.append(("all", cls, (cells["cls"] == cls).to_numpy()))
    strata = cells["stratum"].to_numpy()
    for panel, cls, m in groups:
        d = (a - b)[m]
        if weights is None:
            lo, hi = paired_intervals(d[:, None], strata[m], DRAWS)[0]
            mean = float(d.mean())
        else:
            mean, (lo, hi) = weighted_interval(d, weights[m], strata[m])
        out.append({"panel": panel, "cls": cls, "queries": int(m.sum()), "a": float(a[m].mean()),
                    "b": float(b[m].mean()), "delta": mean, "ci95": [float(lo), float(hi)],
                    "improved": int((d > 1e-12).sum()), "worsened": int((d < -1e-12).sum())})
    return out


def weighted_interval(d: np.ndarray, w: np.ndarray, strata: np.ndarray) -> tuple[float, tuple[float, float]]:
    rng = np.random.default_rng(0)
    num, den = np.zeros(DRAWS), np.zeros(DRAWS)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        draw = idx[rng.integers(len(idx), size=(DRAWS, len(idx)))]
        num += (d[draw] * w[draw]).sum(1)
        den += w[draw].sum(1)
    est = num / den
    return float((d * w).sum() / w.sum()), tuple(np.quantile(est, (.025, .975)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", help="variant:formula|panel subset of TASKS (default: all)")
    args = ap.parse_args()
    tasks = TASKS if not args.tasks else [tuple(t.split(":")) for t in args.tasks]
    threadpool_limits(8)
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        root = json.loads((args.pack / "binding.json").read_text())
        data = Path(root["request"]["data"])
        bench = Bench(args.pack / "dev", data)
        items = load(bench, data)
        reader = Reader(bench)
        total = len(bench.rows["key"])
        cells = items.queries
        release = bench.rows["release"]
        rr = {"release": reader.rr(release)}
        if not np.allclose(rr["release"], reader.baseline["release"].to_numpy()):
            raise ValueError("the release read through the gate's reader differs from the bench's")
        no_insert = np.where(bench.rows["written"], np.nan, release)
        rr["no_insert"] = reader.rr(no_insert)

        absent = (np.bincount(items.cat_q, items.cat_y, len(cells)) == 0)
        report = {"queries": len(cells), "absent_from_catalogue": int(absent.sum()),
                  "truth_in_writes": int((np.bincount(items.w_q, items.w_y, len(cells)) > 0).sum()),
                  "variants": {}}
        per_query = cells.with_columns(absent=pl.Series(absent))
        fitted = {}
        with ProcessPoolExecutor(WORKERS, mp.get_context("forkserver"), initializer=_threads,
                                 initargs=(WORKER_THREADS,)) as pool:
            jobs = {task_name(v, sp): pool.submit(heldout, items, VARIANTS[v], sp) for v, sp in tasks}
            work = {name: job.result() for name, job in jobs.items()}
        for (variant, _), name in zip(tasks, work, strict=True):
            columns = VARIANTS[variant]
            fit = fitted[name] = work[name]
            report.setdefault("worker_usage", {})[name] = fit.pop("usage")
            scores = row_scores(items, total, fit["lp_cat"], fit["lp_w"])
            np.save(args.out / f"scores_{name}.npy", scores)
            rr[name] = reader.rr(scores)
            per_query = per_query.with_columns(pl.Series(f"absent_{name}", fit["absent"]),
                                               pl.Series(f"nll_{name}", fit["nll"]))
            report["variants"][name] = {"columns": list(columns), "heldout_nll": float(np.mean(fit["nll"])),
                                        "heldout_nll_by_panel": {p: float(fit["nll"][(cells["panel"] == p).to_numpy()].mean())
                                                                 for p in ("pub", "np", "e180")},
                                        "auc_absent": auc(fit["absent"], absent), "fits": fit["fits"],
                                        "calibration": calibration(fit["absent"], absent, cells)}

        if "full" in fitted:
            oracle_and_permutation(items, reader, total, absent, cells, fitted, rr, report)
        report["prevalence"] = prevalence_reads(items, reader, total, fitted, rr, absent, cells)

        for name, values in rr.items():
            per_query = per_query.with_columns(pl.Series(f"rr_{name}", values))
        per_query.write_parquet(args.out / "per_query.parquet")
        report["contrasts"] = {f"{a} - {b}": paired(rr[a], rr[b], cells) for a, b in CONTRASTS if a in rr and b in rr}
        report["rr"] = {k: float(v.mean()) for k, v in rr.items()}
        report["usage"] = scope.report()
    receipt.write(args.out / "result.json", report)
    print(json.dumps({"rr": report["rr"], "nll": {k: v["heldout_nll"] for k, v in report["variants"].items()},
                      "auc": {k: v["auc_absent"] for k, v in report["variants"].items()}}, indent=1))


def oracle_and_permutation(items, reader, total, absent, cells, fitted, rr, report) -> None:
    """A per-query oracle over one scalar shift of the write channel on the full model's held-out scores, and the
    full model's reliance on its membership columns."""
    full = fitted["full"]
    grid = np.concatenate([np.linspace(-15, 15, 31), [-np.inf]])
    oracle = np.full(len(cells), -1.0)
    for delta in grid:
        shifted = row_scores(items, total, full["lp_cat"], full["lp_w"] + delta)
        oracle = np.maximum(oracle, reader.rr(shifted))
    rr["oracle_shift"] = oracle
    report["membership_permutation"] = permutation_read(items, reader, total, absent, cells, full["fits"])


def auc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def calibration(p: np.ndarray, label: np.ndarray, cells: pl.DataFrame) -> list[dict]:
    edges = np.array([0, .02, .05, .1, .2, .4, .6, .8, .95, 1.0001])
    out = []
    for panel in ("all", "pub", "np", "e180"):
        m = np.ones(len(p), bool) if panel == "all" else (cells["panel"] == panel).to_numpy()
        b = np.digitize(p[m], edges) - 1
        for k in range(len(edges) - 1):
            sel = b == k
            if sel.any():
                out.append({"panel": panel, "bin": [float(edges[k]), float(edges[k + 1])], "n": int(sel.sum()),
                            "mean_p": float(p[m][sel].mean()), "observed": float(label[m][sel].mean())})
    return out


def prevalence_reads(items, reader, total, fitted, rr, absent, cells) -> list[dict]:
    """Dev queries reweighted to a target share of absent-from-catalogue truths, as trained and with the gate's odds
    corrected to that share (a known-prior label-shift correction from each split's own training share). The
    reweighting keeps dev's panel mix within each label, so it moves prevalence, not the evidence's distribution."""
    base = absent.mean()
    out = []
    for target in PREVALENCE:
        w = np.where(absent, target / base, (1 - target) / (1 - base))
        row = {"absent_share": target, "dev_share": float(base)}
        for name, fit in fitted.items():
            train = fit["train_share"]
            shift = np.log(target / (1 - target)) - np.log(train / (1 - train))
            corrected = reader.rr(row_scores(items, total, fit["lp_cat"], fit["lp_w"] + shift[items.w_q]))
            for label, values in ((name, rr[name]), (f"{name}_prior_corrected", corrected)):
                for ref in ("release", "no_insert"):
                    mean, ci = weighted_interval(values - rr[ref], w, cells["stratum"].to_numpy())
                    row[f"{label} - {ref}"] = {"delta": mean, "ci95": list(ci)}
        for ref in ("release",):
            mean, ci = weighted_interval(rr["no_insert"] - rr[ref], w, cells["stratum"].to_numpy())
            row[f"no_insert - {ref}"] = {"delta": mean, "ci95": list(ci)}
        row["release_rr"] = float((rr["release"] * w).sum() / w.sum())
        out.append(row)
    return out


def permutation_read(items, reader, total, absent, cells, fits) -> dict:
    """Refit nothing: shuffle the membership columns across held-out queries within each fold and re-read the
    full model's fold fits, to see how much of its held-out fit and RR rests on them."""
    rng = np.random.default_rng(0)
    folds = cells["fold"].to_numpy()
    columns = VARIANTS["full"]
    member = list(GROUPS["membership"])
    lp_cat, lp_w = np.full(len(items.cat_q), np.nan), np.full(len(items.w_q), np.nan)
    nll = np.full(len(folds), np.nan)
    gate = np.full(len(folds), np.nan)
    for f in range(FOLDS):
        test, train = folds == f, folds != f
        lists = lists_for(items, columns, train)
        p = model.Params.unpack(np.asarray(fits[f]["packed"]), *model.Params.sizes(lists))
        held = lists.subset(test)
        h = held.h.copy()
        idx = [columns.index(c) for c in member]
        h[:, idx] = h[rng.permutation(len(h))][:, idx]  # rows shuffled jointly: the membership profile stays whole
        held = model.Lists(held.cat_x, held.cat_q, held.cat_y, held.w_x, held.w_q, held.w_y, h)
        lp = model.log_probs(p, held)
        lp_cat[test[items.cat_q]], lp_w[test[items.w_q]] = lp.cat, lp.w
        nll[test] = model.query_nll(p, held)
        gate[test] = lp.absent()
    rr_perm = reader.rr(row_scores(items, total, lp_cat, lp_w))
    return {"heldout_nll": float(nll.mean()), "auc_absent": auc(gate, absent), "rr": float(rr_perm.mean()),
            "rr_by_panel": {p: float(rr_perm[(cells["panel"] == p).to_numpy()].mean()) for p in ("pub", "np", "e180")}}


if __name__ == "__main__":
    main()
