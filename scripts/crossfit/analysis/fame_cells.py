from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtr

from casmi.core.eval.report import prior_score
from casmi.pipeline.crossfit import ROOT, evaluate, fame, folds, panel, roster

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INTERIOR_EDGES = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

RUN = panel.RUNS / "fame_cells"
STAGE_1 = ("data/eval_v2/ranked_v3_frag_hn_nosid.parquet", "data/eval_v2/pool.parquet")
GUIDED = ("data/eval_v2g/ranked_v3_frag_hn_nosid.parquet", "data/eval_v2g/pool.parquet")
STAGE_2 = ("data/eval_v2g/ranked_v3frag_g_s2.parquet", "data/eval_v2g/pool.parquet")
PROBES = {"prior": 0.121, "np-prior": 0.173, "np-last": 0.010, "libsearch": 0.158}
BOARD = {"stage 2": 0.484, "top-1 only": 0.417, "ranks 26-50": 0.012, "rows_library": 0.157, "rows_not_pubchem": 0.063, "rows_lowlit_np": 0.003,
         "stage 1": None, "guided": None, "eval prior": None, "eval np-first": None, "eval np-last": None}
BIN = {"not in catalogue": 0, "0": 0, "1-10": 1, "11-100": 2, "101-1000": 3, ">1000": 4}
BIN_NAMES = ("<=0", "1-10", "11-100", "101-1000", ">1000")
KINDS = ("np", "other")
CELLS = 22
MIN_UNITS = 5
SLACK = 0.01
MEAN = (-2.0, 6.0)
SPREAD = (0.3, 6.0)
SEED = 20261212


def cell_name(i: int) -> str:
    if i >= 20:
        return f"{KINDS[i - 20]}|class3"
    return f"{KINDS[i // 10]}|class{(i % 10) // 5 + 1}|{BIN_NAMES[i % 5]}"


def cell_of(kind: pl.Expr, cls: pl.Expr, lit_bin: pl.Expr) -> pl.Expr:
    k = (kind != "np").cast(pl.Int64)
    return pl.when(cls == 3).then(20 + k).otherwise(k * 10 + (cls - 1) * 5 + lit_bin.replace_strict(BIN, return_dtype=pl.Int64))


def eval_units() -> pl.DataFrame:
    spec = importlib.util.spec_from_file_location("eval_literature", Path(__file__).with_name("eval_literature.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    table = roster.load()
    natural = table.group_by("mol_id").agg(natural=(pl.col("np") & ~pl.col("synth")).any())
    q = pl.read_parquet(ev.QUERIES).with_row_index("qid").cast({"qid": pl.UInt32, "mol_id": pl.UInt32}).select("qid", "mol_id", "pool", "cls")
    n = q.height
    q = fame.labelled(q.join(folds.load().select(pl.col("mol_id").cast(pl.UInt32), "cluster"), on="mol_id").join(natural.cast({"mol_id": pl.UInt32}), on="mol_id", how="left"))
    member = pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)
    parts = [ev.places(STAGE_2[0], pl.col("rank_score"), "s2", n), ev.places(STAGE_1[0], pl.col("rank_score"), "stage 1", n).select("qid", "stage 1"),
             ev.places(GUIDED[0], pl.col("rank_score"), "guided", n).select("qid", "guided"),
             ev.places(STAGE_2[1], prior_score(), "eval prior", n).select("qid", "eval prior"),
             ev.places(STAGE_2[1], member.cast(pl.Float64) * 1e6 + prior_score(), "eval np-first", n).select("qid", "eval np-first"),
             ev.places(STAGE_2[1], -member.cast(pl.Float64) * 1e6 + prior_score(), "eval np-last", n).select("qid", "eval np-last")]
    best = (pl.scan_parquet(ROOT / STAGE_2[0]).filter("is_true").sort("rank_score", descending=True).group_by("qid").agg(pl.col("ik14").first()).collect(engine="streaming"))
    rows = (pl.scan_parquet(ROOT / STAGE_2[1]).filter("is_true").select("qid", "ik14", "in_library", "in_pubchem", "pc_literature", lowlit_member=member).collect(engine="streaming"))
    best = best.join(rows, on=["qid", "ik14"], how="left")
    for part in [*parts, best.drop("ik14")]:
        q = q.join(part, on="qid", how="left")
    place = pl.col("s2_better") + 1
    hit = pl.col("s2_listed")
    library = pl.col("in_library").fill_null(False)
    pubchem = pl.col("in_pubchem").fill_null(False)
    lowlit = pubchem & (pl.col("pc_literature").fill_null(0) <= 10) & pl.col("lowlit_member").fill_null(False)
    return q.with_columns(
        pl.col("s2").alias("stage 2"), (hit & (place == 1)).cast(pl.Float64).alias("top-1 only"),
        pl.when(hit & (place > 25) & (place <= 50)).then(1.0 / (place - 25)).otherwise(0.0).alias("ranks 26-50"),
        (pl.col("s2") * library).alias("rows_library"), (pl.col("s2") * (hit & ~pubchem)).alias("rows_not_pubchem"), (pl.col("s2") * lowlit).alias("rows_lowlit_np"),
        kind=pl.when(pl.col("natural").fill_null(False)).then(pl.lit("np")).otherwise(pl.lit("other")), klass=pl.col("cls").str.slice(1).cast(pl.Int64),
    ).with_columns(cell=cell_of(pl.col("kind"), pl.col("klass"), pl.col("lit_bin")))


def panel_units() -> pl.DataFrame:
    b = fame.labelled(evaluate.labelled(evaluate.bags())).filter(pl.col("population").ne_missing(panel.PAIRED_OTHER))
    one = b.select("bag", "cluster", "kind", "lit_bin", "domain", klass=pl.col("class").cast(pl.Int64), arm=pl.lit("class"))
    two = b.filter(pl.col("cell3") == "class1|np").select("bag", "cluster", "kind", "lit_bin", "domain", klass=pl.lit(2, pl.Int64), arm=pl.lit("all"))
    out = []
    for arm, frame in (("class", one), ("all", two)):
        for name in PROBES:
            frame = frame.join(pl.read_parquet(evaluate.RR / f"{name}__{arm}.parquet", columns=["bag", "rr"]).rename({"rr": name}), on="bag")
        out.append(frame)
    return pl.concat(out).with_columns(cell=cell_of(pl.col("kind"), pl.col("klass"), pl.col("lit_bin")))


def fill_order(counts: np.ndarray) -> np.ndarray:
    source = np.arange(CELLS)
    for i in range(CELLS):
        if counts[i] >= MIN_UNITS:
            continue
        other = i + 1 if i == 20 else i - 1 if i == 21 else (i + 10) % 20
        if i < 20:
            base, b = i - i % 5, i % 5
            near = [base + x for d in range(1, 5) for x in (b - d, b + d) if 0 <= x < 5 and counts[base + x] >= MIN_UNITS]
            if near:
                source[i] = near[0]
                continue
        source[i] = other
    for i in range(CELLS):
        if counts[source[i]] < MIN_UNITS and source[source[i]] != source[i]:
            source[i] = source[source[i]]
    return source


def cell_values(cell: np.ndarray, values: np.ndarray, weight: np.ndarray, source: np.ndarray) -> np.ndarray:
    den = np.bincount(cell, weight, CELLS)
    num = np.stack([np.bincount(cell, weight * v, CELLS) for v in values])
    return (num[:, source] / np.maximum(den[source], 1e-12)) * (den[source] > 0)


class Model:

    def __init__(self, shared: bool):
        self.groups = 2 if shared else 4
        self.shared = shared
        self.size = 6 + 2 * self.groups
        self.bounds = [(0.0, 1.0)] * 6 + [MEAN] * self.groups + [tuple(np.log(SPREAD))] * self.groups
        self._eq_jac_x = np.zeros(self.size, dtype=np.float64)
        self._eq_jac_x[:6] = 1.0
        self._eq_jac_z = np.zeros(self.size + 1, dtype=np.float64)
        self._eq_jac_z[:6] = 1.0
        self._obj_jac_z = np.zeros(self.size + 1, dtype=np.float64)
        self._obj_jac_z[-1] = 1.0

    def weights_and_jac(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.zeros(CELLS, dtype=np.float64)
        jac = np.zeros((CELLS, self.size), dtype=np.float64)
        g_off = 6
        s_off = 6 + self.groups
        for k in range(2):
            for c in range(2):
                g = c if self.shared else k * 2 + c
                mu = x[g_off + g]
                inv_sig = math.exp(-x[s_off + g])
                t = (INTERIOR_EDGES - mu) * inv_sig
                cdf = ndtr(t)
                pdf = np.exp(-0.5 * t * t) * INV_SQRT_2PI
                p0 = cdf[0]
                p1 = cdf[1] - cdf[0]
                p2 = cdf[2] - cdf[1]
                p3 = cdf[3] - cdf[2]
                p4 = 1.0 - cdf[3]
                p = np.array((p0, p1, p2, p3, p4), dtype=np.float64)
                s = x[k * 3 + c]
                sl = slice(k * 10 + c * 5, k * 10 + c * 5 + 5)
                w[sl] = s * p
                jac[sl, k * 3 + c] = p
                df_mu = -pdf * inv_sig
                df_ls = -t * pdf
                jac[sl, g_off + g] += s * np.array((df_mu[0], df_mu[1] - df_mu[0], df_mu[2] - df_mu[1], df_mu[3] - df_mu[2], -df_mu[3]), dtype=np.float64)
                jac[sl, s_off + g] += s * np.array((df_ls[0], df_ls[1] - df_ls[0], df_ls[2] - df_ls[1], df_ls[3] - df_ls[2], -df_ls[3]), dtype=np.float64)
        w[20], w[21] = x[2], x[5]
        jac[20, 2] = 1.0
        jac[21, 5] = 1.0
        return w, jac

    def weights(self, x: np.ndarray) -> np.ndarray:
        w = np.zeros(CELLS, dtype=np.float64)
        g_off = 6
        s_off = 6 + self.groups
        for k in range(2):
            for c in range(2):
                g = c if self.shared else k * 2 + c
                t = (INTERIOR_EDGES - x[g_off + g]) * math.exp(-x[s_off + g])
                cdf = ndtr(t)
                sl = slice(k * 10 + c * 5, k * 10 + c * 5 + 5)
                w[sl] = x[k * 3 + c] * np.array((cdf[0], cdf[1] - cdf[0], cdf[2] - cdf[1], cdf[3] - cdf[2], 1.0 - cdf[3]), dtype=np.float64)
        w[20], w[21] = x[2], x[5]
        return w

    def start(self, rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([rng.dirichlet(np.full(6, 0.6)), rng.uniform(*MEAN, self.groups), rng.uniform(*np.log(SPREAD), self.groups)])

    def residual(self, x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ self.weights(x) - b

    def best(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator, starts: int) -> tuple[float, list[np.ndarray]]:
        found, least = [], np.inf
        bounds = [*self.bounds, (0.0, 1.0)]
        m = len(b)
        ones = np.ones((m, 1), dtype=np.float64)
        cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

        def eval_x(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            key = x.tobytes()
            hit = cache.get(key)
            if hit is None:
                if len(cache) > 8:
                    cache.clear()
                hit = self.weights_and_jac(x)
                cache[key] = hit
            return hit

        def ineq_fun(z: np.ndarray) -> np.ndarray:
            w, _ = eval_x(z[:-1])
            r = a @ w - b
            return np.concatenate((z[-1] - r, z[-1] + r))

        def ineq_jac(z: np.ndarray) -> np.ndarray:
            _, j = eval_x(z[:-1])
            aj = a @ j
            return np.vstack((np.hstack((-aj, ones)), np.hstack((aj, ones))))

        cons = [
            {"type": "eq", "fun": lambda z: float(z[:6].sum() - 1.0), "jac": lambda _: self._eq_jac_z},
            {"type": "ineq", "fun": ineq_fun, "jac": ineq_jac},
        ]
        for _ in range(starts):
            x0 = self.start(rng)
            z0 = np.r_[x0, np.abs(self.residual(x0, a, b)).max()]
            got = minimize(lambda z: float(z[-1]), z0, jac=lambda _: self._obj_jac_z, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
            x = got.x[:-1]
            if abs(x[:6].sum() - 1) < 1e-6:
                r = float(np.abs(self.residual(x, a, b)).max())
                found.append((r, x))
                least = min(least, r)
        return least, [x for r, x in found if r <= least + SLACK]

    def extreme(self, c: np.ndarray, a: np.ndarray, b: np.ndarray, limit: float, seeds: list[np.ndarray], sign: float) -> float:
        cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

        def eval_x(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            key = x.tobytes()
            hit = cache.get(key)
            if hit is None:
                if len(cache) > 8:
                    cache.clear()
                hit = self.weights_and_jac(x)
                cache[key] = hit
            return hit

        def obj_fun(x: np.ndarray) -> float:
            w, _ = eval_x(x)
            return sign * float(c @ w)

        def obj_jac(x: np.ndarray) -> np.ndarray:
            _, j = eval_x(x)
            return sign * (c @ j)

        def ineq_fun(x: np.ndarray) -> np.ndarray:
            w, _ = eval_x(x)
            r = a @ w - b
            return np.concatenate((limit - r, limit + r))

        def ineq_jac(x: np.ndarray) -> np.ndarray:
            _, j = eval_x(x)
            aj = a @ j
            return np.vstack((-aj, aj))

        cons = [
            {"type": "eq", "fun": lambda x: float(x[:6].sum() - 1.0), "jac": lambda _: self._eq_jac_x},
            {"type": "ineq", "fun": ineq_fun, "jac": ineq_jac},
        ]
        out = []
        for x0 in seeds:
            out.append(sign * float(c @ self.weights(x0)))
            got = minimize(obj_fun, x0, jac=obj_jac, method="SLSQP", bounds=self.bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
            if abs(got.x[:6].sum() - 1) < 1e-6 and np.abs(self.residual(got.x, a, b)).max() <= limit + 1e-6:
                out.append(sign * float(c @ self.weights(got.x)))
        return sign * min(out)


def structure() -> dict[str, np.ndarray]:
    out = {}
    for i, name in enumerate(("np class 1", "np class 2", "np class 3", "other class 1", "other class 2", "other class 3")):
        c = np.zeros(CELLS)
        k, cl = i // 3, i % 3
        if cl == 2:
            c[20 + k] = 1
        else:
            c[k * 10 + cl * 5: k * 10 + cl * 5 + 5] = 1
        out[f"share {name}"] = c
    for cl in range(3):
        out[f"share class {cl + 1}"] = out[f"share np class {cl + 1}"] + out[f"share other class {cl + 1}"]
    out["share np"] = sum(out[f"share np class {c}"] for c in (1, 2, 3))
    for b, name in enumerate(BIN_NAMES):
        c = np.zeros(CELLS)
        c[[b, 5 + b, 10 + b, 15 + b]] = 1
        out[f"share literature {name} (classes 1-2)"] = c
    low = out["share literature <=0 (classes 1-2)"] + out["share literature 1-10 (classes 1-2)"]
    out["share literature <=10 or no database row"] = low + out["share class 3"]
    out["share np literature <=10 with database row"] = low * (np.arange(CELLS) < 10)
    return out


def solve(model: Model, a: np.ndarray, b: np.ndarray, targets: dict[str, np.ndarray], rng: np.random.Generator, starts: int, seeds: int) -> dict:
    least, found = model.best(a, b, rng, starts)
    limit = least + SLACK
    order = rng.permutation(len(found))[:seeds]
    pool = [found[i] for i in order]
    point = min(found, key=lambda x: np.abs(model.residual(x, a, b)).max())
    out = {"least_residual": least, "admissible_starts": len(found), "point_residuals": model.residual(point, a, b).tolist(), "point_weights": model.weights(point).tolist(), "ranges": {}}
    for name, c in targets.items():
        lo, hi = model.extreme(c, a, b, limit, pool, 1.0), model.extreme(c, a, b, limit, pool, -1.0)
        out["ranges"][name] = [lo, hi, float(c @ model.weights(point))]
    return out


def _bootstrap_worker(task: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int, int, int]) -> tuple[float, dict[str, list[float]]]:
    da, b, tdict, starts, seeds, seed_i = task
    got = solve(Model(False), da, b, tdict, np.random.default_rng(seed_i), starts, seeds)
    return got["least_residual"], {n: v[:2] for n, v in got["ranges"].items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=60)
    parser.add_argument("--starts", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_THREADS", "4")))
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    if not (RUN / "eval_units.parquet").exists():
        eval_units().write_parquet(RUN / "eval_units.parquet")
    if not (RUN / "panel_units.parquet").exists():
        panel_units().write_parquet(RUN / "panel_units.parquet")
    ev, pn = pl.read_parquet(RUN / "eval_units.parquet"), pl.read_parquet(RUN / "panel_units.parquet")
    names = list(BOARD)
    b = np.array(list(PROBES.values()))
    sets = {"panel": (pn["cell"].to_numpy(), np.stack([pn[s].to_numpy() for s in PROBES]), pn["cluster"].to_numpy()),
            "eval": (ev["cell"].to_numpy(), np.stack([ev[s].to_numpy() for s in names]), ev["cluster"].to_numpy())}
    low = ev.filter((pl.col("klass") < 3) | pl.col("lit_bin").is_in(["not in catalogue", "0", "1-10"]))
    sets["eval class 3 at literature <= 10"] = (low["cell"].to_numpy(), np.stack([low[s].to_numpy() for s in names]), low["cluster"].to_numpy())
    counts = {k: np.bincount(v[0], minlength=CELLS) for k, v in sets.items()}
    source = {k: fill_order(c) for k, c in counts.items()}

    def tables(weight: dict[str, np.ndarray] | None, which: str = "eval") -> tuple[np.ndarray, np.ndarray]:
        w = {k: np.ones(len(v[0])) if weight is None else weight[k] for k, v in sets.items()}
        return cell_values(sets["panel"][0], sets["panel"][1], w["panel"], source["panel"]), cell_values(sets[which][0], sets[which][1], w[which], source[which])

    a, p = tables(None)
    extra = structure()
    targets = {n: p[i] for i, n in enumerate(names)} | extra
    report: dict = {"cells": [{"cell": cell_name(i), "panel_units": int(counts["panel"][i]), "panel_from": cell_name(int(source["panel"][i])), "eval_units": int(counts["eval"][i]),
                               "eval_from": cell_name(int(source["eval"][i]))} | {s: float(a[j, i]) for j, s in enumerate(PROBES)} | {n: float(p[j, i]) for j, n in enumerate(names)}
                              for i in range(CELLS)], "board": BOARD, "probes": PROBES, "fits": {}}
    report["fits"]["literature per kind and class"] = solve(Model(False), a, b, targets, rng, args.starts, args.seeds)
    report["fits"]["literature per class"] = solve(Model(True), a, b, targets, rng, args.starts, args.seeds)
    _, p_low = tables(None, "eval class 3 at literature <= 10")
    report["fits"]["class 3 ranking from literature <= 10"] = solve(Model(False), a, b, {n: p_low[i] for i, n in enumerate(names)} | extra, rng, args.starts, args.seeds)
    draws = {n: [] for n in targets}
    least = []
    boot_starts = max(10, args.starts // 2)
    boot_seeds = max(3, args.seeds // 2)
    cluster_inv = {k: np.unique(v[2], return_inverse=True) for k, v in sets.items()}
    tasks = []
    for _ in range(args.draws):
        weight = {k: np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv].astype(np.float64) for k, (ids, inv) in cluster_inv.items()}
        da, dp = tables(weight)
        tasks.append((da, b, {n: dp[j] for j, n in enumerate(names)} | extra, boot_starts, boot_seeds, int(rng.integers(0, 1 << 31))))
    n_workers = max(1, min(args.workers, len(tasks)))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            got_all = list(pool.map(_bootstrap_worker, tasks))
    else:
        got_all = [_bootstrap_worker(t) for t in tasks]
    for lr, rdict in got_all:
        least.append(lr)
        for n, rng_pair in rdict.items():
            draws[n].append(rng_pair)
    report["bootstrap"] = {"draws": args.draws, "least_residual": [float(np.quantile(least, q)) for q in (0.025, 0.5, 0.975)],
                           "ranges": {n: [float(np.quantile(np.array(v)[:, 0], 0.025)), float(np.quantile(np.array(v)[:, 1], 0.975))] for n, v in draws.items()}}
    (RUN / "fame_cells.json").write_text(json.dumps(report, indent=1))
    for c in report["cells"]:
        print(f"cell {c['cell']:<24} panel {c['panel_units']:>4} eval {c['eval_units']:>4} | " + " ".join(f"{s} {c[s]:.3f}" for s in PROBES) + " | " + " ".join(f"{n} {c[n]:.3f}" for n in names)
              + ("" if c["panel_from"] == c["cell"] else f" | panel from {c['panel_from']}") + ("" if c["eval_from"] == c["cell"] else f" | eval from {c['eval_from']}"))
    for title, fit in report["fits"].items():
        print(f"== {title}: least max residual {fit['least_residual']:.4f}, residuals {[round(r, 4) for r in fit['point_residuals']]}, admissible starts {fit['admissible_starts']}")
        for n, (lo, hi, point) in fit["ranges"].items():
            board = BOARD.get(n)
            outer = report["bootstrap"]["ranges"][n] if title == "literature per kind and class" else None
            print(f"{title} | {n} | range [{lo:.3f},{hi:.3f}] width {hi - lo:.3f} point {point:.3f}" + (f" | board {board:.3f} inside {lo <= board <= hi}" if board is not None else "")
                  + (f" | with sampling [{outer[0]:.3f},{outer[1]:.3f}]" if outer else ""))
    print("bootstrap least residual", [round(x, 4) for x in report["bootstrap"]["least_residual"]])


if __name__ == "__main__":
    main()
