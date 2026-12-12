"""Which hidden-test compositions are consistent with every leaderboard score, and what do they predict?

The headline (`casmi.eval.report`) fixes the test composition by hand: class mix 0.16 / 0.45 / 0.39 (a forum
estimate), C2 obscurity 1 (chosen so the prior-only probe matches its LB score), and a non-NP share 0.22
(chosen so the NP-first probe matches). Each knob was fitted to one probe, so nothing is left to validate
it, and the pipeline submissions still land far below it (0.325 against about 0.40). Here the composition
is a free mixture of eval sub-populations, scored against all LB results jointly:

  C1      C1 queries (np and pub, pool-balanced)
  C1n     the same with truths cleared of COCONUT/LOTUS membership (`*_clr`: popular non-members)
  C2      C2 queries, importance-weighted at obscurity a (`casmi.eval.report.query_weights`)
  C2n     the same, cleared
  U       e180 C2 queries: unpopular synthetic non-members measured on the test instrument
  C3      np and pub C3 queries at obscurity a (generation-reachable, eval novelty)
  Z       nothing any system finds (novel beyond generation, or outside every database)

For each composition (a grid over the simplex) and a, the predicted public-LB vector is the mixture mean
of per-query reciprocal ranks (`casmi.studies.query_rr`, expected over tie breaks), and its sampling
covariance is the mixture covariance over `--n-public` molecules. The likelihood of the observed LB
vector is Gaussian with that covariance plus `--model-sd` of per-system model error (the eval's queries
are only stand-ins for the test's). With a flat prior over the grid, the posterior gives each
composition's weight, and with it the predicted score of every system, LB-scored or pending.

What the outputs are: a system's predicted score is the posterior of its mixture mean (composition
uncertainty only; sampling and model error shape the posterior but are not added back), and `--boot`'s
paired difference adds eval-query resampling under that posterior. Neither includes the per-system model
error the likelihood assumes, so P > 0 is not the probability of beating the reference on the test; a
related pair shares part of that error, an unrelated one does not (ABLATIONS, October24 (b)). `--json`
carries a receipt (`casmi.receipt`) of every input, setting and module the result depends on.

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.lb_calibration --rr query_rr.parquet \
        --extra e7_clr.parquet v2base_clr.parquet --lb prior=0.119 np_prior=0.169 e7=0.325 v2base=0.318
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import query_weights
from casmi.queries import read_queries
from casmi.receipt import receipt, write

ROOT = Path(__file__).resolve().parents[4]
COMPONENTS = ("C1", "C1n", "C2", "C2n", "U", "C3", "Z")
OBSCURITY = (0.0, 0.25, 0.5, 0.75, 1.0)


def load(rr: Path, extra: list[Path], alias: list[str]) -> pl.DataFrame:
    """The per-query table plus columns of `extra` tables (only those it lacks; extra tables cover a subset
    of queries), and `new=old` column aliases (e.g. a ranker whose cleared scores another table holds)."""
    df = pl.read_parquet(rr)
    for e in extra:
        x = pl.read_parquet(e)
        new = [c for c in x.columns if c not in df.columns]
        df = df.join(x.select("qid", *new).with_columns(pl.col("qid").cast(df.schema["qid"])), on="qid", how="left")
    for a in alias:
        new, old = a.split("=")
        df = df.with_columns(pl.col(old).alias(new))
    return df


def component_values(df: pl.DataFrame, queries: pl.DataFrame, systems: list[str], a: float,
                     c1_pools: tuple[str, ...] = ("np", "pub")) -> list[tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Per component (None for Z): row indices into `df`, normalised weights (Q,) and reciprocal ranks (Q, S).
    `c1_pools` restricts the C1 components (`np` alone: test-instrument queries against other libraries)."""
    w = query_weights(queries, df.select("qid", "truth_pop"), a, pools={"np": 0.5, "pub": 0.5})
    d = df.with_row_index("row").join(w, on="qid", how="left")
    clr = {s: (f"{s}_clr" if f"{s}_clr" in d.columns else s) for s in systems}
    for s, c in clr.items():  # queries that clearing does not change carry no _clr value
        d = d.with_columns(pl.col(c).fill_null(pl.col(s)))
    hp = pl.col("pool").is_in(["np", "pub"])
    c1 = pl.col("pool").is_in(list(c1_pools)) & (pl.col("cls") == "C1")
    sel = {
        "C1": (c1, systems),
        "C1n": (c1, [clr[s] for s in systems]),
        "C2": (hp & (pl.col("cls") == "C2"), systems),
        "C2n": (hp & (pl.col("cls") == "C2"), [clr[s] for s in systems]),
        "U": ((pl.col("pool") == "e180") & (pl.col("cls") == "C2"), systems),
        "C3": (hp & (pl.col("cls") == "C3"), systems),
    }
    out = []
    for comp in COMPONENTS:
        if comp == "Z":
            out.append(None)
            continue
        cond, cols = sel[comp]
        sub = d.filter(cond)
        wk = sub["w"].fill_null(1.0).to_numpy() if comp != "U" else np.ones(len(sub))
        out.append((sub["row"].to_numpy(), wk / wk.sum(), sub.select(cols).to_numpy()))
    return out


def component_moments(values: list, n_s: int) -> tuple[np.ndarray, np.ndarray]:
    """Per component: weighted mean (C, S) and second moment (C, S, S) of the systems' reciprocal ranks."""
    mean = np.zeros((len(COMPONENTS), n_s))
    second = np.zeros((len(COMPONENTS), n_s, n_s))
    for k, v in enumerate(values):
        if v is not None:
            _, wk, x = v
            mean[k] = wk @ x
            second[k] = np.einsum("q,qs,qt->st", wk, x, x)
    return mean, second


def boot_means(values: list, counts: np.ndarray, n_s: int) -> np.ndarray:
    """Component means (B, C, S) under bootstrap query multiplicities `counts` (B, rows of `df`)."""
    out = np.zeros((len(counts), len(COMPONENTS), n_s))
    for k, v in enumerate(values):
        if v is not None:
            rows, wk, x = v
            cw = counts[:, rows] * wk
            out[:, k] = (cw @ x) / cw.sum(1, keepdims=True)
    return out


def simplex(n: int, step: float) -> np.ndarray:
    m = round(1 / step)
    pts = [c for c in itertools.product(range(m + 1), repeat=n - 1) if sum(c) <= m]
    return np.array([[*c, m - sum(c)] for c in pts], np.float64) / m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rr", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more per-query tables (rescore_non_np)")
    ap.add_argument("--alias", nargs="*", default=["e7fix_k_clr=k_np0_clr"])
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--lb", nargs="+", required=True, help="system=score for each LB-scored system")
    ap.add_argument("--predict", nargs="*", default=["np_last", "e7fix_k", "k_np22"])
    ap.add_argument("--n-public", type=int, default=133)
    ap.add_argument("--model-sd", type=float, default=0.02)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--c1-pools", nargs="+", default=["np", "pub"])
    ap.add_argument("--fix", nargs="*", default=[], help="component=share constraints, e.g. C1=0.16")
    ap.add_argument("--reference", default="e7",
                    help="paired differences of every system to this one (ablations: the baseline)")
    ap.add_argument("--boot", type=int, default=0,
                    help="also give the paired differences with eval-query sampling noise: this many draws, each a "
                         "query resample within (pool, class) cells and a composition from the posterior")
    ap.add_argument("--json", type=Path, default=None,
                    help="write the --boot paired differences unrounded (system: mean, q05, q50, q95, p_gt0), for "
                         "gates that compare them with thresholds")
    args = ap.parse_args()
    if args.json is not None and not args.boot:
        ap.error("--json needs --boot")

    lb = {k: float(v) for k, v in (s.split("=") for s in args.lb)}
    obs_sys = list(lb)
    systems = obs_sys + [s for s in args.predict if s not in lb]
    df = load(args.rr, args.extra, args.alias)
    queries = read_queries(args.queries)
    grid = simplex(len(COMPONENTS), args.step)
    for f in args.fix:
        c, v = f.split("=")
        grid = grid[np.isclose(grid[:, COMPONENTS.index(c)], float(v))]
    y = np.array([lb[s] for s in obs_sys])
    o = len(obs_sys)
    rows, logl, preds, values_at = [], [], [], {}
    for a in OBSCURITY:
        values = values_at[a] = component_values(df, queries, systems, a, tuple(args.c1_pools))
        mean, second = component_moments(values, len(systems))
        mu = grid @ mean                                   # (G, S)
        cov = np.einsum("gk,kst->gst", grid, second) - np.einsum("gs,gt->gst", mu, mu)
        cov = cov[:, :o, :o] / args.n_public + args.model_sd ** 2 * np.eye(o)
        r = y - mu[:, :o]
        sign, logdet = np.linalg.slogdet(cov)
        maha = np.einsum("gs,gst,gt->g", r, np.linalg.inv(cov), r)
        logl.append(-0.5 * (maha + logdet))
        preds.append(mu)
        rows.append(np.c_[grid, np.full(len(grid), a), maha])
    logl, preds, rows = np.concatenate(logl), np.concatenate(preds), np.concatenate(rows)
    post = np.exp(logl - logl.max())
    post /= post.sum()

    def wq(x: np.ndarray, qs=(0.05, 0.5, 0.95)) -> list[float]:
        order = np.argsort(x)
        c = np.cumsum(post[order])
        return [float(x[order][np.searchsorted(c, q)]) for q in qs]

    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(400)
    print(f"{len(post)} compositions x obscurity; LB: {lb}; model sd {args.model_sd}, n_public {args.n_public}")
    print("\nposterior of the composition (mean, 5/50/95 %):")
    for k, comp in enumerate([*COMPONENTS, "obscurity"]):
        x = rows[:, k]
        print(f"  {comp:>9}: {post @ x:.3f}  " + " / ".join(f"{v:.2f}" for v in wq(x)))
    print("\npredicted public-LB score per system (posterior mean, 5/50/95 %), observed where scored:")
    for j, s in enumerate(systems):
        print(f"  {s:>10}: {post @ preds[:, j]:.3f}  " + " / ".join(f"{v:.3f}" for v in wq(preds[:, j]))
              + (f"   LB {lb[s]:.3f}" if s in lb else ""))
    ref = systems.index(args.reference)
    print(f"\npaired difference to {args.reference} (posterior mean, 5/50/95 %; composition uncertainty only):")
    for j, s in enumerate(systems):
        if j != ref:
            d = preds[:, j] - preds[:, ref]
            print(f"  {s:>10}: {post @ d:+.3f}  " + " / ".join(f"{v:+.3f}" for v in wq(d)))
    if args.boot:
        # Paired over queries and compositions: each draw resamples the eval queries within their (pool, class)
        # cells, so every system sees the same resample, and takes a composition from the posterior.
        rng = np.random.default_rng(0)
        cell = df.select(pl.concat_str("pool", "cls")).to_series().to_numpy()
        counts = np.zeros((args.boot, df.height))
        for c in np.unique(cell):
            ix = np.flatnonzero(cell == c)
            counts[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), args.boot)
        g = rng.choice(len(post), args.boot, p=post)
        a_idx = np.searchsorted(OBSCURITY, rows[g, len(COMPONENTS)])
        diffs = np.zeros((args.boot, len(systems)))
        for i, a in enumerate(OBSCURITY):
            b = np.flatnonzero(a_idx == i)
            if len(b):
                m = boot_means(values_at[a], counts[b], len(systems))
                diffs[b] = np.einsum("bk,bks->bs", rows[g[b], :len(COMPONENTS)], m - m[:, :, ref:ref + 1])
        summary = {s: {"mean": float(d.mean()), **dict(zip(("q05", "q50", "q95"), np.quantile(d, (0.05, 0.5, 0.95)).tolist(),
                                                              strict=True)), "p_gt0": float((d > 0).mean())}
                   for j, s in enumerate(systems) if j != ref for d in (diffs[:, j],)}
        print(f"\npaired difference to {args.reference} with query sampling noise ({args.boot} draws; mean, 5/50/95 %, P > 0):")
        for s, v in summary.items():
            print(f"  {s:>10}: {v['mean']:+.3f}  " + " / ".join(f"{v[q]:+.3f}" for q in ("q05", "q50", "q95"))
                  + f"   {v['p_gt0']:.2f}")
        if args.json is not None:
            made = receipt({"rr": args.rr, "extra": args.extra, "queries": args.queries},
                           {k: v for k, v in vars(args).items() if k not in ("rr", "extra", "queries", "json")})
            write(args.json, {"reference": args.reference, "boot": args.boot, "paired": summary, "receipt": made})
    best = np.argsort(-post)[:10]
    print("\nmost likely compositions:")
    print(pl.DataFrame(rows[best], schema=[*COMPONENTS, "obscurity", "maha"], orient="row").with_columns(
        pl.Series("post", post[best]), *[pl.Series(s, preds[best, j]) for j, s in enumerate(systems)]).with_columns(
        pl.all().round(3)))
    # The headline's own composition, for reference.
    for a in (1.0,):
        mean, _ = component_moments(values_at[a], len(systems))
        h = np.array([0.16 * 0.78, 0.16 * 0.22, 0.45 * 0.78, 0.45 * 0.22, 0, 0.39, 0])
        print("\nheadline composition (class mix 0.16/0.45/0.39, f 0.22, obscurity 1): "
              + ", ".join(f"{s} {v:.3f}" for s, v in zip(systems, h @ mean, strict=True)))


if __name__ == "__main__":
    main()
