from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.metric import expected_rr, place_expr
from casmi.studies.poe import QUERIES, ROOT, SHORT

OUT = ROOT / "data/tmp/fgate_20261109/a3"
PROFILE = ROOT / "data/tmp/refactor_20261106/fwd_gate_profile_raw.parquet"
SAMPLE = ROOT / "data/tmp/fgate_20261109/dev/sample.parquet"
MANIFEST = ROOT / "data/tmp/fgate_20261109/dev/protocol.json"
SPREAD_TOLERANCE = 1e-4
EPS = np.array([0.02, 0.08, 0.25, 0.50, 0.80])
DELTAS = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
CELLS = [(pool, cls) for pool in ("np", "pub", "e180") for cls in ("C1", "C2", "C3")]


def rows() -> pl.DataFrame:
    short = pl.read_parquet(SHORT, columns=["qid", "ik14", "smiles", "formula", "is_true"])
    return short.filter(pl.col("is_true").any().over("qid", "formula"))


def partition(table: pl.DataFrame, parts: int) -> np.ndarray:
    from casmi.queries import read_queries

    ns = read_queries(ROOT / "data/splits/queries.parquet").select("qid", pl.col("spectra").list.len().alias("ns"))
    load = table.join(ns, on="qid", how="left").group_by("qid", maintain_order=True).agg(pl.col("ns").sum())
    cut = np.cumsum(load["ns"].to_numpy()) / load["ns"].sum()
    part = dict(zip(load["qid"].to_list(), np.minimum((cut * parts - 1e-9).astype(int), parts - 1).tolist(), strict=True))
    return table["qid"].replace_strict(part).to_numpy()


def export(args) -> None:
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    use_expandable_segments()
    start = time.monotonic()
    table = rows()
    part = table.filter(pl.Series(partition(table, args.parts) == args.part))
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    spectra = {int(q): [int(s) for s in sp] for q, sp in queries.select("qid", "spectra").iter_rows()}
    used = {q: spectra[q] for q in part["qid"].unique().to_list()}
    forward_scores_with_peaks(args.ckpt, part.select("qid", "ik14", "smiles"), used,
                              SpectrumStore(ROOT / "data/corpus/spectra_store"), args.workers,
                              peaks=args.out / f"part{args.part}")
    print(json.dumps({"part": args.part, "rows": part.height, "queries": len(used),
                      "seconds": time.monotonic() - start}), flush=True)


@njit(parallel=True, cache=True)
def gated(dens, noise, w, poff, qoff, npk, deltas, eps):
    out = np.full((len(poff), len(deltas) + len(eps)), np.nan)
    for i in prange(len(poff)):
        if npk[i] == 0:
            continue
        acc = np.zeros(len(deltas) + len(eps))
        for p in range(npk[i]):
            d, t, wp = dens[poff[i] + p], noise[poff[i] + p], w[qoff[i] + p]
            for k in range(len(deltas)):
                u = t + deltas[k]
                log_noise = -np.logaddexp(0.0, -u)
                log_item = -np.logaddexp(0.0, u)
                acc[k] += wp * np.logaddexp(log_noise, log_item + d)
            for e in range(len(eps)):
                acc[len(deltas) + e] += wp * np.logaddexp(np.log(eps[e]), np.log1p(-eps[e]) + d)
        out[i] = acc
    return out


@njit(parallel=True, cache=True)
def noise_spread(noise, poff, qoff, npk, n_query_peaks):
    first = np.full(n_query_peaks, np.nan)
    for i in range(len(poff)):
        for p in range(npk[i]):
            if np.isnan(first[qoff[i] + p]):
                first[qoff[i] + p] = noise[poff[i] + p]
    worst = np.zeros(len(poff))
    for i in prange(len(poff)):
        for p in range(npk[i]):
            worst[i] = max(worst[i], abs(noise[poff[i] + p] - first[qoff[i] + p]))
    return worst.max() if len(worst) else 0.0


def part_scores(path: Path) -> tuple[pl.DataFrame, float]:
    scores = pl.read_parquet(path / "scores.parquet")
    cands = pl.read_parquet(path / "cands.parquet")
    queries = pl.read_parquet(path / "queries.parquet")
    t = scores.join(cands, on=["qid", "ik14"], maintain_order="left").join(
        queries.select("qid", pl.col("peak_off").alias("qoff"), pl.col("n_peaks").alias("qn")), on="qid",
        maintain_order="left")
    dens = np.load(path / "dens.npy").astype(np.float64)
    noise = np.load(path / "noise.npy").astype(np.float64)
    w = np.load(path / "w.npy")
    poff, qoff = t["peak_off"].fill_null(0).to_numpy(), t["qoff"].to_numpy()
    npk = t["n_peaks"].fill_null(0).to_numpy()
    values = gated(dens, noise, w, poff, qoff, npk, DELTAS, EPS)
    names = [f"fg_ll_d{d:+.0f}" for d in DELTAS] + [f"fg_gf_{int(round(100 * e)):02d}" for e in EPS]
    out = t.select("qid", "ik14", pl.col("fwd_ll").alias("fg_ll")).with_columns(
        pl.Series(n, values[:, j]) for j, n in enumerate(names))
    return out, float(noise_spread(noise, poff, qoff, npk, len(w)))


def selected_queries() -> set[int]:
    ids = set(pl.read_parquet(SAMPLE)["qid"].to_list()) if SAMPLE.exists() else set()
    if MANIFEST.exists():
        ids |= set(json.loads(MANIFEST.read_text())["dev_ids"])
    return ids


def macros(out: dict, suffix: str = "") -> dict:
    def mean(pools):
        return {"rr25": float(np.mean([out[f"{p}/{k}{suffix}"]["rr25"] for p in pools for k in ("C2", "C3")]))}
    return {f"headline np/pub C2/C3 macro{suffix}": mean(("np", "pub")), f"e180 C2/C3 macro{suffix}": mean(("e180",))}


def standalone(t: pl.DataFrame, scores: list[str], meta: pl.DataFrame, selected: set[int]) -> dict:
    g = ["qid", "formula"]
    present = t.filter(pl.col("is_true").any().over(g))
    result = {}
    for c in scores:
        raw = pl.col(c).cast(pl.Float64).fill_nan(None)
        x = (raw - raw.mean().over("qid")).fill_null(0.0)
        best = x.filter(pl.col("is_true")).max()
        above, level = place_expr(x, best, truth_scale(raw))
        r = present.group_by(g).agg(better=(above & ~pl.col("is_true")).sum(), tied=(level & ~pl.col("is_true")).sum())
        better, tied = r["better"].to_numpy(), r["tied"].to_numpy()
        r = r.with_columns(pl.Series("rr", expected_rr(better, tied)),
                           pl.Series("top1", np.where(better == 0, 1 / (tied + 1), 0.0)))
        r = r.group_by("qid").agg(pl.col("rr").max(), pl.col("top1").max()).join(meta, on="qid")
        unseen = r.filter(~pl.col("qid").is_in(list(selected)))
        cells = {"all": r, "all unselected": unseen}
        for suffix, frame in (("", r), (" unselected", unseen)):
            cells |= {f"{p}/{k}{suffix}": frame.filter((pl.col("pool") == p) & (pl.col("cls") == k)) for p, k in CELLS}
        out = {name: {"n": cell.height, "rr25": cell["rr"].mean(), "top1": cell["top1"].mean()}
               for name, cell in cells.items()}
        result[c] = out | macros(out) | macros(out, " unselected")
    return result


def paired_cells(t: pl.DataFrame, arm: str, ref: str, meta: pl.DataFrame, selected: set[int], rng) -> dict:
    d = per_query(t, arm).join(per_query(t, ref), on="qid", suffix="_ref").join(meta, on="qid")
    c23 = pl.col("cls").is_in(["C2", "C3"])
    cells = {"all": pl.lit(True), "np/pub C2/C3": pl.col("pool").is_in(["np", "pub"]) & c23,
             "e180 C2/C3": (pl.col("pool") == "e180") & c23}
    cells |= {f"{p}/{k}": (pl.col("pool") == p) & (pl.col("cls") == k) for p in ("np", "pub", "e180") for k in ("C2", "C3")}
    unseen = ~pl.col("qid").is_in(list(selected))
    out = {}
    for name, where in cells.items():
        for suffix, mask in (("", where), (" unselected", where & unseen)):
            diff = d.filter(mask).select(pl.col("rr") - pl.col("rr_ref")).to_series().to_numpy()
            boot = diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1)
            out[name + suffix] = [round(float(diff.mean()), 4), *np.round(np.quantile(boot, [.05, .95]), 4).tolist(),
                                  len(diff)]
    return out


def truth_scale(raw: pl.Expr) -> pl.Expr:
    return raw.filter(pl.col("is_true")).max().fill_null(raw.mean())


def per_query(t: pl.DataFrame, c: str) -> pl.DataFrame:
    g = ["qid", "formula"]
    raw = pl.col(c).cast(pl.Float64).fill_nan(None)
    x = (raw - raw.mean().over("qid")).fill_null(0.0)
    best = x.filter(pl.col("is_true")).max()
    above, level = place_expr(x, best, truth_scale(raw))
    r = t.filter(pl.col("is_true").any().over(g)).group_by(g).agg(
        better=(above & ~pl.col("is_true")).sum(), tied=(level & ~pl.col("is_true")).sum())
    r = r.with_columns(pl.Series("rr", expected_rr(r["better"].to_numpy(), r["tied"].to_numpy())))
    return r.group_by("qid").agg(pl.col("rr").max()).sort("qid")


def report(args) -> None:
    start = time.monotonic()
    table = rows().drop("smiles")
    parts, spreads = [], []
    for i in range(args.parts):
        s, spread = part_scores(args.out / f"part{i}")
        parts.append(s)
        spreads.append(spread)
    if max(spreads) > SPREAD_TOLERANCE:
        raise ValueError(f"a query peak's noise logit differs across candidates by {max(spreads):.2e}")
    new = pl.concat(parts)
    base = pl.read_parquet(PROFILE).select("qid", "ik14", *[f"gf_ll_{e}" for e in ("25", "80")])
    v2 = pl.read_parquet(SHORT, columns=["qid", "ik14", "fwd_ll"])
    t = table.join(v2, on=["qid", "ik14"], how="left", maintain_order="left").join(
        base, on=["qid", "ik14"], how="left", maintain_order="left").join(
        new, on=["qid", "ik14"], how="left", maintain_order="left")
    if t.height != table.height or t.filter(pl.col("is_true"))["fg_ll"].null_count():
        raise ValueError("scores do not cover the frozen rows, or a truth is unsupported")
    support = {c: t.height - t[c].null_count() for c in ("fwd_ll", "gf_ll_80", "fg_ll")}
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    selected = selected_queries()
    scores = ["fwd_ll", "gf_ll_25", "gf_ll_80", "fg_ll", *[c for c in new.columns if c.startswith("fg_") and c != "fg_ll"]]
    result = standalone(t, scores, meta, selected)
    resid = t.select(pl.col("fg_ll") - pl.col("fg_ll_d+0")).to_series()
    centred = t.with_columns(resid.alias("r")).select((pl.col("r") - pl.col("r").mean().over("qid")).abs().max()).item()
    paired = {}
    rng = np.random.default_rng(0)
    for arm in ("fg_ll", *[c for c in scores if c.startswith("fg_ll_d")]):
        for ref in ("fwd_ll", "gf_ll_80"):
            paired[f"{arm} - {ref}"] = paired_cells(t, arm, ref, meta, selected, rng)
    summary = {"rows": t.height, "queries": t["qid"].n_unique(), "supported_rows": support, "noise_logit_max_spread_across_candidates": max(spreads),
               "ll_reconstruction_max_centred_abs": centred, "standalone": result, "paired_90pct": paired,
               "deltas": DELTAS.tolist(), "eps": EPS.tolist(), "seconds": time.monotonic() - start}
    (args.out / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--part", type=int, required=True)
    e.add_argument("--parts", type=int, default=4)
    e.add_argument("--workers", type=int, default=14)
    e.add_argument("--out", type=Path, default=OUT)
    r = sub.add_parser("report")
    r.add_argument("--parts", type=int, default=4)
    r.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    (export if args.cmd == "export" else report)(args)


if __name__ == "__main__":
    main()
