"""Replay the prospectively registered family-held physics fusion on sealed score tapes."""

from __future__ import annotations

import argparse
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.compset_align.read import _rhos
from scripts.frontier_autopsy.ranking import Layout, _indices, values
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds
from scripts.four_engine_regime import fusion, inputs
from scripts.four_engine_regime.fusion import (
    ENGINES, REGIMES, SCALES, Slate, SwapGuard, fit, gates, grid_reads, physical_train_mask, rho_grid, row_scores,
    spread_floor,
)

ROOT = Path("data/tmp/codex_4eng_regime_20261126")
BASES = {
    "h1-k128": ("stage2_score",),
    "w1-disjoint": ("full", "full_2q", "noprov"),
    "np500-table": (),
}
ARMS = ("global", "gated")


class Shelf:
    """Use the archived Stage 2 candidate rows and modify only the native scored window."""

    def __init__(self, panel, slate: Slate):
        parent = slate.rows if panel.shelf is None else panel.shelf.sort("qid", "ik14")
        self.layout = slate.layout if panel.shelf is None else Layout.from_rows(parent, slate.queries)
        self.index = np.arange(len(parent)) if panel.shelf is None else _indices(parent, slate.rows)
        self.q = np.searchsorted(slate.queries["qid"].to_numpy(), parent["qid"].to_numpy())
        self.baselines, self.scales, self.rr = {}, {}, {}
        for name in BASES[panel.name]:
            raw = values(parent, name)
            good = np.isfinite(raw)
            ids = self.q[good]
            sizes = np.bincount(ids, minlength=len(slate.queries))
            sums = np.bincount(ids, weights=raw[good], minlength=len(slate.queries))
            centered = raw[good] - sums[ids] / sizes[ids]
            var = np.bincount(ids, weights=centered**2, minlength=len(slate.queries)) / np.maximum(1, sizes)
            self.baselines[name] = raw
            self.scales[name] = np.sqrt(var)
            self.rr[name] = self.layout.rr(raw)

    def evaluate(self, name: str, signal: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, float]:
        raw = self.baselines[name]
        step = self.scales[name][self.q[self.index]]
        use = np.flatnonzero(np.isfinite(signal) & np.isfinite(raw[self.index]) & (step > 0))
        delta = signal[use] * step[use]
        rows = self.index[use]
        reads = [self.rr[name]]
        for scale in SCALES[1:]:
            score = raw.copy()
            score[rows] += delta * scale
            reads.append(self.layout.rr(score))
        option = int(np.argmax([r[train].mean() for r in reads]))
        return reads[option], SCALES[option]


def sections(per: pl.DataFrame, cols: list[str], flags: np.ndarray) -> dict:
    groups = {"all": np.ones(len(per), dtype=bool)}
    groups |= {flag: flags[:, i] for i, flag in enumerate(REGIMES)}
    for label in ("pool", "cell"):
        if label in per.columns:
            groups |= {f"{label}/{v}": per[label].to_numpy() == v for v in per[label].drop_nulls().unique()}
    output = {}
    for tag, take in groups.items():
        if not take.any():
            continue
        subset = per.filter(pl.Series(take))
        mrr = subset.select(cols).mean().row(0, named=True)
        deltas = {"gated_vs_global": ("gated", "global")}
        for name in cols:
            if name.endswith("_plus_gated"):
                ref = name.removesuffix("_plus_gated")
                deltas[f"{ref}_gated_vs_incumbent"] = (name, ref)
                deltas[f"{ref}_gated_vs_global"] = (name, f"{ref}_plus_global")
        output[tag] = {
            "queries": len(subset), "mrr": mrr,
            "paired": {name: paired((subset[a] - subset[b]).to_numpy(), subset["family"].to_numpy())
                       for name, (a, b) in deltas.items()},
        }
    return output


def evaluate(panel, swapped=None) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    native = Slate(panel.rows, panel.queries)
    swap = Slate(swapped.rows, swapped.queries) if swapped is not None else None
    queries = native.queries
    folds, fold_source = family_folds(queries)
    if swap is not None and (
        not queries.select("qid", "family", "truth_key").equals(swap.queries.select("qid", "family", "truth_key"))
        or not np.array_equal(folds, family_folds(swap.queries)[0])
    ):
        raise ValueError("NP500 right and swap differ in identities or whole-family folds")
    if sorted(np.unique(folds)) != list(range(5)):
        raise ValueError("five complete outer folds required")
    qflags = gates(native)
    swap_flags = gates(swap) if swap is not None else None
    n = len(queries)
    shelf = Shelf(panel, native)
    # W1 and H1 share the same un-regularized within-query normalization across outer folds.
    if swap is None:
        z = native.normalize(np.zeros(len(ENGINES)))
        rr, _ = grid_reads(native, z)
    current = {a: np.full(len(native.rows), np.nan) for a in ARMS}
    other = {a: np.full(len(swap.rows), np.nan) for a in ARMS} if swap is not None else {}
    out = {a: r.copy() for a, r in shelf.rr.items()}
    out |= {f"{base}_plus_{arm}": np.zeros(n) for base in shelf.rr for arm in ARMS}
    train_infos = []
    held_gate = {a: np.zeros(n, dtype=bool) for a in ARMS}
    for outer in range(5):
        held = folds == outer
        train = ~held
        floor = np.zeros(len(ENGINES))
        guard = None
        if swap is not None:
            train = physical_train_mask(queries, swap.queries, held)
            floor = spread_floor(native, train)
            z = native.normalize(floor)
            zs = swap.normalize(floor)
            rr, cards = grid_reads(native, z, need_keyed=True)
            rs, scores_swap = grid_reads(swap, zs, need_keyed=True)
            guard = SwapGuard(rs, rho_grid(native, swap, cards, scores_swap), swap_flags)
        global_policy, local_policy, fit_stats = fit(rr, qflags, queries["family"].to_numpy(), train, guard)
        fold_meta = {
            **fit_stats, "held_queries": int(held.sum()), "outer": outer,
            "discarded_physical_overlap_in_train": int((~held & ~train).sum()), "spread_floors": floor.tolist(),
            "global": global_policy.describe(), "gated": local_policy.describe(),
        }
        fold_meta["overlay_scale"] = {}
        for name, policy in zip(ARMS, (global_policy, local_policy), strict=True):
            choices = policy.row_choices(qflags)
            signal = row_scores(native, z, choices)
            current[name][held[native.q]] = signal[held[native.q]]
            held_gate[name][held] = choices[held] != policy.global_arm
            if swap is not None:
                swaps = row_scores(swap, zs, policy.row_choices(swap_flags))
                other[name][held[swap.q]] = swaps[held[swap.q]]
            fold_meta["overlay_scale"][name] = {}
            for base in shelf.rr:
                risks, scale = shelf.evaluate(base, signal, train)
                out[f"{base}_plus_{name}"][held] = risks[held]
                fold_meta["overlay_scale"][name][base] = scale
        train_infos.append(fold_meta)

    out |= {arm: native.layout.rr(scores) for arm, scores in current.items()}
    if "kin2" in native.rows.columns:
        out["kin2_archived"] = native.layout.rr(values(native.rows, "kin2"))
    meta_cols = [c for c in ("qid", "family", "pool", "cell", "physical_neutral_mass", "adduct_class",
                              "ce_present", "max_two_cut_hit") if c in queries.columns]
    per = queries.select(meta_cols).with_columns(
        pl.Series("fold", folds), pl.lit(panel.name).alias("panel"),
        *(pl.Series(name, scores) for name, scores in out.items()),
        *(pl.Series(name, qflags[:, i]) for i, name in enumerate(REGIMES)),
        *(pl.Series(f"{name}_local", flag) for name, flag in held_gate.items()),
    )
    ranked = native.rows.select("qid", "ik14", "key").with_columns(
        pl.lit(panel.name).alias("panel"), *(pl.Series(name, score) for name, score in current.items())
    )
    report = {
        "native_rows": len(native.rows), "parent_rows": len(shelf.q), "queries": n,
        "fit": train_infos, "family_folds": fold_source, "slices": sections(per, list(out), qflags),
        "gated_queries": int(held_gate["gated"].sum()), "panel_provenance": panel.provenance,
    }
    if swap is not None:
        swapped_rr = {name: swap.layout.rr(score) for name, score in other.items()}
        perm_rows = swap.rows.select("qid", "ik14", "key").with_columns(
            pl.lit(swapped.name).alias("panel"), *(pl.Series(name, score) for name, score in other.items())
        )
        rho, _ = _rhos(ranked, perm_rows, ARMS, queries)
        report["swap"] = {
            arm: {
                "mrr": float(swapped_rr[arm].mean()), **rho[arm],
                "passed": bool(swapped_rr[arm].mean() <= fusion.PERM_CAP and rho[arm]["median_rho"] is not None
                               and rho[arm]["median_rho"] <= fusion.RHO_CAP),
            } for arm in ARMS
        }
        if "kin2" in swap.rows.columns:
            report["swap"]["kin2_archived_mrr"] = float(swap.layout.rr(values(swap.rows, "kin2")).mean())
        report["swap_provenance"] = swapped.provenance
        per = per.with_columns(*(pl.Series(f"{a}_perm", val) for a, val in swapped_rr.items()))
        ranked = pl.concat([ranked, perm_rows], how="vertical_relaxed")
    return report, per, ranked


def run(data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        panels = iter(inputs.panels(data))
        right, swap = next(panels), next(panels)
        if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
            raise ValueError("expected signed NP500 primary and permutation tapes first")
        results, per, rankings, sources = {}, [], [], []
        for panel, permutation in chain(((right, swap),), ((p, None) for p in panels)):
            result, by_query, scores = evaluate(panel, permutation)
            sources.extend(panel.inputs)
            if permutation is not None:
                sources.extend(permutation.inputs)
            results[panel.name] = result
            per.append(by_query)
            rankings.append(scores)
            print(panel.name, result["slices"]["all"], flush=True)
            if permutation is not None:
                print("NP500 permutation", result["swap"], flush=True)
        if set(results) != set(BASES):
            raise ValueError("incomplete fusion panel roster")
        qpath, spath = out / "fusion-query-rr.parquet", out / "fusion-scores.parquet"
        pl.concat(per, how="diagonal_relaxed").write_parquet(qpath)
        pl.concat(rankings, how="vertical_relaxed").write_parquet(spath)
        report = receipt.receipt(
            {"sources": list(dict.fromkeys(sources)),
             "code": [Path(inputs.__file__), Path(fusion.__file__)]},
            {"format": "four-engine-physics-gate-v1", "results": results,
             "engine_grid": fusion.WEIGHTS.tolist(), "regimes": REGIMES, "residual_grid": SCALES,
             "train_branches_min": fusion.MIN_BRANCH, "train_families_min": fusion.MIN_FAMILIES,
             "penalty": fusion.PENALTY},
        )
        report["outputs"] = {f.name: receipt.file_digest(f) for f in (qpath, spath)}
    report["usage"] = scope.report()
    receipt.write(out / "fusion.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
