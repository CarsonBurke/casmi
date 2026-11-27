"""Fit and export guarded family-held DB score overlays at native candidate identity."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.compset_align.read import _rhos
from scripts.four_engine_regime.fusion import physical_train_mask
from scripts.frontier_autopsy.ranking import Layout, _indices, values
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds
from scripts.subspec.panels import DRAW
from scripts.v7_c3_portfolio.db_inputs import V5_GATE, V5_SHA, panels
from scripts.frontier_autopsy.sources import pinned

ENGINES = ("e2e", "treecross", "forward")
WEIGHTS = np.array(sorted((x for x in product(range(5), repeat=3) if sum(x) == 4),
                          key=lambda w: (sum(x*x for x in w), w)), dtype=float) / 4
SCALES = (0., .125, .25, .5, 1.)
BASES = {"w1": ("full_2q", "stage2"), "h1-k128": ("stage2_score", "h1_release_stage2_2q")}
ROW = ["qid", "bag_id", "ik14", "key", "formula", "is_true"]
OUT = Path("data/tmp/codex_v7_c3_portfolio_20261127/db")


def center(scores: np.ndarray, slots: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Center each head among its finite candidates, retaining missing values."""
    mask = np.isfinite(scores)
    present = slots[mask]
    counts = np.bincount(present, minlength=n)
    totals = np.bincount(present, weights=scores[mask], minlength=n)
    out = np.full_like(scores, np.nan)
    out[mask] = scores[mask] - totals[present] / counts[present]
    squared = np.bincount(present, weights=out[mask] ** 2, minlength=n)
    return out, np.sqrt(squared / np.maximum(counts, 1))


class Scores:
    def __init__(self, rows: pl.DataFrame, queries: pl.DataFrame):
        self.rows = rows.sort(DRAW)
        self.queries = queries.sort("qid")
        self.layout = Layout.from_rows(self.rows, self.queries)
        self.slots = np.searchsorted(self.queries["qid"].to_numpy(), self.rows["qid"].to_numpy())
        heads = [center(values(self.rows, c), self.slots, len(self.queries)) for c in ENGINES]
        self.centered, self.spread = (np.column_stack(parts) for parts in zip(*heads, strict=True))

    def grid(self, floor: np.ndarray) -> np.ndarray:
        size = np.maximum(floor, self.spread)[self.slots]
        have = np.isfinite(self.centered)
        z = np.divide(self.centered, size, out=np.zeros_like(size), where=have & (size > 0))
        scores = np.einsum("ra,wa->wr", z, WEIGHTS)
        scores[~np.any(have[None, :, :] & (WEIGHTS[:, None, :] > 0), axis=2)] = np.nan
        return scores

    def floor(self, train: np.ndarray) -> np.ndarray:
        ok = self.spread[train]
        return np.array([np.median(x[x > 0]) if (x > 0).any() else 0. for x in ok.T])


def selection(right: np.ndarray, train: np.ndarray, perm: np.ndarray | None = None,
              rho: np.ndarray | None = None) -> tuple[int, dict]:
    if not train.any():
        raise ValueError("the held family fold has no eligible training queries")
    fit_rr = right[:, train].mean(axis=1)
    if perm is None:
        return int(np.argmax(fit_rr)), {}
    pm = perm[:, train].mean(axis=1)
    rm = np.array([np.median(finite) if len(finite := vals[np.isfinite(vals)]) else np.inf for vals in rho[:, train]])
    passing = (pm <= .098) & (rm <= .23)
    if passing.any():
        choose = int(np.argmax(np.where(passing, fit_rr, -np.inf)))
    else:
        choose = int(np.lexsort((-fit_rr, rm, pm))[0])
    return choose, {"training_perm": float(pm[choose]), "training_rho": float(rm[choose]),
                    "feasible_grid": int(passing.sum())}


def add_residual(raw: np.ndarray, index: np.ndarray, spread_at_native: np.ndarray,
                 signal: np.ndarray, scale: float) -> np.ndarray:
    out = raw.copy()
    if scale:
        good = np.isfinite(signal) & np.isfinite(raw[index]) & (spread_at_native > 0)
        out[index[good]] += scale * spread_at_native[good] * signal[good]
    return out


def scopes(queries: pl.DataFrame, per: pl.DataFrame, names: list[str]) -> dict:
    mask = {"all": np.ones(len(queries), dtype=bool)}
    if "guarded" in queries.columns:
        mask |= {"strict": queries["guarded"].to_numpy(),
                 "disjoint": (queries["guarded"] & ~queries["any_candidate_identity_donor"]).to_numpy()}
    if "mass" in queries.columns:
        mask["heavy_ge550"] = (queries["mass"] >= 550).fill_null(False).to_numpy()
    out = {}
    for name, select in mask.items():
        q = per.filter(pl.Series(select))
        if not len(q):
            continue
        out[name] = {"n": len(q), "mrr": q.select(names).mean().row(0, named=True),
                     "lift": {arm: paired((q[arm + "_plus_db"] - q[arm]).to_numpy(), q["family"].to_numpy())
                              for arm in names if arm + "_plus_db" in names}}
    return out


def evaluate(panel, permutation=None) -> tuple[dict, dict[str, pl.DataFrame]]:
    slate = Scores(panel.rows, panel.queries)
    q, rows = slate.queries, slate.rows
    fold, source = family_folds(q)
    parent = slate.rows if panel.shelf is None else panel.shelf.sort(DRAW)
    layout = slate.layout if panel.shelf is None else Layout.from_rows(parent, q)
    index = np.arange(len(rows)) if panel.shelf is None else _indices(parent, rows)
    parent_slots = np.searchsorted(q["qid"].to_numpy(), parent["qid"].to_numpy())
    bases = {b: values(parent, b) for b in BASES.get(panel.name, ())}
    spreads = {b: center(x, parent_slots, len(q))[1][slate.slots] for b, x in bases.items()}
    issued = {b: x.copy() for b, x in bases.items()}
    pure = np.full(len(rows), np.nan)
    static_grid = slate.grid(np.zeros(len(ENGINES))) if permutation is None else None
    static_rr = np.stack([slate.layout.rr(x) for x in static_grid]) if static_grid is not None else None
    if panel.name == "w1":
        archive = q["legacy_2q"].to_numpy()
        ok = q["guarded"].to_numpy()
        if not np.allclose(layout.rr(bases["full_2q"])[ok], archive[ok], atol=2e-14, rtol=0):
            raise ValueError("W1 baseline fails exact +2q archive tie metric parity")
    if permutation is not None:
        perm = Scores(permutation.rows, permutation.queries)
        fields = ["qid", "truth_key", "family"]
        if not q.select(fields).equals(perm.queries.select(fields)) or not np.array_equal(fold, family_folds(perm.queries)[0]):
            raise ValueError("NP500 independent acquisitions do not share held fold identities")
        swap = np.full(len(perm.rows), np.nan)
    fit = []
    for outer in range(5):
        held = fold == outer
        train = ~held
        if panel.name == "w1":
            train &= q["guarded"].to_numpy()
        if permutation is None:
            grid, rr = static_grid, static_rr
            pick, guard = selection(rr, train)
        else:
            train = physical_train_mask(q, perm.queries, held)
            floor = slate.floor(train)
            grid, alt = slate.grid(floor), perm.grid(floor)
            rr = np.stack([slate.layout.rr(x) for x in grid])
            rp = np.stack([perm.layout.rr(x) for x in alt])
            names = [f"arm_{i}" for i in range(len(WEIGHTS))]

            def frame(table, scores):
                return table.select(*DRAW, "key").with_columns(
                    *(pl.Series(name, value) for name, value in zip(names, scores, strict=True)))

            _, rhos = _rhos(frame(rows, grid), frame(perm.rows, alt), names, q)
            pick, guard = selection(rr, train, rp, np.stack(list(rhos.values())))
            swap[held[perm.slots]] = alt[pick, held[perm.slots]]
            guard["spread_floor"] = floor.tolist()
        signal = grid[pick]
        pure[held[slate.slots]] = signal[held[slate.slots]]
        scales = {}
        for name, raw in bases.items():
            result = [layout.rr(add_residual(raw, index, spreads[name], signal, a))[train].mean() for a in SCALES]
            scale = SCALES[int(np.argmax(result))]
            current = add_residual(raw, index, spreads[name], signal, scale)
            issued[name][held[parent_slots]] = current[held[parent_slots]]
            scales[name] = scale
        fit.append({"fold": outer, "training_queries": int(train.sum()), "held_queries": int(held.sum()),
                    "weights": dict(zip(ENGINES, WEIGHTS[pick], strict=True)), "scales": scales, **guard})

    reads = {b: layout.rr(x) for b, x in bases.items()}
    reads |= {b + "_plus_db": layout.rr(x) for b, x in issued.items()}
    reads["neural"] = slate.layout.rr(pure)
    reads |= {c: slate.layout.rr(values(rows, c)) for c in ENGINES}
    if "kin2" in rows.columns:
        reads["kin2"] = slate.layout.rr(values(rows, "kin2"))
    primary = next(iter(bases), "kin2")
    base = bases[primary] if bases else values(rows, "kin2")
    score = issued[primary] if bases else pure
    changed = ~((base == score) | (~np.isfinite(base) & ~np.isfinite(score)))
    if bases:
        inside = np.zeros(len(parent), dtype=bool)
        inside[index] = np.isfinite(pure)
        if np.any(changed & ~inside):
            raise ValueError("the overlay changed an unsupported parent row")
    metadata = [c for c in ("qid", "family", "truth_key", "guarded", "any_candidate_identity_donor",
                             "pool", "cls", "has_parent", "legacy_2q", "p_absent") if c in q.columns]
    per = q.select(metadata).with_columns(pl.Series("fold", fold),
                                        *(pl.Series(c, x) for c, x in reads.items()))
    rank = parent.select(ROW).with_columns(pl.Series("parent_score", base), pl.Series("db", score),
                                         pl.Series("db_score", score))
    report = {"n_queries": len(q), "native_rows": len(rows), "parent_rows": len(parent),
              "parent_score_column": primary, "candidate_score_column": "db", "changed_rows": int(changed.sum()),
              "family_folds": source, "fit": fit, "scope": scopes(q, per, list(reads)),
              "provenance": panel.provenance}
    outputs = {panel.name: rank, panel.name + "-queries": per}
    if permutation is not None:
        swap_rank = perm.rows.select(ROW).with_columns(
            pl.Series("parent_score", values(perm.rows, "kin2")), pl.Series("db", swap), pl.Series("db_score", swap))
        rp = perm.layout.rr(swap)
        rho, each = _rhos(rank, swap_rank, ("db",), q)
        p = float(rp.mean())
        r = rho["db"]["median_rho"]
        report["swap"] = {**rho["db"], "mrr": p, "passed": bool(p <= .100 and r is not None and r <= .25),
                          "kin2": float(perm.layout.rr(values(perm.rows, "kin2")).mean()),
                          "provenance": permutation.provenance}
        outputs[panel.name + "-queries"] = per.with_columns(pl.Series("swap_mrr", rp),
                                                           pl.Series("right_swap_rho", each["db"]))
        outputs[permutation.name] = swap_rank
    return report, outputs


def run(data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        v5 = pinned(data / V5_GATE, V5_SHA)
        from scripts.subspec.panels import _read

        gate = _read(v5)
        if gate["perm_gate_pass"] or gate["np500_table_perm_k64"] <= .100:
            raise ValueError("v5 substitution now needs a new admission decision")
        it = iter(panels(data))
        right, swap = next(it), next(it)
        if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
            raise ValueError("NP500 matched lanes must load before W1 and H1")
        sources, results, files = [v5, *swap.inputs], {}, {}
        for panel, perm in ((right, swap), *((p, None) for p in it)):
            result, artifacts = evaluate(panel, perm)
            sources.extend(panel.inputs)
            results[panel.name] = result
            for name, artifact in artifacts.items():
                path = out / f"{name}.parquet"
                artifact.write_parquet(path)
                files[path.name] = receipt.file_digest(path)
            print(panel.name, result["scope"], result.get("swap"), flush=True)
        cert = receipt.receipt({"sources": sorted(set(sources)), "db_inputs": Path(__file__).with_name("db_inputs.py")},
                               {"format": "v7-c3-db-overlay-v1", "heads": ENGINES, "panels": results,
                                "treecross_v5_archive": {k: gate[k] for k in ("step", "np500_table_perm_k64",
                                                                              "np500_right_perm_spearman_med",
                                                                              "perm_gate_pass")}})
    receipt.write(out / "report.json", cert | {"outputs": files, "usage": scope.report()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--out", default=OUT, type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.out)
