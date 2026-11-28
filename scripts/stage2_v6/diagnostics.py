"""Fixed posterior propagation and family-held listwise fusion on the native slates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import receipt, usage
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.stage2_v5.consensus import panel_consensus
from casmi.stage2_v5.features import _query_index, _query_mean_std, _standardize
from scripts.compset_align.read import PERM_MRR_MAX, PERM_RHO_MAX, _rhos
from scripts.frontier_autopsy.ranking import Layout
from scripts.iso_unified.evaluate import paired
from scripts.modifinder_align.read import family_folds
from scripts.stage2_v5.panels import DEFAULT_FWD_DIR, DEFAULT_WRITER_V5_DIR, Stage2Panel, load_panels
from scripts.stage2_v6.graph import SIDECARS, W1_PRIOR, bind_packed_rows, with_w1_writer_pmi

LANES = ("w1-disjoint", "np500-table", "np500-table_perm")
IDENTITY = ("qid", "ik14")
FP_ROOT = Path("tmp/gemini_20261125/fp_sidecars")
RIDGE = 0.1
GRAPH_SCALE = 1.0
GBDT_WEIGHT = 0.5


def _posterior(logits: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Arithmetic pool of the available engine posteriors, each at unit temperature."""
    out = np.zeros(len(logits), dtype=np.float64)
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        group = logits[start:stop]
        available = np.isfinite(group).any(axis=0)
        if not available.any():
            continue
        group = np.where(np.isfinite(group[:, available]), group[:, available], -np.inf)
        probs = np.exp(group - group.max(axis=0))
        out[start:stop] = (probs / probs.sum(axis=0)).mean(axis=1)
    return out


def _fit_listwise(
    features: np.ndarray, truth: np.ndarray, starts: np.ndarray, sizes: np.ndarray,
) -> np.ndarray:
    """Fit one listwise cross-entropy per query, with L2 regularization."""
    n = len(starts)
    if n == 0:
        raise ValueError("listwise fit requires reachable queries")
    truth_count = np.add.reduceat(truth.astype(np.float64), starts)
    if np.any(truth_count == 0):
        raise ValueError("listwise fit requires reachable queries")
    target = truth / np.repeat(truth_count, sizes)

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        scores = features @ weights
        maxima = np.maximum.reduceat(scores, starts)
        exp = np.exp(scores - np.repeat(maxima, sizes))
        mass = np.add.reduceat(exp, starts)
        probs = exp / np.repeat(mass, sizes)
        loss = (np.log(mass).sum() + maxima.sum() - target @ scores) / n
        grad = ((probs - target) @ features) / n
        return loss + 0.5 * RIDGE * (weights @ weights), grad + RIDGE * weights

    fit = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"listwise fit failed: {fit.message}")
    return fit.x


@dataclass
class DiagnosticPanel:
    rows: pl.DataFrame
    queries: pl.DataFrame
    features: np.ndarray
    q_idx: np.ndarray
    n_q: int
    counts: np.ndarray
    scores: dict[str, np.ndarray]
    graph_time_s: float


def _prepare(panel: Stage2Panel, sidecar: FpSidecar, tc_path: Path) -> DiagnosticPanel:
    from casmi.stage2_v5.consensus_panel import consensus_inputs

    rows = bind_packed_rows(panel.rows.sort(IDENTITY), tc_path, panel.name)
    queries = panel.queries.sort("qid")
    q_idx, n_q = _query_index(rows, queries)
    counts = np.bincount(q_idx, minlength=n_q)
    graph_start = monotonic()
    graph = consensus_inputs(rows, sidecar=sidecar)
    pos = graph.positions
    if len(pos) != len(rows) or len(np.unique(pos)) != len(rows):
        raise ValueError(f"{panel.name}: diagnostics must use every native candidate")

    logits = graph.logits
    n_engine = logits.shape[1]
    full = panel_consensus(logits, graph.fp_idx, graph.fp_off, graph.group_offsets)
    formula = panel_consensus(
        logits, graph.fp_idx, graph.fp_off, graph.group_offsets, formula_ids=graph.formula_ids,
    )
    posterior = _posterior(logits, graph.group_offsets)
    ranked = posterior > 0
    base = np.full(len(rows), -np.inf)
    base[pos[ranked]] = np.log(posterior[ranked])
    scores = {"posterior": base}
    for name, delta in (("posterior_full", full), ("posterior_formula", formula)):
        result = base.copy()
        result[pos] += GRAPH_SCALE * delta[:, 2 * n_engine]
        scores[name] = result
    columns = np.column_stack((logits, full[:, :n_engine], formula[:, :n_engine]))
    features = np.empty_like(columns, dtype=np.float64)
    features[pos] = columns
    return DiagnosticPanel(
        rows.select(*IDENTITY, "key", "is_true"), queries, features, q_idx, n_q, counts, scores, monotonic() - graph_start,
    )


def _linear_oof(panels: dict[str, DiagnosticPanel]) -> dict:
    w1 = panels[LANES[0]]
    folds, source = family_folds(w1.queries)
    truth = w1.rows["is_true"].fill_null(False).to_numpy()
    reachable = np.bincount(w1.q_idx, weights=truth, minlength=w1.n_q) > 0
    spread = np.stack([_query_mean_std(col, w1.q_idx, w1.n_q)[1] for col in w1.features.T], axis=1)
    widths = {"listwise_point": w1.features.shape[1] // 3, "listwise": w1.features.shape[1]}
    for panel in panels.values():
        for model in widths:
            panel.scores[model] = np.zeros(len(panel.rows), dtype=np.float64)
    weights: dict[str, list] = {name: [] for name in widths}

    def matrix(panel: DiagnosticPanel, floors: np.ndarray) -> np.ndarray:
        return np.nan_to_num(np.column_stack([
            _standardize(col, panel.q_idx, panel.n_q, floor)
            for col, floor in zip(panel.features.T, floors, strict=True)
        ]))

    for fold in range(5):
        train = folds != fold
        eligible = train & reachable
        sizes = w1.counts[eligible]
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        train_rows = eligible[w1.q_idx]
        floors = np.array([
            np.median(col[train & (col > 0)]) if np.any(train & (col > 0)) else 0.0
            for col in spread.T
        ])

        held = ~train[w1.q_idx]
        x = matrix(w1, floors)
        x_train, truth_train = x[train_rows], truth[train_rows]
        target_matrices = {name: matrix(panels[name], floors) for name in LANES[1:]}
        for model, width in widths.items():
            weight = _fit_listwise(np.ascontiguousarray(x_train[:, :width]), truth_train, starts, sizes)
            w1.scores[model][held] = x[held, :width] @ weight
            for name, target in target_matrices.items():
                panel = panels[name]
                score = target[:, :width] @ weight
                panel.scores[model] += np.nan_to_num(_standardize(score, panel.q_idx, panel.n_q, 0.0)) / 5.0
            weights[model].append(weight.tolist())
    return {"folds": source, "weights": weights, "reachable_training_queries": int(reachable.sum())}


def _score_frames(panels: dict[str, DiagnosticPanel]) -> dict[str, pl.DataFrame]:
    return {
        name: p.rows.with_columns(*(pl.Series(k, v) for k, v in p.scores.items()))
        for name, p in panels.items()
    }


def _summarize(rows: dict[str, pl.DataFrame], queries: dict[str, pl.DataFrame]) -> dict:
    rr = {}
    summary = {}
    for lane in LANES:
        frame, roster = rows[lane], queries[lane]
        families = roster["family"].to_numpy()
        layout = Layout.from_rows(frame, roster)
        scores = tuple(c for c in frame.columns if c not in (*IDENTITY, "key", "is_true"))
        rr[lane] = {name: layout.rr(frame[name].to_numpy()) for name in scores}
        cohorts = {"all": np.ones(len(roster), dtype=bool)}
        if "physical_neutral_mass" in roster.columns:
            cohorts["heavy_550"] = roster["physical_neutral_mass"].fill_null(0.0).to_numpy() >= 550
        if "pool" in roster.columns:
            for pool in ("np", "pub"):
                cohorts[f"pool/{pool}"] = roster["pool"].to_numpy() == pool
        summary[lane] = {}
        for name, mask in cohorts.items():
            if not mask.any():
                continue
            scores = {k: v[mask] for k, v in rr[lane].items()}
            comparisons = [
                ("posterior_full", "posterior"),
                ("posterior_formula", "posterior"),
                ("listwise_point", "posterior"),
                ("listwise", "posterior"),
                ("listwise", "listwise_point"),
            ]
            for arm in ("a", "b"):
                if f"gbdt_{arm}" in scores:
                    comparisons.extend((t, f"gbdt_{arm}") for t in ("listwise", f"hybrid_{arm}"))
            if "gbdt_b" in scores and "gbdt_a" in scores:
                comparisons.extend((t, "gbdt_a") for t in ("gbdt_b", "hybrid_b"))
            summary[lane][name] = {
                "queries": int(mask.sum()),
                "mrr": {k: float(v.mean()) for k, v in scores.items()},
                "paired": {f"{a}_vs_{b}": paired(scores[a] - scores[b], families[mask]) for a, b in comparisons},
            }
    right, swap = LANES[1:]
    stats, _ = _rhos(rows[right], rows[swap], tuple(rr[right]), queries[right])
    summary["swap_guard"] = {}
    for arm, v in stats.items():
        perm, rho = summary[swap]["all"]["mrr"][arm], v["median_rho"]
        summary["swap_guard"][arm] = v | {
            "perm_mrr": perm,
            "passed": bool(perm <= PERM_MRR_MAX and rho is not None and rho <= PERM_RHO_MAX),
        }
    return summary


def _bind_gbdt(rows: pl.DataFrame, queries: pl.DataFrame, path: Path, arm: str) -> pl.DataFrame:
    source = pl.read_parquet(path, columns=[*IDENTITY, "score"])
    if not rows.select(IDENTITY).equals(source.select(IDENTITY).sort(IDENTITY)):
        raise ValueError(f"{path}: score slate differs from diagnostic rows")
    name = f"gbdt_{arm}"
    rows = rows.with_columns(source.sort(IDENTITY)["score"].alias(name))
    q_idx, n_q = _query_index(rows, queries)
    z_gbdt = _standardize(rows[name].to_numpy(), q_idx, n_q, 0.0)
    z_list = _standardize(rows["listwise"].to_numpy(), q_idx, n_q, 0.0)
    return rows.with_columns(pl.Series(f"hybrid_{arm}", GBDT_WEIGHT * z_gbdt + (1.0 - GBDT_WEIGHT) * z_list))


def run(data: Path, out: Path, e2e_dir: Path, tc_dir: Path) -> None:
    """Measure the standalone posterior and listwise reads and retain hybrid inputs."""
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        panels = load_panels(
            data, e2e_dir=e2e_dir, fwd_dir=data / DEFAULT_FWD_DIR,
            tc_dir=tc_dir, writer_v5_dir=data / DEFAULT_WRITER_V5_DIR, include_w1_strict=False,
        )
        provenance = {name: panels[name].provenance for name in LANES}
        sidecars = {k: FpSidecar(data / FP_ROOT / k) for k in ("w1", "np500")}
        prepared = {}
        for name in LANES:
            fp_name, tape = SIDECARS[name]
            panel = panels.pop(name)
            if name == LANES[0]:
                panel = replace(panel, rows=with_w1_writer_pmi(panel.rows, data), shelf=None)
            prepared[name] = _prepare(panel, sidecars[fp_name], tc_dir / f"{tape}.parquet")
        del panel
        del panels
        fit = _linear_oof(prepared)
        rows = _score_frames(prepared)
        queries = {name: prepared[name].queries for name in LANES}
        summary = _summarize(rows, queries)
        for lane in LANES:
            rows[lane].write_parquet(out / f"{lane}.parquet")
            queries[lane].select(
                *(c for c in ("qid", "family", "physical_neutral_mass", "pool") if c in queries[lane])
            ).write_parquet(out / f"{lane}-queries.parquet")
    receipt.write(out / "standalone.json", {
        "config": {"graph_scale": GRAPH_SCALE, "ridge": RIDGE},
        "provenance": provenance,
        "w1_writer_pmi_prior": receipt.file_digest(data / W1_PRIOR),
        "fingerprints": {name: receipt.file_digest(p.root / "manifest.json") for name, p in sidecars.items()},
        "finite_engine_rows": {
            name: np.isfinite(panel.features[:, :panel.features.shape[1] // 3]).sum(axis=0).tolist()
            for name, panel in prepared.items()
        },
        "graph_s": {name: panel.graph_time_s for name, panel in prepared.items()},
        "listwise": fit,
        "scores": summary,
        "usage": scope.report(),
    })


def hybrid(out: Path, arm_dirs: dict[str, Path]) -> None:
    with usage.Scope() as scope:
        rows = {name: pl.read_parquet(out / f"{name}.parquet") for name in LANES}
        queries = {name: pl.read_parquet(out / f"{name}-queries.parquet") for name in LANES}
        for arm, directory in arm_dirs.items():
            for name in LANES:
                rows[name] = _bind_gbdt(rows[name], queries[name], directory / f"{name}.parquet", arm)
        summary = _summarize(rows, queries)
    receipt.write(out / "hybrid.json", {
        "config": {"gbdt_weight": GBDT_WEIGHT, "arm_dirs": {k: str(v) for k, v in arm_dirs.items()}},
        "inputs": {
            str(path): receipt.file_digest(path)
            for directory in (out, *arm_dirs.values())
            for lane in LANES
            for path in (directory / f"{lane}.parquet",)
        },
        "scores": summary,
        "usage": scope.report(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--e2e-dir", type=Path, default=Path("data/tmp/e2e_v10_2_20261127/eval"))
    parser.add_argument("--tc-dir", type=Path, default=Path("runs/treecross/v8b-rag/eval"))
    parser.add_argument("--arm-a", type=Path)
    parser.add_argument("--arm-b", type=Path)
    args = parser.parse_args()
    if args.arm_a or args.arm_b:
        hybrid(args.out, {k: p for k, p in (("a", args.arm_a), ("b", args.arm_b)) if p})
    else:
        run(args.data, args.out, args.e2e_dir, args.tc_dir)


if __name__ == "__main__":
    main()
