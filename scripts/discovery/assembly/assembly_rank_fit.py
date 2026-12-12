"""Fit one common physical likelihood per source exclusion. Supervision is compact only."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from scripts.discovery import assembly_rank_cohort as cohort
from scripts.discovery import assembly_rank_evidence as evidence
from scripts.discovery import assembly_rank_graph as graphs
from scripts.discovery import attachment_rank_evidence as ions
from scripts.discovery import far_proposer
from scripts.discovery.far_proposer_grammar import OWNER_SHA, SCAN_SHA, require, sha
from scripts.discovery.far_proposer_stress import DOMAINS

PARAMS = cohort.ROOT / "fit.npz"
PROOF = PARAMS.with_suffix(".json")
PRIOR_SD = 0.4


def sources():
    return {
        Path(p).name: sha(Path(p))
        for p in (
            __file__,
            cohort.__file__,
            evidence.__file__,
            graphs.__file__,
            ions.__file__,
            far_proposer.__file__,
        )
    }


def optimize(x, counts):
    """Regularized conditional likelihood, the first member in each training set is the positive."""
    start = np.cumsum(counts) - counts
    group = np.repeat(np.arange(len(counts)), counts)
    require((counts >= 2).all() and len(group) == len(x) and len(start), "invalid competition")
    centered = x - (np.add.reduceat(x, start, axis=0) / counts[:, None])[group]
    rms = np.maximum(0.025, np.sqrt((centered * centered).mean(axis=0)))
    design = centered * (PRIOR_SD / rms)

    def objective(beta):
        logits = design @ beta
        high = np.maximum.reduceat(logits, start)
        exp = np.exp(logits - high[group])
        total = np.add.reduceat(exp, start)
        nll = (np.log(total) + high - logits[start]).sum()
        residual = exp / total[group]
        residual[start] -= 1
        return nll + 0.5 * beta @ beta, design.T @ residual + beta

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxiter": 500},
    )
    require(result.success and np.isfinite(result.x).all(), f"conditional fit failed {result.message}")
    return result.x * (PRIOR_SD / rms), {
        "owners": len(counts),
        "rivals": int(counts.sum()) - len(counts),
        "steps": int(result.nit),
        "null": float(np.log(counts).mean()),
        "fitted": float((result.fun - 0.5 * result.x @ result.x) / len(counts)),
    }


def fit_one(table, rows, keep, formula):
    """Only after removing every excluded endpoint can normalization statistics be formed."""
    use = keep[rows].all(axis=1)
    cells = rows[use]
    offsets = np.flatnonzero(cells[:, 0] == cells[:, 1])
    counts = np.diff(np.r_[offsets, len(cells)])
    require(
        np.array_equal(cells[:, 0], np.repeat(cells[offsets, 0], counts)),
        "missing training positive",
    )
    paired = counts > 1
    beta, log = optimize(table[use][np.repeat(paired, counts)], counts[paired])
    log["formulas"] = len({formula[q] for q in cells[offsets[paired], 0]})
    return beta, log


def train():
    owners, scans, idx, disjoint, eligible, deploy = cohort.cohort()
    formula = owners["truth_formula"].to_list()
    rows = cohort.pair_rows(formula, idx, disjoint, eligible.any(axis=0))
    subset = np.unique(rows)
    frame, known = graphs.project(owners["smiles"][subset])
    paths = {i: np.frombuffer(raw, np.int64) for i, raw in zip(subset, frame["paths"], strict=True)}
    require(all(len(v) for v in paths.values()), "missing fit structure")
    grouped = scans.partition_by("molecule_id", maintain_order=True)
    design = np.empty((len(rows), evidence.N_FEATURES))
    for i, (a, b) in enumerate(rows):
        if a == b:
            spectrum = evidence.measurements(grouped[a])
        else:
            require(disjoint[idx[a], b] and formula[a] == formula[b], "ineligible contrast")
        design[i] = evidence.features(paths[b], spectrum)
    fit = [fit_one(design, rows, keep, formula) for keep in eligible]
    weights, stats = zip(*fit, strict=True)
    np.savez(PARAMS, eligible=eligible, deployment=deploy, weights=np.stack(weights))
    return {
        "domains": DOMAINS,
        "owners": OWNER_SHA,
        "scans": SCAN_SHA,
        "split": cohort.sites.ROLES,
        "scripts": sources(),
        "rows": len(rows),
        "structures": len(subset),
        "stored": known,
        "parameters": sha(PARAMS),
        "stats": stats,
    }


if __name__ == "__main__":
    require(not PARAMS.exists() and not PROOF.exists(), "new model required")
    cohort.ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(1):
        result = train()
    result.update(process=usage.process(), usage=scope.report())
    receipt.write(PROOF, result)
    print(
        sha(PROOF), result["rows"], result["structures"], result["stored"], result["process"], result["usage"]
    )
