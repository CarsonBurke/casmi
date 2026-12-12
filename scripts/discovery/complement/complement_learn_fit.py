"""Fit projected alternatives. No acquisition, support or donor features enter the learner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy.optimize import minimize

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from scripts.discovery.complement_grammar import ROOT as GRAMMAR
from scripts.discovery.complement_learn import CHEMISTRY, FEATURES, encode, feature_rows, terms, width
from scripts.discovery.complement_learn_witness import ROOT
from scripts.discovery.complement_search import Ends, connectors, ports
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_search import internal_evidence, ion_axis
from scripts.discovery.far_proposer import decode
from scripts.discovery.far_proposer_grammar import drawings, require, sha
from scripts.discovery.far_proposer_stress import SOURCE, eligible
from scripts.discovery.parent_rank_witness import cohorts

WITNESSES = "37ee084c269dfc0394250bdf487789cb1d6e471a1dea425fa0e24ee8f61c3b8c"
HARD = 24
BACKGROUND = 64
SCALE = 0.8
# Valence after adding H to the open atom. For P, S permit hypervalent forms.
BUDGET = np.array([2, -1, 1, 0, 3, 4, -1, -1, -1, -1, 2, 1, 4, -1, -1, 3], np.int64)


def labels():
    proof = ROOT / "positive.json"
    require(sha(proof) == WITNESSES, "unverified paths")
    doc = json.loads(proof.read_bytes())
    path = ROOT / "positive.npy"
    require(
        sha(path) == doc["data"]
        and doc["script"] == sha(Path(__file__).with_name("complement_learn_witness.py")),
        "changed fit labels",
    )
    return np.load(path)


def formula(atom, h):
    counts = np.bincount(atom, minlength=len(ELEMENT_MASSES))
    counts[1] += h.sum()
    return counts


def counts(label):
    return formula(label & 15, (label >> 4) & 15)


def packets(ends, tables):
    codes = [*tables[0]["drawing"], *tables[1]["drawing"]]
    a = np.array([counts(decode(code)[1]) for code in codes])
    b = np.array([counts(ports(code)[2]) for code in ends.drawn])
    group = np.empty(len(a), np.int64)
    group[ends.gen.order] = np.repeat(np.arange(len(ends.gen.rep)), np.diff(ends.gen.offset))
    require(np.array_equal(a[ends.gen.rep[group]], a), "chemistry collision across grouped masses")
    front = a[ends.gen.rep[ends.g]] + b[ends.k]
    return group, front.astype(np.int16)


@njit(cache=True)
def legal(z, residue, fcount, last, idx):
    """An independent residual composition. Neither reference presence nor held owner labels are used."""
    selected = np.empty(len(fcount), np.int64)
    count = 0
    for i in range(len(fcount)):
        if (z and last[idx[i]]) or residue[z] <= fcount[i, z]:
            continue
        ok = True
        budget = 1
        for j in range(len(residue)):
            r = residue[j] - fcount[i, j]
            if r < 0:
                ok = False
                break
            budget += BUDGET[j] * r
        if ok and budget >= 0:
            selected[count] = i
            count += 1
    return selected[:count]


def sample(base, pos):
    neg = np.flatnonzero(~pos)
    hard = np.argpartition(-base[neg], HARD - 1)[:HARD] if len(neg) > HARD else np.arange(len(neg))
    keep = np.ones(len(neg), bool)
    keep[hard] = False
    tail = neg[keep]
    subset = tail
    if len(tail) > BACKGROUND:
        subset = tail[((2 * np.arange(BACKGROUND) + 1) * len(tail)) // (2 * BACKGROUND)]
    rows = np.r_[np.flatnonzero(pos), neg[hard], subset]
    normal = base[rows].copy()
    if len(subset) < len(tail):
        normal[-len(subset) :] += np.log(len(tail) / len(subset))
    return rows, normal


def training(observed, owners, scans, t, tables, ends):
    gid, front = packets(ends, tables)
    pair = np.empty((len(t.mass), len(t.lm)), np.int64)
    pair.fill(-1)
    pair[ends.g, ends.k] = np.arange(len(ends.g))
    with np.load(SITES) as z:
        from scripts.discovery.cross_source_search import Policy

        spec = Policy(tables, z)
    penalty = np.r_[tables[0]["cost"].to_numpy(), tables[1]["cost"].to_numpy()]
    chunks = []
    groups = scans.partition_by("molecule_id", maintain_order=True)
    nraw = 0
    by_chem = {}
    for q, g, k, atom in observed:
        ix = pair[gid[g], k]
        require(ix >= 0, "bad chemical role")
        by_chem.setdefault(q, {}).setdefault(atom, set()).add(ix)
    for q, graph in enumerate(drawings(owners["smiles"])):
        if q not in by_chem:
            continue
        atoms = graph[0]
        molecule = formula(atoms[:, 0], atoms[:, 2])
        total = float(molecule @ ELEMENT_MASSES)
        x, y = ion_axis(groups[q])
        bins = np.searchsorted(x, np.arange(int(x[-1]) + 1, dtype=float)) if len(x) else np.empty(0, np.int64)
        internal = np.concatenate(
            [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.sites]
        )
        best = ends.gen.rank(internal - penalty).best
        for z, correct in by_chem[q].items():
            candidates = legal(z, molecule, front, t.last, ends.k)
            loc = np.searchsorted(candidates, sorted(correct))
            require(
                (loc < len(candidates)).all() and np.array_equal(candidates[loc], sorted(correct)),
                "training positive removed",
            )
            if len(loc) == len(candidates):
                continue
            g, k = ends.g[candidates], ends.k[candidates]
            matrix, base = feature_rows(t, g, k, z, total, x, y, bins, best)
            is_true = np.zeros(len(candidates), bool)
            is_true[loc] = True
            rows, adjusted = sample(base, is_true)
            chunks.append((q, len(loc), matrix[rows], encode(t, g[rows], k[rows]), adjusted, base[rows]))
            nraw += len(candidates)
    query, wins, x, cats, norm, e = zip(*chunks, strict=True)
    start = np.r_[0, np.cumsum([len(r) for r in x])]
    print("partitions", len(query), "classes", nraw, "sample", start[-1], flush=True)
    return (
        np.asarray(query),
        np.asarray(wins),
        np.vstack(x),
        np.vstack(cats),
        np.concatenate(norm),
        np.concatenate(e),
        start,
    )


@njit(cache=True)
def risk(weight, wins, x, cats, norm, start, active, nfeat):
    """Equal cross-entropy on every legitimate class. Positive alternatives have no sampler correction."""
    grad = weight.copy()
    grad[:FEATURES] *= 4.0
    loss = 0.5 * np.dot(weight, grad)
    logits = np.empty(len(norm))
    for j in active:
        lo, hi = start[j], start[j + 1]
        peak = -1e20
        for i in range(lo, hi):
            s = norm[i]
            for f in range(nfeat):
                s += x[i, f] * weight[f]
            for k in range(cats.shape[1]):
                s += weight[cats[i, k]]
            logits[i] = s
            peak = max(peak, s)
        total = 0.0
        for i in range(lo, hi):
            if i < lo + wins[j]:
                loss -= (logits[i] - peak) / wins[j]
            logits[i] = np.exp(logits[i] - peak)
            total += logits[i]
        loss += np.log(total)
        for i in range(lo, hi):
            delta = logits[i] / total - (1.0 / wins[j] if i < lo + wins[j] else 0.0)
            for f in range(nfeat):
                grad[f] += delta * x[i, f]
            for k in range(cats.shape[1]):
                grad[cats[i, k]] += delta
    return loss, grad


def fit(data, keep, d):
    query, wins, x, cats, norm, _, start = data
    active = np.flatnonzero(keep[query])
    require(len(active) > 0, "no permitted classes")
    solutions = []
    stats = []
    for nfeat in (CHEMISTRY, FEATURES):
        args = (wins, x, cats, norm, start, active, nfeat)
        initial = np.zeros(d)
        origin = risk(initial, *args)[0]
        result = minimize(
            risk, initial, args=args, method="L-BFGS-B", jac=True, options={"ftol": 1e-7, "maxiter": 220}
        )
        require(result.success and result.fun <= origin and np.isfinite(result.x).all(), "failed optimizer")
        solutions.append(result.x * SCALE)
        stats.append([len(active), float(origin), float(result.fun), int(result.nit)])
    return np.stack(solutions), stats


def check(data, hold, w):
    question, wins, x, cats, _, base, start = data
    logits = np.column_stack((base, base[:, None] + x @ w[:, :FEATURES].T + w[:, cats].sum(axis=2).T))
    ranking = []
    for j in np.flatnonzero(hold[question]):
        answers = logits[start[j] : start[j] + wins[j]]
        ranks = 1 + (logits[start[j] : start[j + 1]] > answers.max(axis=0)).sum(axis=0)
        ranking.append(ranks)
    a = np.array(ranking)
    return {
        "groups": len(a),
        "median": np.median(a, axis=0).tolist(),
        "hit": (a <= 25).sum(axis=0).tolist(),
        "mrr": np.where(a <= 25, 1 / a, 0.0).mean(axis=0).tolist(),
    }


def main():
    scope = usage.Scope()
    owner, scans, _, _, train, _ = cohorts()
    roster = pl.read_parquet(SOURCE / "domains.parquet", columns=["molecule_id"])["molecule_id"].head(739)
    allowed, _ = eligible(roster, owner["molecule_id"])
    roles = np.unique(np.vstack(list(allowed.values())), axis=0)
    _, tables = policy()
    ends = Ends(tables, connectors(GRAMMAR))
    t = terms(ends, tables)
    data = training(labels(), owner, scans, t, tables, ends)
    d = width(t)
    hold, _ = fit(data, train, d)
    control = check(data, ~train, hold)
    print("compact-control only", control, len(roles), flush=True)
    fitted = []
    stats = []
    for i, role in enumerate(roles):
        model, facts = fit(data, role & train, d)
        fitted.append(model)
        stats.append(facts)
        if i % 10 == 9:
            print(i + 1, flush=True)
    path = ROOT / "weights.npz"
    require(not path.exists(), "refusing changed model")
    np.savez(path, roles=roles, weights=np.array(fitted), train=train)
    doc = {
        "labels": WITNESSES,
        "fit": sha(Path(__file__)),
        "features": sha(Path(__file__).with_name("complement_learn.py")),
        "weights": sha(path),
        "fit_stats": stats,
        "compact_hold": control,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(ROOT / "fit.json", doc)
    print(sha(ROOT / "fit.json"), doc["process"], doc["usage"])


if __name__ == "__main__":
    main()
