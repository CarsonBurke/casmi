"""Source-vetoed conditional likelihood on signed compact training witnesses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from scripts.discovery.far_proposer import INDEX_SHA, SIGNAL, donor_cosines
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, PARTNER, partner
from scripts.discovery.parent_rank import N_FEATURES, Parts, matrix
from scripts.discovery.parent_rank_witness import ROOT, cohorts
from scripts.discovery.ring_assembly_search import SIGNAL_SHA

WITNESS = "9e0aadb3dcfdbcc4eda8e83415fd8d380b89768af2aad528fa0f4e0f59ca1a87"
MODEL = ROOT / "model.npz"


def witness():
    path = ROOT / "witness.json"
    require(sha(path) == WITNESS, "unsealed supervision")
    doc = json.loads(path.read_bytes())
    require(doc["script"] == sha(Path(__file__).with_name("parent_rank_witness.py")), "changed builder")
    require(sha(path.with_suffix(".npz")) == doc["data"], "changed positives")
    with np.load(path.with_suffix(".npz")) as f:
        return f["positive"]


def cosine_rows(scans, ids):
    """No reduction across contributors. Only allowed elements enter a model's row."""
    archive, proof = (BASE / "issued" / n for n in SIGNAL)
    require(
        sha(proof) == SIGNAL_SHA and json.loads(proof.read_bytes())["signal"] == sha(archive), "signal drift"
    )
    subset = scans.filter(scans["molecule_id"].is_in(ids.implode()))
    require(subset["molecule_id"].unique(maintain_order=True).equals(ids), "unknown query order")
    return donor_cosines(subset, archive)


def sample(space, ids, truth, limit=128):
    """Include all positives and hard negatives. Estimate the residual partition by uniform sampling."""
    n = len(ids)
    local = np.searchsorted(ids, truth)
    require(np.array_equal(ids[local], truth), "missing positive side")
    targets = local[:, 0] * n + local[:, 1]
    positions = np.searchsorted(space.pairs, targets)
    require(np.array_equal(space.pairs[positions], targets), "missing feasible positive")
    negative = np.ones(len(space.pairs), bool)
    negative[positions] = False
    others = np.flatnonzero(negative)
    if not len(others):
        return None
    if len(others) <= 2 * limit:
        return np.r_[positions, others], len(positions), np.zeros(len(space.pairs))
    hard = np.argpartition(-space.base[others], limit)[:limit]
    chosen = others[hard]
    negative[chosen] = False
    tail = np.flatnonzero(negative)
    picked = np.random.default_rng(20261211).choice(tail, limit, replace=False)
    rows = np.r_[positions, chosen, picked]
    correction = np.zeros(len(rows))
    correction[-limit:] = np.log(len(tail) / limit)
    return rows, len(positions), correction


def risk(weights, x, base, start, group, pos, pstart):
    """Marginalize equivalent routes inside each owner/grammar conditional partition."""
    logits = base + x @ weights
    hi = np.maximum.reduceat(logits, start)
    normal = np.exp(logits - hi[group])
    total = np.add.reduceat(normal, start)
    win = logits[pos]
    high = np.maximum.reduceat(win, pstart)
    gain = np.exp(win - high[group[pos]])
    hit = np.add.reduceat(gain, pstart)
    value = (hi - high + np.log(total) - np.log(hit)).sum() + 0.5 * weights @ weights
    derivative = normal / total[group]
    derivative[pos] -= gain / hit[group[pos]]
    return value, x.T @ derivative + weights


def optimize(samples):
    x, base, wins = zip(*samples, strict=True)
    count = np.array([len(row) for row in base])
    group = np.repeat(np.arange(len(count)), count)
    start = np.cumsum(count) - count
    pos = np.flatnonzero(np.arange(len(group)) - start[group] < np.asarray(wins)[group])
    pstart = np.cumsum(wins) - wins
    args = (np.vstack(x), np.concatenate(base), start, group, pos, pstart)
    initial = np.zeros(N_FEATURES)
    before = risk(initial, *args)[0]
    result = minimize(risk, initial, args=args, method="L-BFGS-B", jac=True)
    require(result.success and np.all(np.isfinite(result.x)), "unconverged model")
    return result.x, {
        "groups": len(count),
        "sampled": len(group),
        "wins": len(pos),
        "before": float(before),
        "after": float(result.fun),
        "iterations": int(result.nit),
    }


def group_rows(positive, bank, contacts, idx, disjoint, train, deploy):
    """A source group gets one shared projection. No future scoring owner can contribute."""
    allowed = train & deploy
    for k in np.unique(idx[positive[:, 0]]):
        keep = allowed & disjoint[k]
        rows = positive[idx[positive[:, 0]] == k]
        rows = rows[allowed[rows[:, 0]]]
        if not len(rows):
            continue
        supported = np.logical_or.reduceat(keep[bank.owner], bank.off)
        rows = rows[supported[rows[:, 2]] & supported[rows[:, 3]]]
        if not len(rows):
            continue
        projected = bank.project(keep, contacts)
        require(keep[projected.owner].all() and not keep[rows[:, 0]].any(), "role overlap")
        for who, ring in np.unique(rows[:, :2], axis=0):
            truth = rows[(rows[:, 0] == who) & (rows[:, 1] == ring), 2:]
            yield projected, int(who), bool(ring), truth


def main():
    scope = usage.Scope()
    require(not MODEL.exists(), "fresh model required")
    owners, scans, idx, disjoint, train, deployment = cohorts()
    rows = witness()
    rows = rows[train[rows[:, 0]]]
    bank = Parts(load_index(BASE, INDEX_SHA))
    contacts = partner()
    query_ids = np.unique(rows[:, 0])
    sims = cosine_rows(scans, owners["molecule_id"][query_ids])
    groups = scans.partition_by("molecule_id", maintain_order=True)
    evidence = {q: bank.query(groups[q], sim) for q, sim in zip(query_ids, sims, strict=True)}
    models, records = [], []
    masks = np.vstack((deployment, np.ones_like(train)))
    with threadpool_limits(1):
        for k, deploy in enumerate(masks):
            sample_rows, arcs, rings = [], 0, 0
            for projected, q, ring, truth in group_rows(rows, bank, contacts, idx, disjoint, train, deploy):
                space = projected.space(evidence[q], ring)
                arcs += len(space.pairs)
                choices = sample(space, projected.ids, truth)
                if choices is None:
                    continue
                positions, wins, weight = choices
                x = matrix(space.pairs[positions], space.features)
                sample_rows.append((x, space.base[positions] + weight, wins))
                rings += ring
            weights, report = optimize(sample_rows)
            models.append(weights)
            records.append({**report, "ring_groups": rings, "arcs": arcs})
            if k % 8 == 0:
                print("model", k, records[-1], usage.process(), flush=True)
    np.savez(MODEL, weights=np.stack(models), eligible=masks)
    report = {
        "domains": DOMAINS,
        "index": INDEX_SHA,
        "contacts": PARTNER,
        "witness": WITNESS,
        "script": sha(Path(__file__)),
        "features": sha(Path(__file__).with_name("parent_rank.py")),
        "models": sha(MODEL),
        "stats": records,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(MODEL.with_suffix(".json"), report)
    print("arcs", sum(r["arcs"] for r in records), "fit", sha(MODEL.with_suffix(".json")), report["usage"])


if __name__ == "__main__":
    main()
