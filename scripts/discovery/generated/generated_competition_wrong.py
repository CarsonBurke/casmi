"""Post-grade wrong-observation falsification on the unchanged compact held menus."""

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from casmi import chem, receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import generated_competition as model
from scripts.discovery import generated_competition_bank as bank
from scripts.discovery import generated_competition_fit as fit
from scripts.discovery import generated_competition_judge as judge
from scripts.discovery import generated_competition_read as grade
from scripts.discovery import generated_competition_run as run
from scripts.discovery.assembly_rank_evidence import measurements
from scripts.discovery.far_proposer_grammar import require, sha

GRADE = "0ad5d74f06d057cf993f022c0965ffb202c4221ab96b2e2f7f17c9b38badb86e"
OUT = fit.ROOT / "wrong.json"


def assignment(precursor, family):
    """Maximum cardinality with minimum total log m/z distance. Zero marks absent sign."""
    mz = np.asarray(precursor, float)
    n = len(family)
    require(
        mz.shape == (n, 2) and np.isfinite(mz).all() and (mz >= 0).all() and (mz > 0).any(axis=1).all(),
        "unresolved physical axis",
    )
    presence = mz > 0
    allowed = (family[:, None] != family[None, :]) & (presence[:, None, :] == presence[None, :, :]).all(
        axis=2
    )
    log = np.log(np.where(presence, mz, 1.0))
    gap = np.abs(log[:, None, :] - log[None, :, :]).sum(axis=2) / presence.sum(axis=1)[:, None]
    forbidden = (1 + gap.max()) * (n + 1)
    i, j = linear_sum_assignment(np.where(allowed, gap, forbidden))
    use = allowed[i, j]
    return i[use], j[use]


def components(family, i, j):
    _, ix = np.unique(family, return_inverse=True)
    n = int(ix.max()) + 1
    graph = csr_matrix((np.ones(len(i)), (ix[i], ix[j])), shape=(n, n))
    return connected_components(graph, directed=False)[1][ix[i]]


def plan(scans, family):
    require(scans["spectrum_id"].n_unique() == len(scans), "shared acquisition")
    grouped = scans.partition_by("molecule_id", maintain_order=True)
    n = len(grouped)
    mz = np.zeros((n, 2))
    sizes = np.array(list(map(len, grouped)))
    for q, group in enumerate(grouped):
        for sign, symbol in enumerate(("+", "-")):
            vals = group.filter(pl.col("adduct").str.strip_chars().str.ends_with(symbol))["precursor_mz"]
            if len(vals):
                mz[q, sign] = vals.median()
    i, j = assignment(mz, family)
    linked = components(family, i, j)
    require(len(i) > 0 and len(set(j)) == len(j) and (family[i] != family[j]).all(), "invalid donor")
    gaps = np.abs(mz[i] - mz[j]).max(axis=1)
    match = {
        "assigned": len(i),
        "unmatched": n - len(i),
        "n_scans_equal": int((sizes[i] == sizes[j]).sum()),
        "near": int((gaps <= 5).sum()),
        "gap_median_90_max": np.quantile(gaps, [0.5, 0.9, 1]).tolist(),
        "components": len(np.unique(linked)),
        "largest_component": int(np.bincount(linked).max()),
        "sha256": hashlib.sha256(np.column_stack([i, j]).astype("<i8").tobytes()).hexdigest(),
    }
    print("Physical assignment before loading targets", match, flush=True)
    return grouped, i, j, linked, gaps, match


def cached_keys(menus, targets, truth):
    """Reconstruct the comparison with cache-only skeleton and key membership checks."""
    names = pl.Series("smiles", sorted(set(targets) | set(chain.from_iterable(menus))), dtype=pl.String)
    sk = dict(chem.Skeletons().held(names).iter_rows())
    require(len(sk) == len(names) and all(sk.values()), "missing approved skeleton")
    possible = []
    cross = []
    for row, t in zip(menus, targets, strict=True):
        tagged = [sk[s] for s in [*row, t]]
        possible.extend(s for s in [*row, t] if tagged.count(sk[s]) > 1)
        cross.append([s for s in row if sk[s] == sk[t]])
    asked = pl.Series("smiles", sorted(set(possible)), dtype=pl.String)
    keys = {s: b.decode("ascii") for s, b in chem.MetricKeys().held(asked).iter_rows()}
    require(
        len(keys) == len(asked) and all(len(k) == 14 for k in keys.values()),
        "missing approved comparison key",
    )
    hits = 0
    for subset, t, y in zip(cross, targets, truth, strict=True):
        require(keys.get(t, y) == y, "target differs")
        hits += int(any(keys[s] == y for s in subset))
    audit = {"possible": len(possible), "shared_target_skeleton": sum(bool(a) for a in cross), "exact": hits}
    return [[keys.get(s) for s in row] for row in menus], audit


def physical(names, tags, obs, target, y, graphs, beta, raw=None):
    measurements_ = measurements(obs)
    target_score = model.design([target], graphs, measurements_) @ beta.T
    if raw is None:
        raw = model.design(names, graphs, measurements_) @ beta.T
    correct, common, keys, values = grade.augmented(
        names, tags, np.ones(len(names), bool), raw, target, y, target_score[0]
    )
    return np.array(
        [
            judge.metrics(scores, correct, common, keys)["rr"]
            for scores in grade.policies(None, values).values()
        ]
    )


def summarize(right, wrong, groups, family, near):
    output = {}
    for label, keep in [("all", np.ones(len(groups), bool)), ("within5", near)]:
        if not keep.any():
            output[label] = None
            continue
        result = {}
        contrasts = dict(zip(model.MODELS, zip(right.T, wrong.T, strict=True), strict=True))
        contrasts["matched"] = (right[:, 1] - right[:, 0], wrong[:, 1] - wrong[:, 0])
        contrasts["expanded_vs_measured"] = (right[:, 2] - right[:, 0], wrong[:, 2] - wrong[:, 0])
        for k, (u, v) in contrasts.items():
            delta = u[keep] - v[keep]
            result[k] = {
                "right": float(u[keep].mean()),
                "wrong": float(v[keep].mean()),
                "wrong_linked": judge.paired(v[keep], groups[keep]),
                "family": judge.paired(delta, family[keep]),
                "linked": judge.paired(delta, groups[keep]),
            }
        output[label] = result
    return output


def control():
    views, scans, graphs, beta, masks, r = run.lock(grade.ISSUE)
    family = r.family[masks["held"]]
    groups, i, j, linked, gaps, match = plan(scans, family)
    doc = json.loads(checked(grade.OUT, GRADE).read_bytes())
    require(
        doc["issue"] == grade.ISSUE and doc["source"][Path(grade.__file__).name] == sha(Path(grade.__file__)),
        "grade drift",
    )
    table = bank.load(fit.BANK)[3]
    targets, truth = grade.target_graphs(graphs, r, masks, table)
    menus = views["real"]["names"].to_list()
    tags, audit = cached_keys(menus, targets, truth)
    require(audit["exact"] == doc["support"]["available"] == 0, "reach mismatch")
    right = np.stack(
        [
            physical(row, keys, obs, t, y, graphs, beta, raw)
            for row, keys, obs, t, y, raw in zip(
                menus, tags, groups, targets, truth, views["real"]["logits"].to_list(), strict=True
            )
        ]
    )
    for name, rr in zip(model.MODELS, right.T, strict=True):
        require(
            abs(rr.mean() - doc["scores"]["real"]["conditional"][name]["rr"]) < 1e-12, "changed factual grade"
        )
    wrong = np.stack(
        [
            physical(menus[a], tags[a], groups[b], targets[a], truth[a], graphs, beta)
            for a, b in zip(i, j, strict=True)
        ]
    )
    require(np.array_equal(right[i, -1], wrong[:, -1]), "spectrum changed unconditioned control")
    result = summarize(right[i], wrong, linked, family[i], gaps <= 5)
    return {"assignment": match, "audit": audit, "contrast": result}


if __name__ == "__main__":
    scope = usage.Scope()
    require(not OUT.exists(), "existing falsification")
    with threadpool_limits(1):
        report = control()
    report.update(grade=GRADE, source=sha(Path(__file__)), usage=scope.report(), process=usage.process())
    receipt.write(OUT, report)
    print(sha(OUT), report)
