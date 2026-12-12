"""Read only the locked TRAIN trajectory tape. No credit for inserted targets."""

from __future__ import annotations

import json
from io import BytesIO
from math import comb

import numpy as np

from casmi import usage
from casmi.structure.certify import BOND_LABELS
from scripts.discovery import frontier_real as protocol
from scripts.discovery import frontier_real_issue as issue
from scripts.discovery import frontier_real_model as model
from scripts.discovery import frontier_real_search as search
from scripts.discovery import panel_nested, panel_targets
from scripts.discovery.frontier_real import require

RECEIPT = "bb3c2b676a02d0111d07bd47f3ddf2054177ee9ad2b38cabf803e7e8f6604124"
LEVELS = ("literal", "resonance", "skeleton")
CUTS = (1, 5, 25)


def unpad(row):
    ids = row[row >= 0]
    require(np.all(row[len(ids) :] == -1) and np.unique(ids).size == len(ids), "invalid issued ordering")
    return ids


def load(q, owners):
    raw = (issue.ROOT / "receipt.json").read_bytes()
    require(issue.sha(raw) == RECEIPT, "changed issue receipt")
    meta = json.loads(raw)
    require(
        meta["contract"] == issue.contract() and meta["owners"] == issue.sha(owners[q.idx]),
        "changed issuer or roster",
    )
    payload = (issue.ROOT / "draws.npz").read_bytes()
    require(issue.sha(payload) == meta["draws"], "changed slate")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        d = dict(data)
    require(np.array_equal(d["formulas"][d["group"]], q.formulas), "changed inventory projection")
    for group in range(len(d["formulas"])):
        for stage in ("initial", "optima"):
            ids = unpad(d[stage][group])
            require(np.all(d["by_formula"][ids] == group), "foreign graph")
    for stage in ("prior", "spectral"):
        for i, group in enumerate(d["group"]):
            require(np.array_equal(np.sort(unpad(d[stage][i])), unpad(d["optima"][group])), "changed support")
    return d, meta


def recover(key):
    """Read a generated certificate as the graph it encodes, in canonical order."""
    raw = bytes(key)
    require(raw[-1:] == b"!", "truncated key")
    code = np.frombuffer(raw[:-1], "<i4")
    n = int(code[0])
    z = (code[1 : 1 + n] & 255) - 6
    edge, order = divmod(code[1 + n :], BOND_LABELS)
    i, j = divmod(edge, n)
    graph = np.zeros((n, n), np.int8)
    graph[i, j] = graph[j, i] = order
    return z, graph


def replay(d, meta, rows, formulas):
    path = issue.ROOT / "prior.npy"
    if path.exists():
        weights = np.load(path, allow_pickle=False)
    else:
        _, diff, stats = model.examples(rows, formulas)
        require(all(meta["statistics"][k] == v for k, v in stats.items()), "changed prior inputs")
        weights = model.fit(diff)
    require(np.isclose(np.linalg.norm(weights), meta["statistics"]["prior_norm"], rtol=1e-10), "changed fit")
    ids = d["optima"]
    idx = ids[ids >= 0]
    chosen = model.matrix([search.indices(*recover(d["exact"][j])) for j in idx])
    scores = np.full(len(d["exact"]), np.nan)
    scores[idx] = chosen @ weights
    for i, group in enumerate(d["group"]):
        pool = unpad(ids[group])
        got = pool[np.lexsort((d["exact"][pool], -scores[pool]))]
        require(np.array_equal(got, unpad(d["prior"][i])), "prior replay order mismatch")
    if not path.exists():
        with path.open("xb") as f:
            np.save(f, weights, allow_pickle=False)
    return scores, weights, issue.sha(path.read_bytes())


def uniform_hitrate(n, positive, k):
    """Exact probability of >=1 matching drawing among k uniform distinct slots."""
    if not positive:
        return 0.0
    r = min(n, k)
    return 1.0 - comb(n - positive, r) / comb(n, r)


def target(item):
    if item is None:
        return (set(), set(), set()), []
    z, h, charge, g = item
    literal = {model.key(z, g, h, charge)}
    skeleton = {model.key(z, g, skeleton=True)}
    forms = set()
    features = []
    for drawing in model.forms(z, h, charge, g):
        out = np.empty(10 * len(z), np.int32)
        count = search._codes(z, drawing, out)
        if count > 0:
            forms.add(model.key(z, drawing))
            features.append(out[:count])
    return (literal, forms, skeleton), features


def grade_one(d, i, truth, scores, weights):
    answers, features = target(truth)
    group = d["group"][i]
    prior = unpad(d["prior"][i])
    spectral = unpad(d["spectral"][i])
    first = unpad(d["initial"][group])
    result = {
        "state_supported": float(bool(features)),
        "changed_top1": float(bool(len(prior)) and prior[0] != spectral[0]),
    }
    best = np.max(model.matrix(features) @ weights) if features else -np.inf
    for k in CUTS:
        result[f"external_target_above_or_equal_{k}"] = float(
            bool(features) and (len(prior) < k or best >= scores[prior[k - 1]] - 1e-10)
        )
    for label, keys in zip(LEVELS, answers, strict=True):
        values = d["skeleton" if label == "skeleton" else "exact"]
        a = np.array([values[j] in keys for j in prior], bool)
        b = np.array([values[j] in keys for j in spectral], bool)
        result[f"{label}/initial"] = float(any(values[j] in keys for j in first))
        result[f"{label}/issued"] = float(a.any())
        for k in CUTS:
            result[f"{label}/prior_{k}"] = float(a[:k].any())
            result[f"{label}/spectral_{k}"] = float(b[:k].any())
            result[f"{label}/uniform_{k}"] = uniform_hitrate(len(a), int(a.sum()), k)
    return result


def summarize(rows, family, size):
    names = tuple(rows[0])
    scores = {k: np.asarray([r[k] for r in rows], float) for k in names}
    for label in LEVELS:
        pairs = [("issued", "initial")]
        for k in CUTS:
            pairs.extend([(f"prior_{k}", f"uniform_{k}"), (f"spectral_{k}", f"prior_{k}")])
        for a, b in pairs:
            scores[f"{label}/{a}_minus_{b}"] = scores[f"{label}/{a}"] - scores[f"{label}/{b}"]
    _, owner = np.unique(family, return_inverse=True)
    n = int(owner.max()) + 1
    counts = np.random.default_rng(37966).multinomial(n, np.full(n, 1 / n), size=4096)[:, owner]
    w = counts / counts.sum(1, keepdims=True)

    def summary(x):
        lo, hi = np.quantile(w @ x, [0.025, 0.975])
        return dict(hits=float(x.sum()), fraction=float(x.mean()), ci95=[float(lo), float(hi)])

    overall = {k: summary(v) for k, v in scores.items()}
    by_size = {}
    for v in np.unique(size):
        sel = size == v
        by_size[int(v)] = dict(
            n=int(sel.sum()), scores={k: float(x[sel].sum()) for k, x in scores.items() if k in names}
        )
    return dict(n=len(owner), families=n, overall=overall, by_size=by_size)


def main():
    plan, targets = panel_nested.Plan(), panel_targets.load()
    fit, q = protocol.split(plan, targets, train_hi=22, query_hi=14)
    d, meta = load(q, targets.owners)
    scores, weights, weight_sha = replay(d, meta, targets.rows[fit.idx], fit.formulas)
    # No receiving graph row is accessed until every rank has been locked and independently replayed.
    col = model.store_columns()
    rows = [
        grade_one(d, i, model.read(col, row), scores, weights) for i, row in enumerate(targets.rows[q.idx])
    ]
    summary = summarize(rows, targets.family[q.idx], q.formulas[:, (0, 2, 3)].sum(1))
    summary.update(dict(issue=RECEIPT, prior=weight_sha, allow_promotion=False, usage=usage.process()))
    raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    with (issue.ROOT / "grade.json").open("xb") as f:
        f.write(raw)
    print("grade", issue.sha(raw), "prior", weight_sha)
    print("owners", summary["n"], "families", summary["families"])
    for k, v in summary["overall"].items():
        if "_minus_" in k and "_25" not in k:
            continue
        print(k, round(v["hits"], 5), np.round(v["ci95"], 4))
    print(usage.process())


if __name__ == "__main__":
    main()
