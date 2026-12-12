"""Retrospective support bounds on two exposed panels. No inference policy."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import biosynthesis_grade as grade
from scripts.discovery.biosynthesis_inputs import ROLES, ROOT, checked
from scripts.discovery.refit_model_data import digest, require, sha

OUTPUT = ROOT.parent / "discovery_biosynthesis_support_20261212"
ISSUE = "44c8b32bca3e9536d095849fa64d923a3daf74865d48c45689cd96e07fb11f71"
PINS = {
    "history": "bad22d656d8df189c5059e48d6d0f84cce43450ef75ce41fae7dcd885ad78830",
    "prospective": "53a9e6d49a778692d7da0ca53594a09bcf2776885b4edab785db4117448c4a56",
}


@njit(cache=True)
def classes(sites, index, same, slot):
    """Exact equality of sorted packed atom states. Include all padding."""
    keys = np.empty((len(sites), 48), np.uint32)
    ready = np.zeros(len(sites), np.bool_)
    out = np.zeros_like(same)
    for i in range(len(slot)):
        if slot[i] >= same.shape[1]:
            continue
        for j in range(same.shape[1]):
            if not same[i, j]:
                continue
            p = index[i, j]
            if not ready[p]:
                for a in range(48):
                    h = 0
                    for k in range(4):
                        h = h * 256 + sites[p, a, k]
                    keys[p, a] = h
                keys[p].sort()
                ready[p] = True
        for j in range(same.shape[1]):
            if same[i, j]:
                out[i, j] = np.array_equal(keys[index[i, j]], keys[index[i, slot[i]]])
    return out


def transfer(z, mask, slot):
    pos = np.flatnonzero(mask.any(1))
    at = slot[pos]
    require(mask[pos, at].all(), "missing target")
    masked = np.where(mask[pos], z[pos], -np.inf)
    best = masked.argmax(1)
    swap = z.copy()
    swap[pos, at] = z[pos, best]
    swap[pos, best] = z[pos, at]
    merge = z.copy()
    merge[mask] = -1e5
    merge[pos, at] = np.logaddexp.reduce(masked, axis=1)
    require(
        np.allclose(np.logaddexp.reduce(z, axis=1), np.logaddexp.reduce(merge, axis=1), rtol=0, atol=1e-10),
        "changed probability",
    )
    return swap, merge


def run(role):
    old = json.loads(checked(ROOT / f"{role}.json", PINS[role]).read_bytes())
    doc = json.loads(checked(ROOT / "prices.json", ISSUE).read_bytes())
    require(old["input"] == ISSUE and old["grader"] == digest(grade.__file__), "wrong receipt")
    labels, _, _ = grade.reference.attach(role, doc["owners"][role])
    require(sha(labels.family) == old["family"] and sha(labels.truth_key) == old["truth"], "crossed truths")
    cols, binding = grade.issue.fit.read("held")
    require(binding["owners"] == doc["owners"] and binding["price"] == grade.reference.PIN, "crossed menus")
    m = SimpleNamespace(**{k: cols[f"{role}_{k}"] for k in ("sid", "groups", "positions")})
    slot = grade.observed_transfer_grade.target_slots(m, labels)
    i = np.arange(len(slot))
    at = np.minimum(slot, m.sid.shape[1] - 1)
    same = (m.sid >= 0) & (m.groups == m.groups[i, at, None]) & (slot[:, None] < m.sid.shape[1])
    index = np.searchsorted(cols["sid"], m.sid)
    require(np.array_equal(cols["sid"][index], m.sid), "wrong geometry")
    atoms = classes(cols["sites"], index, same, slot)
    close, bridge = grade.pairs(index, cols["sites"], same, slot)
    require(not (bridge & ~atoms).any(), "exchange changed site inventory")
    bridge[i, at] = same[i, at]
    with np.load(checked(ROOT / "prices.npz", doc["scores"]), allow_pickle=False) as f:
        heads = {k: f[f"{role}_{k}"] for k in ("scalar", "position", "retrieved")}
    z = heads["scalar"].astype(np.float64)
    require(np.array_equal(z, cols[f"{role}_score"]), "wrong scalar")
    prices = dict(scalar=z)
    counts = {}
    for name, mask in dict(bridge=bridge, atoms=atoms, close=close, formula=same).items():
        prices[name + "_swap"], prices[name + "_merge"] = transfer(z, mask, slot)
        pair = mask.copy()
        pair[i, at] = False
        if name in ("bridge", "close"):
            require(pair.sum() == old["pairwise"][name]["pairs"], "changed witness")
        ambiguous = pair & (np.abs(z - z[i, at, None]) <= 2)
        n = ambiguous.sum(1)
        use = n > 0

        def accuracy(x, ambiguous, use, n):
            t = x[i, at, None]
            score = (x < t) + 0.5 * (x == t)
            return float(np.mean((score * ambiguous).sum(1)[use] / n[use])) if use.any() else None

        counts[name] = dict(
            owners=int(pair.any(1).sum()),
            pairs=int(pair.sum()),
            near=int(use.sum()),
            near_pairs=int(n.sum()),
            accuracy={k: accuracy(x, ambiguous, use, n) for k, x in heads.items()},
        )
    scores = {k: grade.observed_transfer_grade.outcome(m, slot, x)["rr"] for k, x in prices.items()}
    require(all(np.all(x >= scores["scalar"] - 1e-12) for x in scores.values()), "negative ceiling")
    pairs = [(k, "scalar") for k in list(scores)[1:]]
    points, ci = grade.common.intervals(role, labels.family, labels.cells, scores, pairs)
    require(abs(points["scalar"] - old["points"]["scalar"]) < 1e-12, "wrong control")
    cells = grade.reference.report.previous.baseline.strata(labels)
    strata = {
        k: {a: float(x[use].mean()) for a, x in scores.items()} for k, use in cells.items() if use.any()
    }
    return dict(
        points=points, intervals=ci, counts=counts, strata=strata, prior=PINS[role], code=digest(__file__)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        data = run(args.role)
        data.update(scope=scope.report(), process=usage.process())
        OUTPUT.mkdir(exist_ok=True)
        path = OUTPUT / f"{args.role}.json"
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
        print(digest(path), data["points"], data["scope"], data["process"])
