"""Diagnostic source classification of unordered rival pairs. No answer access."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_literal_issue as literal
from scripts.discovery import head_contest_grade as head
from scripts.discovery import opponent_pairs as data
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = data.ROOT
PINS = dict(
    history="0cebc2a578d24652543614c479f2c576c42879899dfc32f4c67c12a7d7c39d44",
    prospective="1c17f33c1b35a763fe63d0ddad2e3fcedc60a7607c9fe66937bac5d61cc105e5",
    fit="8f46d42a9a709a93c98982bb9fe973068f6e9e3299fca6ec9f380b1c573f735e",
)
ALLOWED = (
    "member",
    "same",
    "valid",
    "bridges",
    "environment",
    "side",
    "exclusive",
    "lost",
    "strong",
    "opposed",
    "shared",
    "changed",
    "changed_strong",
)
FIELDS = ("acquisition", "structure", "events", "pair", "all")


def read(name):
    d = read_receipt(ROOT / (name + ".json"), PINS[name])
    require(
        d["role"] == name
        and d["program"] == digest(data.__file__)
        and not d["promotion"]
        and tuple(d["names"]) == data.NAMES
        and tuple(d["context"]) == data.CONTEXT
        and d["reference"] == digest(data.one.__file__),
        "changed pair tape",
    )
    return data.IO.load(ROOT / (name + ".npz"), d["payload"])


def exposed(name):
    # Head-contest stores labels too. Access only signed pre-label fields, never its grader.
    d = read_receipt(data.one.ROOT / (name + ".json"), head.PINS[name])
    path = data.one.ROOT / (name + ".npz")
    require(d["program"] == digest(data.one.__file__) and digest(path) == d["sha256"], "changed v13")
    with np.load(path, allow_pickle=False) as tape:
        x = {k: tape[k] for k in ALLOWED}
    require(all(sha(v) == d["pins"][k] for k, v in x.items()), "changed pregrade fields")
    if name == "w1":
        raw = data.one.scans.load("history")
        ids = np.arange(len(raw.owners))
    else:
        files = read_receipt(literal.data.ROOT / "inputs.json", literal.INPUT)["files"]
        raw = data.IO.load(literal.data.ROOT / (name + ".npz"), files[name])
        ids = raw.owners.argsort()
    env = np.stack([data.context(raw, i) for i in ids])
    require(len(env) == len(x["valid"]), "measurement alignment")
    return SimpleNamespace(
        owner=raw.owners[ids],
        pair=data.symmetric(x),
        context=env,
        valid=x["valid"],
        same=x["same"] & x["valid"],
        member=x["member"],
    )


def select(x, prefix, route=None):
    """Every decision selects at most one unordered pair per owner."""
    pairs = x.same[:, 1:prefix] & x.valid[:, :1]
    ids = np.flatnonzero(pairs.any(1))
    index = 1 + pairs[ids].argmax(1)
    if route:
        members = x.member[ids, 0].astype(int) + x.member[ids, index]
        ids, index = ids[members == route], index[members == route]
    return ids, index


def nominate(x, ids):
    a = x.pair[ids]
    good = x.same[ids].copy()
    good[:, 0] = False
    require(good.any(1).all(), "no rival")
    structural = 0.5 * (a[..., 0] + a[..., 1])
    balanced = structural - a[..., 6] - 0.04 * np.log1p(np.arange(a.shape[1]))
    return {
        k: np.where(good, v, -np.inf).argmax(1)
        for k, v in dict(closest=structural, shared=a[..., 4], changed=a[..., 5], balanced=balanced).items()
    }


def match(fit, target):
    """Without replacement, tightest eligible match first. No chemistry outcomes."""
    both = np.concatenate((fit, target))
    both[:, 2:5] = np.log1p(both[:, 2:5])
    scale = both[: len(fit)].std(0).clip(0.01)
    f, t = np.split(both / scale, [len(fit)])
    dist, idx = cKDTree(f).query(t, k=min(64, len(f)), distance_upper_bound=1.25)
    used = set()
    rows = []
    for j in dist[:, 0].argsort(kind="stable"):
        for i, d in zip(idx[j], dist[j], strict=True):
            if not np.isfinite(d):
                break
            if i not in used:
                rows.append((i, j))
                used.add(i)
                break
    ii, jj = np.array(rows).T
    balance = dict(
        before=(t.mean(0) - f.mean(0)).tolist(),
        after=(t[jj] - f[ii]).mean(0).tolist(),
        distance=float(np.linalg.norm(t[jj] - f[ii], axis=1).mean()),
    )
    return ii, jj, balance


def columns(pairs, context):
    return dict(
        acquisition=context,
        structure=pairs[:, :4],
        events=pairs[:, 4:],
        pair=pairs,
        all=np.column_stack((context, pairs)),
    )


def folds(n):
    return np.random.default_rng(84213).permutation(n) % 5


def summary(a, b):
    x = (b - a).astype(float)
    return dict(delta=x.mean(0).tolist(), se=(x.std(0, ddof=1) / np.sqrt(len(x))).tolist())


def compare(left, right, selection, mode, route=None, try_moves=True):
    f, i = select(left, selection)
    r, j = select(right, selection, route)
    out = dict(before=[len(f), len(r)])
    if mode == "matched":
        fi, ri, balance = match(left.context[f], right.context[r])
        out["balance"] = balance
    elif mode == "paired":
        require(np.array_equal(left.owner, right.owner), "owner mismatch")
        _, fi, ri = np.intersect1d(f, r, return_indices=True)
        require(np.array_equal(left.context[f[fi]], right.context[r[ri]]), "different measurement")
    else:
        fi, ri = np.arange(len(f)), np.arange(len(r))
    f, i, r, j = f[fi], i[fi], r[ri], j[ri]
    m, n = len(f), len(r)
    out["n"] = [m, n]
    if min(m, n) < 30:
        return out
    a, b = left.pair[f, i], right.pair[r, j]
    out.update(left=a.mean(0).tolist(), right=b.mean(0).tolist())
    paired = mode != "raw"
    if paired:
        out["paired"] = summary(a, b)
    x = columns(np.concatenate((a, b)), np.concatenate((left.context[f], right.context[r])))
    y = np.r_[np.zeros(m), np.ones(n)]
    fold = np.r_[folds(m), folds(n)] if paired else folds(m + n)
    choices = nominate(left, f) if try_moves else {}
    auc, wins = {}, {}
    for name in FIELDS:
        features = x[name]
        p = np.zeros(len(y))
        swaps = {k: np.zeros(m) for k in choices} if name == "pair" else {}
        for k in range(5):
            test = fold == k
            net = HistGradientBoostingClassifier(
                max_iter=40,
                max_leaf_nodes=7,
                min_samples_leaf=15,
                learning_rate=0.10,
                l2_regularization=2,
                class_weight="balanced",
                early_stopping=False,
                random_state=109,
            ).fit(features[~test], y[~test])
            p[test] = net.decision_function(features[test])
            for rule, s in swaps.items():
                idx = test[:m]
                s[idx] = net.decision_function(left.pair[f[idx], choices[rule][idx]])
        auc[name] = float(roc_auc_score(y, p))
        if paired:
            credit = (p[m:] > p[:m]).astype(float) + 0.5 * (p[m:] == p[:m])
            wins[name] = [float(credit.mean()), float(credit.std(ddof=1) / np.sqrt(n))]
        if swaps:
            out["moves"] = {
                key: dict(
                    auc=float(roc_auc_score(y, np.r_[q, p[m:]])),
                    change=float((expit(q) - expit(p[:m])).mean()),
                    rank=float((choices[key] + 1).mean()),
                    same=float((choices[key] == i).mean()),
                    profile=left.pair[f, choices[key]].mean(0).tolist(),
                )
                for key, q in swaps.items()
            }
    out.update(auc=auc, wins=wins)
    return out


def main(scope):
    code = digest(__file__)
    panels = {k: read(k) for k in PINS}
    panels.update({k: exposed(k) for k in head.PINS})
    census = {}
    for k, x in panels.items():
        i, j = select(x, 2)
        any15 = select(x, 15)[0]
        census[k] = dict(
            all=len(x.owner),
            second=len(i),
            same15=len(any15),
            mean=x.pair[i, j].mean(0).tolist(),
            acquisition=x.context[i].mean(0).tolist(),
        )
        if hasattr(x, "member"):
            census[k]["member_count"] = np.bincount(
                x.member[i, 0].astype(int) + x.member[i, j], minlength=3
            ).tolist()
    report = {}

    def evaluate(a, b, depth, mode, route=None):
        key = f"{a}-{b}-{depth}-{mode}-{route}"
        d = compare(panels[a], panels[b], depth, mode, route, try_moves=mode != "raw")
        report[key] = d
        print(key, d["n"], d.get("auc"), d.get("wins", {}).get("pair"), flush=True)

    for b in ("history", "prospective", "w1", "h1", "np500"):
        for mode in ("raw", "matched"):
            evaluate("fit", b, 2, mode)
    for depth in (2, 15):
        evaluate("history", "w1", depth, "paired")
        if depth > 2:
            for b in head.PINS:
                evaluate("fit", b, depth, "matched")
    for route in (1, 2):
        evaluate("fit", "w1", 2, "matched", route)
        evaluate("history", "w1", 2, "paired", route)
    require(code == digest(__file__), "changed diagnostic")
    data.IO.publish(
        ROOT / "contrast.json",
        scope,
        code=code,
        db=PINS,
        exposed=head.PINS,
        context=data.CONTEXT,
        names=data.NAMES,
        census=census,
        reports=report,
        allow_training=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
