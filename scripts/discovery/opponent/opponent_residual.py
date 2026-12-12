"""Falsification controls for source detection without consulting any answers."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import opponent_contrast as c
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = c.ROOT


def history_keys(x):
    menu, _, order = c.data.source("history")
    require(np.array_equal(order, x.order) and np.array_equal(menu.owners, x.owner), "different leaderboard")
    for name, pin in rank.KEY_TABLES.items():
        require(rank.catalogue.sha(rank.catalogue.ISO / f"{name}.npy") == pin, "changed sparse keys")
    col = np.zeros((len(x.owner), 3), int)
    col[:, 1] = 1
    ids = c.select(x, 2)[0]
    col[ids, 2] = c.nominate(x, ids)["balanced"]
    rows = np.take_along_axis(menu.sid, np.take_along_axis(order, col, 1), 1)
    ok = rows >= 0
    distinct, inverse = np.unique(rows[ok], return_inverse=True)
    known, _, cold = rank.catalogue._keys(distinct)
    words = np.zeros(col.shape, "S14")
    words[ok] = known[inverse]
    return words, dict(requested=len(distinct), cold=cold, sha=sha(words))


def w1_keys(x):
    base = c.data.one.c
    owners, rows, _, loc, _ = base.menus.literal(("score", "mk"))
    require(np.array_equal(owners, x.owner), "different owners")
    score = rows["score"].to_numpy()
    key = rows["mk"].to_numpy().astype("S14")
    owner = loc[0]
    tie = rows["ik14"].to_numpy().astype("S14")
    order = base.ordered(owner, key, tie, score)
    proof = c.read_receipt(base.ROOT / "w1.json", c.data.one.PINS["w1"])["input_hashes"]["v13"]
    require(proof == [sha(score), sha(owner[order]), sha(key[order])], "different winner")
    start = np.r_[0, np.bincount(owner[order], minlength=len(owners)).cumsum()[:-1]]
    words = np.zeros((len(owners), 2), "S14")
    valid = x.valid[:, :2]
    words[valid] = key[order[(start[:, None] + np.arange(2))[valid]]]
    return words


def discriminate(a, b):
    n = len(a)
    if n < 30:
        return dict(n=n)
    x = np.concatenate((a, b))
    y = np.repeat([0, 1], n)
    fold = np.tile(c.folds(n), 2)
    scores = np.zeros(2 * n)
    for k in range(5):
        check = fold == k
        net = c.HistGradientBoostingClassifier(
            max_iter=40,
            max_leaf_nodes=7,
            min_samples_leaf=15,
            learning_rate=0.10,
            l2_regularization=2,
            class_weight="balanced",
            early_stopping=False,
            random_state=109,
        )
        net.fit(x[~check], y[~check])
        scores[check] = net.decision_function(x[check])
    return dict(
        n=n,
        auc=c.roc_auc_score(y, scores),
        wins=float((1 + np.sign(scores[n:] - scores[:n]).mean()) * 0.5),
        stats=c.summary(a, b),
    )


def paired(a, b, i, j):
    chosen = c.nominate(a, i)["balanced"] if len(i) else np.empty(0, int)
    return dict(
        original=discriminate(a.pair[i, 1], b.pair[j, 1]),
        balanced=discriminate(a.pair[i, chosen], b.pair[j, 1]),
    )


def run():
    panels = {role: c.read(role) for role in c.PINS}
    panels.update(w1=c.exposed("w1"), np500=c.exposed("np500"))
    db, v13, fit = (panels[k] for k in ("history", "w1", "fit"))
    keys, source = history_keys(db)
    other = w1_keys(v13)
    require(np.array_equal(db.owner, v13.owner), "unpaired spectra")
    both = db.same[:, 1] & v13.same[:, 1]
    known = (keys != b"").all(1)
    same = both & known & (keys[:, 0] == other[:, 0])
    distinct = same & (keys[:, 0] != keys[:, 1]) & (keys[:, 0] != keys[:, 2])
    ids = np.flatnonzero(distinct)
    source.update(
        both=int(both.sum()),
        known=int((both & known).sum()),
        same=int(same.sum()),
        different_rivals=int(distinct.sum()),
        equal_second=int((keys[ids, 1] == other[ids, 1]).sum()),
        equal_balanced=int((keys[ids, 2] == other[ids, 1]).sum()),
    )
    tiny = {}
    for role, a in panels.items():
        cur = a.pair[..., 4:8]
        small = (cur > 0) & (cur < 1e-8)
        tiny[role] = dict(top_two=int(small[:, 1].any(1).sum()), slots=int(small.any(2).sum()))
        cur[small] = 0
    ix = np.flatnonzero(both)
    reports = dict(same_lead=paired(db, v13, ids, ids), same_spectra=paired(db, v13, ix, ix))
    f = c.select(fit, 2)[0]
    for role, b in panels.items():
        if b is fit:
            continue
        j = c.select(b, 2)[0]
        u, v, _ = c.match(fit.context[f], b.context[j])
        reports[role] = paired(fit, b, f[u], j[v])
    print(source, tiny, flush=True)
    for role, stats in reports.items():
        print(
            role,
            [(k, v["n"], v.get("auc"), v.get("stats", {}).get("delta", [])[:2]) for k, v in stats.items()],
        )
    return dict(source=source, residual=reports, tiny=tiny)


if __name__ == "__main__":
    code = list(map(digest, (__file__, c.__file__, rank.catalogue.__file__)))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
        require(code == list(map(digest, (__file__, c.__file__, rank.catalogue.__file__))), "code drift")
    c.data.IO.publish(
        ROOT / "residual.json",
        scope,
        **result,
        code=code,
        db=c.PINS,
        v13=c.head.PINS,
        allow_training=False,
        allow_evaluation=False,
    )
