"""Held-retriever and served-prefix address spaces, with no evaluation target access."""

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import writer_balanced_inputs as archive
from scripts.discovery.refit_model_data import require


def leading(scores, valid, tie):
    n, w = valid.shape
    require(
        scores.shape == tie.shape == valid.shape and w >= 15 and np.isfinite(scores[valid]).all(),
        "score axis",
    )
    chosen = np.lexsort((tie, -np.where(valid, scores, -np.inf)), axis=1)[:, :15]
    ok = np.take_along_axis(valid, chosen, axis=1)
    return np.where(ok, np.arange(n, dtype=np.int64)[:, None] * w + chosen, -1)


def axes(menu):
    if menu.role == "w1":
        owners, rows, index, loc, shape = inputs.literal(("score",))
        require(
            np.array_equal(menu.owners, owners)
            and np.array_equal(index, menu.sid[loc])
            and shape == menu.valid.shape,
            "different W1",
        )
        scores = np.zeros(shape, np.float64)
        scores[loc] = rows["score"].to_numpy()
        tie = np.zeros(shape, np.int64)
        tie[loc] = rows["ik14"].rank("dense").to_numpy()
    else:
        db, _ = archive.catalogue(menu.role)
        require(
            np.array_equal(menu.sid, db.sid) and np.array_equal(menu.owners, db.owners), "different products"
        )
        scores = db.prices
        tie = menu.sid
    return leading(scores, menu.valid, tie), scores


def gaps(scores, positions):
    terms = np.where(positions >= 0, scores.ravel()[positions], -np.inf)
    ok = np.isfinite(terms[:, -1])
    require(ok.any(), "no complete menus")
    spread = terms[ok, :1] - terms[ok, 1:]
    return dict(
        complete=int(ok.sum()),
        q=np.quantile(spread[:, [0, 3, 13]], [0.1, 0.5, 0.9], axis=0).round(3).tolist(),
    )


def profile():
    menu, y = inputs.fit()
    rows = np.flatnonzero(y.train)
    used = rows[y.target[rows] < 15]
    require(menu.valid[used, y.target[used]].all(), "missing")
    scores = menu.price
    active = menu.valid[used, :15]
    z = np.where(active, scores[used, :15], -np.inf).astype(float)
    z -= z.max(1, keepdims=True)
    w = z[np.arange(len(z)), y.target[used]]
    print("fit", len(used), len(rows), gaps(scores, (rows[:, None] * 128 + np.arange(15))))
    for a in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        print(
            a,
            np.mean(logsumexp(a * z, axis=1) - a * w),
            np.exp(-logsumexp(a * z, axis=1)).mean(),
            (w == 0).mean(),
        )
    del menu, y
    for role, m in dict(inputs.products(), w1=inputs.w1()).items():
        pos, s = axes(m)
        print(role, gaps(s, pos))


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(scope.report(), usage.process())
