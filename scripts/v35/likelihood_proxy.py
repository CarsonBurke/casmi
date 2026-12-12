"""Owner-held regressions from available evidence to archived likelihood, without answers."""

from __future__ import annotations

import numpy as np

PHYSICAL = ("raw", "conditional", "shared", "obs", "unmatched", "smooth", "sum", "maximum")
INVERSE = ("s_ret", "cos", "nb", "agreement", "precision", "recall", "bits")
FEATURES = PHYSICAL + INVERSE
HEADS = {
    "raw": slice(0, 1),
    "physical": slice(0, len(PHYSICAL)),
    "inverse": slice(len(PHYSICAL), None),
    "joint": slice(None),
}
TARGETS = ("ll_E", "log_L_E")
FOLDS = 5


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def shards(owner, known, keys):
    """Hide each known key once. Randomly partition in canonical order, independent of scores."""
    out = np.full(len(owner), -1, dtype=int)
    rng = np.random.default_rng(412)
    ids = np.flatnonzero(known)
    ids = ids[np.lexsort((keys[ids], owner[ids]))]
    for group in np.split(ids, 1 + np.flatnonzero(np.diff(owner[ids]))):
        out[rng.permutation(group)] = np.arange(len(group)) % FOLDS
    return out


def _adapt(z, residual, visible, start):
    """Fit two residual slopes per owner, with four standardized pseudo-observations."""
    local = z * visible[:, None]
    gram = np.add.reduceat(local[:, :, None] * local[:, None, :], start, axis=0)
    cross = np.add.reduceat(local[:, :, None] * residual[:, None, :], start, axis=0)
    return np.linalg.solve(gram + 4 * np.eye(2), cross)


def predict(owner, x, values, visible):
    """Use only visible responses. Each query's intercept comes from its own anchors.

    Global slopes and scales are estimated out of fold. The optional local
    adjustment uses just the held query's observed forward and retrieval
    slopes to adapt to a particular spectrum and its likelihood scale.
    """
    n = len(owner)
    require(n and owner[0] == 0 and np.isin(np.diff(owner), [0, 1]).all(), "owner order")
    require(
        x.shape == (n, len(FEATURES)) and np.isfinite(x).all() and values.shape == (n, len(TARGETS)),
        "unsupported data",
    )
    require(
        visible.dtype == bool and visible.shape == (n,) and np.isfinite(values[visible]).all(),
        "invalid observed targets",
    )
    start = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    counts = np.add.reduceat(visible.astype(int), start)
    require((counts > 0).all(), "owner without a visible anchor")

    def mean(a):
        totals = np.add.reduceat(np.where(visible[:, None], a, 0.0), start, axis=0)
        return (totals / counts[:, None])[owner]

    center = mean(values)
    dx = x - mean(x)
    dy = np.where(visible[:, None], values - center, 0.0)
    result = {"mean": center}
    out = {name: np.empty_like(center) for name in HEADS}
    z = np.empty((n, 2))
    params = {}
    for fold in range(FOLDS):
        held = owner % FOLDS == fold
        train = visible & ~held
        require(train.any(), "empty training fold")
        a = dx[train]
        gram = a.T @ a
        cross = a.T @ dy[train]
        scale = np.sqrt(np.diag(gram) / len(a))
        scale[scale < 1e-10] = 1
        z[held] = (dx[held] / scale)[:, [0, len(PHYSICAL)]]
        params[fold] = {"scale": scale.tolist(), "n": int(train.sum())}
        for name, cols in HEADS.items():
            g = gram[cols, cols] + 0.01 * len(a) * np.diag(scale[cols] ** 2)
            slope = np.linalg.solve(g, cross[cols])
            out[name][held] = dx[held, cols] @ slope
            params[fold][name] = slope.tolist()
    local = _adapt(z, np.where(visible[:, None], dy - out["joint"], 0.0), visible, start)
    out["adapted"] = out["joint"] + np.einsum("ij,ijk->ik", z, local[owner])
    result.update({name: center + delta for name, delta in out.items()})
    require(all(np.isfinite(p).all() for p in result.values()), "nonfinite prediction")
    return result, params


def hide(owner, x, values, known, split):
    """All hidden shards are disjoint. Responses outside the observed mask can be NaN."""
    require(np.all((split < 0) | known), "hidden key without target")
    bank = {}
    for k in np.unique(split[split >= 0]):
        hidden = split == k
        preds, _ = predict(owner, x, values, known & ~hidden)
        for name, p in preds.items():
            if name not in bank:
                bank[name] = np.full_like(p, np.nan)
            bank[name][hidden] = p[hidden]
    return bank


def pairs(owner, formula, known, split):
    """Directed hidden-to-visible comparisons within each replicated slate."""
    ids = np.flatnonzero(known)
    groups = np.split(ids, 1 + np.flatnonzero(np.diff(owner[ids])))
    left = []
    right = []
    for group in groups:
        hidden = group[split[group] >= 0]
        if len(hidden):
            left.append(np.repeat(hidden, len(group)))
            right.append(np.tile(group, len(hidden)))
    i, j = np.concatenate(left), np.concatenate(right)
    keep = split[i] != split[j]
    a, b = i[keep], j[keep]
    return a, b, formula[a] == formula[b]


def _ratio(a, b):
    return float(a / b) if b else None


def _uncertainty(owner, err, ref, correct, total, draws=4096):
    """Paired owner bootstrap of fixed out-of-fold predictions. No refit or label weighting."""
    data = np.column_stack([np.bincount(owner, w) for w in (err**2, ref**2, correct, total)])
    data = data[np.unique(owner)]
    if not len(data) or data[:, 1].sum() == 0 or data[:, 3].sum() == 0:
        return {}
    rng = np.random.default_rng(412)
    chunks = []
    for start in range(0, draws, 128):
        n = min(128, draws - start)
        sample = rng.integers(len(data), size=(n, len(data)))
        sse, base, wins, pairs_n = data[sample].sum(axis=1).T
        good = (base > 0) & (pairs_n > 0)
        chunks.append(np.column_stack((1 - sse[good] / base[good], wins[good] / pairs_n[good])))
    both = np.concatenate(chunks)
    lo, hi = np.quantile(both, [0.025, 0.975], axis=0)
    return dict(draws=len(both), gain=[lo[0], hi[0]], same=[lo[1], hi[1]])


def compare(owner, y, mean, pred, pair, masks, *, bootstrap=False):
    """Error and tie-neutral order preservation, stratified on the hidden endpoint."""
    a, b, same = pair
    true_diff = y[a] - y[b]
    pred_diff = pred[a] - y[b]
    valid = true_diff != 0
    credit = 0.5 + 0.5 * np.sign(pred_diff) * np.sign(true_diff)

    def count(w):
        return np.bincount(a, weights=w, minlength=len(y))

    same_valid = valid & same
    near = valid & (np.abs(true_diff) <= 1)
    counts = {
        label: (count(sel * credit), count(sel))
        for label, sel in (("visible", valid), ("same", same_valid), ("near", near))
    }
    displacement = np.abs(count((np.sign(pred_diff) - np.sign(true_diff)) / 2))
    err, ref = pred - y, mean - y
    result = {}
    for key, mask in masks.items():
        if not mask.any():
            result[key] = {"n": 0}
            continue
        e = err[mask]
        require(np.isfinite(e).all(), "incomplete hidden coverage")
        ratio = _ratio(e @ e, ref[mask] @ ref[mask])
        item = dict(
            n=len(e),
            owners=len(np.unique(owner[mask])),
            bias=float(e.mean()),
            mae=float(np.abs(e).mean()),
            rmse=float(np.mean(e**2) ** 0.5),
            p90=float(np.quantile(abs(e), 0.9)),
            gain=None if ratio is None else 1 - ratio,
            visible_rank_mae=float(displacement[mask].mean()),
        )
        for label, (wins, denom) in counts.items():
            total = denom[mask].sum()
            item[label] = _ratio(wins[mask].sum(), total)
            item[label + "_pairs"] = int(total)
        if bootstrap and key == "all":
            wins, denom = counts["same"]
            item["ci95"] = _uncertainty(owner[mask], e, ref[mask], wins[mask], denom[mask])
        result[key] = item
    return result


def top(owner, known, split, y, pred):
    """Top-likelihood preservation with all keys in the same shard replaced at once.

    Ties receive expected credit for picking any previously winning key.
    Scores of visible keys stay fixed. A correct likelihood leader need not
    be the correct molecule.
    """
    start = np.r_[0, 1 + np.flatnonzero(np.diff(owner))]
    actual = known & (y == np.maximum.reduceat(np.where(known, y, -np.inf), start)[owner])
    total = saved = hidden = retained = 0
    for k in np.unique(split[split >= 0]):
        selected = split == k
        active = np.logical_or.reduceat(selected, start)
        score = np.where(selected, pred, np.where(known, y, -np.inf))
        leader = known & (score == np.maximum.reduceat(score, start)[owner])
        matches = np.add.reduceat((leader & actual).astype(int), start)
        credit = matches / np.add.reduceat(leader.astype(int), start)
        touched = np.logical_or.reduceat(selected & actual, start)
        saved += credit[active].sum()
        retained += credit[touched].sum()
        total += active.sum()
        hidden += touched.sum()
    return dict(
        cases=int(total),
        preserved=_ratio(saved, total),
        hidden_leaders=int(hidden),
        preserved_if_hidden=_ratio(retained, hidden),
    )
