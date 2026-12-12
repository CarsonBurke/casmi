"""Likelihood accounting for opposed candidate drawings on one measurement.

Differences are A minus B. Compare on centered terms only within one
acquisition. No priors, labels or endpoint identities are used in any score.
"""

from __future__ import annotations

import numpy as np

ABSENCE = 0.2
FLOOR = np.exp(-6.0)
RAW_TERMS = (
    "conditional_intensity",
    "matched_level",
    "gaussian",
    "one_sided",
    "remaining_selected",
    "outside",
    "absence",
    "rounding",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_global(scores):
    """Check the archived relation in double precision with float32 source tables."""
    require(scores.ndim == 2 and scores.shape[1] == 4 and np.isfinite(scores).all(), "global axes")
    raw, obs, unmatched, smooth = scores.astype(float).T
    require(((unmatched >= 0) & (unmatched <= 1)).all(), "invalid unmatched probability")
    relation = np.max(abs(raw - obs - ABSENCE * smooth))
    # Invert the floor, avoiding log(1-u) when float32 unmatched mass rounded to one.
    matched = np.exp(smooth) * (1 + FLOOR) - FLOOR
    floor = np.max(abs(1 - matched - unmatched))
    require(max(floor, relation) < 1e-5, "physical scale mismatch")
    return dict(n=len(scores), max_fwd=float(relation), max_mass=float(floor))


def shared_logs(post, peak_ll, log_p, log_matched):
    """Exact log-mixture divided difference on common support.

    peak_ll + log(posterior) is log(signal including gate).
    Subtract log p to isolate the effective mass density and a gate factor
    shared by both alternatives. Small floating discrepancies between noise
    gates, or nearly equal inputs, remain explicit in the residual channel.
    """

    def delta(x):
        return x[:, 0] - x[:, 1]

    require(
        post.shape == peak_ll.shape == log_p.shape == log_matched.shape
        and post.ndim == 2
        and post.shape[1] == 2
        and (post > 0).all()
        and (post <= 1).all(),
        "positive common support only",
    )
    ds = delta(peak_ll + np.log(post))
    slope = np.divide(delta(peak_ll), ds, out=post.mean(axis=1), where=abs(ds) > 1e-5)
    slope = slope.clip(0, 1)
    dp = delta(log_p)
    dm = delta(log_matched)
    return slope * (dp - dm), slope * dm, slope * (ds - dp)


def difference(x):
    return x[:, 0] - x[:, 1]


def components(a, g, row):
    """Unpack a block of paired peak and global observations into additive margins."""
    require(
        a.shape == (len(row), 2, 16)
        and g.shape == (len(g), 2, 4)
        and (row >= 0).all()
        and (row < len(g)).all()
        and np.isfinite(a).all()
        and np.isfinite(g).all(),
        "bad peak or scan axes",
    )
    require(np.array_equal(a[:, :, 14:], g[row, :, 1::-1]), "peaks and scans differ")
    post = a[:, :, 1].astype(float)
    ll = a[:, :, 3].astype(float)
    p = a[:, :, 4].astype(float)
    w = a[:, :, 7].astype(float)
    require(
        np.allclose(w[:, 0], w[:, 1], atol=1e-6, rtol=1e-5)
        and ((w >= 0) & (w <= 1.00001)).all()
        and ((post >= 0) & (post <= 1)).all(),
        "not one measured spectrum",
    )
    weight = w.mean(axis=1)
    matched = (a[:, :, 0] == 1) & (p > 0)
    m = 1.0 - g[:, :, 2].astype(float)
    common = matched.all(axis=1) & (weight > 0)
    reliable = (
        common
        & (post > 0).all(axis=1)
        & (p > np.exp(-39.99)).all(axis=1)
        & (p < 0.999989).all(axis=1)
        & (m[row] > 1e-5).all(axis=1)
    )
    one = matched.sum(axis=1) == 1

    def total(v, mask=slice(None)):
        return np.bincount(row[mask], weights=v, minlength=len(g)).astype(float, copy=False)

    terms = shared_logs(post[reliable], ll[reliable], np.log(p[reliable]), np.log(m[row[reliable]]))
    ci, level, density = (total(x * weight[reliable], reliable) for x in terms)
    all_selected = total(difference(w * ll))
    one_support = total(weight * one * difference(ll))
    raw, observed, _, smooth = difference(g.astype(float)).T
    absence = ABSENCE * smooth
    signed = dict(
        conditional_intensity=ci,
        matched_level=level,
        gaussian=density,
        one_sided=one_support,
        remaining_selected=all_selected - one_support - ci - level - density,
        outside=observed - all_selected,
        absence=absence,
        rounding=raw - observed - absence,
    )
    require(
        tuple(signed) == RAW_TERMS and np.allclose(sum(signed.values()), raw, atol=1e-10, rtol=0),
        "incomplete marginal decomposition",
    )
    intensity_magnitude = total(abs(terms[0]) * weight[reliable], reliable)
    # d log mixture / d log item intensity at fixed other terms equals its posterior.
    # This is local sensitivity before simplex renormalization, not a model-parameter gradient.
    sensitivity = total((w * post).mean(axis=1))
    return dict(
        raw=raw,
        **signed,
        selected=all_selected,
        selected_weight=total(weight),
        shared_weight=total(weight * common),
        one_sided_weight=total(weight * one),
        unresolved_shared_weight=total(weight * (common & ~reliable)),
        abs_conditional=intensity_magnitude,
        abs_conditional_log_ratio=total(
            abs(difference(np.log(p[reliable] / m[row[reliable]]))) * weight[reliable], reliable
        ),
        abs_gaussian=total(abs(terms[2]) * weight[reliable], reliable),
        selected_gradient=sensitivity,
        shared_gradient=total((w * post).mean(axis=1) * common),
        absence_gradient=(ABSENCE * m / (m + FLOOR)).mean(axis=1),
        first_matched=m[:, 0],
        second_matched=m[:, 1],
        first_observed=g[:, 0, 1].astype(float),
        second_observed=g[:, 1, 1].astype(float),
    )


def opponents(start, scores):
    """Fixed order statistics on the same observed scan. Exclude width-two examples."""
    n = np.diff(start)
    require(
        start[0] == 0 and start[-1] == len(scores) and np.all(n > 0) and np.isfinite(scores).all(),
        "invalid slate layout",
    )
    order = np.lexsort((-scores, np.repeat(np.arange(len(n)), n)))
    use = np.flatnonzero(n >= 4)
    ranks = start[use, None] + np.column_stack(
        (np.zeros_like(use), np.ones_like(use), np.full_like(use, 2), n[use] // 2)
    )
    a, b, c, middle = order[ranks].T
    return use, {
        "top": np.column_stack((a, b)),
        "next": np.column_stack((b, c)),
        "middle": np.column_stack((a, middle)),
    }


def margins(data, pairs):
    """Gather only opposed candidate measurements, preserving empty slots and ion order."""
    off = data["ion_off"]
    require(
        pairs.ndim == 2
        and pairs.shape[1] == 2
        and len(pairs) > 0
        and pairs.min() >= 0
        and pairs.max() + 1 < len(off)
        and np.all(pairs[:, 0] != pairs[:, 1]),
        "invalid pairs",
    )
    groups = np.searchsorted(data["start"][1:], pairs, side="right")
    require((groups[:, 0] == groups[:, 1]).all(), "cross-acquisition pair")
    output = {}
    for i in range(0, len(pairs), 1024):
        block = pairs[i : i + 1024]
        lengths = off[block + 1] - off[block]
        require((lengths[:, 0] == lengths[:, 1]).all() and (lengths >= 0).all(), "different peak counts")
        sizes = lengths[:, 0]
        row = np.repeat(np.arange(len(block)), sizes)
        local = np.arange(len(row)) - (sizes.cumsum() - sizes)[row]
        index = off[block[row]] + local[:, None]
        chunk = components(data["obs"][index], data["global"][block], row)
        for key, values in chunk.items():
            if key not in output:
                output[key] = np.empty(len(pairs))
            output[key][i : i + len(block)] = values
    return output


def learned(x, raw, model):
    """Exact terms of the fixed complete-choice fit, plus its original design scaling."""
    from scripts.v34.nomination_model import design

    require(x.shape == (len(raw), 108), "unknown nomination basis")
    scale, beta = map(np.asarray, (model["scale"], model["beta"]))
    z = design(x, scale)
    y = z * beta
    block = y[:, 4:104].reshape(len(y), 2, 2, 25)
    effects = dict(
        global_correction=y[:, :4].sum(axis=1),
        detection_correction=block[:, :, :, :13].sum(axis=(1, 2, 3)),
        relative_correction=block[:, :, :, 13:23].sum(axis=(1, 2, 3)),
        rivalry_correction=block[:, :, :, 23:].sum(axis=(1, 2, 3)),
        cosine_correction=y[:, 104:].sum(axis=1),
    )
    scores = raw + z @ beta
    require(
        np.allclose(scores, raw + sum(effects.values()), atol=1e-11, rtol=0), "incomplete learned attribution"
    )
    return dict(complete=scores, **effects)


def quantiles(x):
    valid = x[np.isfinite(x)]
    return np.quantile(valid, [0.1, 0.5, 0.9]).tolist() if len(valid) else []


def summary(data, selector):
    if not selector.any():
        return {"n": 0}
    values = {k: v[selector] for k, v in data.items()}
    denom = values["raw"].sum()
    return dict(
        n=int(selector.sum()),
        average={k: float(x.mean()) for k, x in values.items()},
        q10_50_90={k: quantiles(x) for k, x in values.items()},
        absolute={k: float(abs(x).mean()) for k, x in values.items()},
        fraction={k: float(values[k].sum() / denom) for k in RAW_TERMS} if denom else {},
        switched=int((values["complete"] < 0).sum()),
        tied=int((values["raw"] == 0).sum()),
    )
