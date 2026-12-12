"""Independent reconstruction of the fixed Direct physical and pooled logits.

No scorer, answer file, training fit, or origin-specific eligibility enters this
module. Only finite score support constrains a row. Work on measured scans and
frozen drawing slots throughout.
"""

from __future__ import annotations

import numpy as np

MODEL = ("raw", "conditional", "shared")
MIXES = ("pool", "conditional_only", "residual", "by_origin", "independent", "clear_pool", "library_pool")
DIRECT = ("direct_clear", "direct_library")
TOL = 1e-11


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_close(actual, expected, name):
    require(
        actual.shape == expected.shape and np.array_equal(np.isnan(actual), np.isnan(expected)),
        f"{name} support drift",
    )
    error = float(np.max(np.abs(actual[np.isfinite(expected)] - expected[np.isfinite(expected)]), initial=0))
    require(np.all(np.isfinite(expected) | np.isnan(expected)) and error <= TOL, f"{name} drift {error}")
    return error


def _groups(data, indices, split):
    if not indices.size:
        return indices, indices, indices
    owner, formula = data["owner"][indices], data["formula_id"][indices]
    fields = [owner, formula]
    if split:
        fields.append(data["generated"][indices])
    order = np.lexsort(fields[::-1])
    boundaries = np.logical_or.reduce([np.diff(values[order]) != 0 for values in fields])
    start = np.r_[0, 1 + np.flatnonzero(boundaries)]
    return indices[order], start, np.diff(np.r_[start, len(order)])


def _reweight(logits, incumbent, start, counts):
    # Use extended-precision sums as an independent reference for normalization
    # at temperature 1. Shift by a within-group maximum before exponentiation.
    def partition(values):
        peak = np.maximum.reduceat(values, start)
        scaled = np.exp(values - np.repeat(peak, counts))
        return peak + np.log(np.add.reduceat(scaled, start))

    shift = partition(incumbent) - partition(logits)
    return (logits + np.repeat(shift, counts)).astype(np.float64)


def expected(data, prior, model, support):
    """Project each published treatment from first principles, selecting rows before arithmetic."""
    n = len(data["owner"])
    require(support.shape == (n,) and support.dtype == bool, "wrong score support")
    answer = {k: np.full(n, np.nan) for k in (*MIXES, *DIRECT)}
    active = np.flatnonzero(support)
    if not active.size:
        return answer
    for name in DIRECT:
        answer[name][active] = prior[name][active]
    for split in (False, True):
        rows, start, counts = _groups(data, active, split)
        d, clear, library = (prior[k][rows].astype(np.longdouble) for k in ("direct", *DIRECT))
        p, s = (model[k][rows].astype(np.longdouble) for k in ("conditional", "shared"))
        require(all(np.isfinite(a).all() for a in (d, p, s, clear, library)), "nonfinite supported evidence")
        recipes = (
            {"by_origin": (d, (d + p) / 2)}
            if split
            else {
                "pool": (d, (d + p) / 2),
                "conditional_only": (d, p),
                "residual": (d, d + (p - s)),
                "independent": (d, d + p),
                "clear_pool": (clear, (clear + p) / 2),
                "library_pool": (library, (library + p) / 2),
            }
        )
        singles = start[counts == 1]
        for name, (incumbent, values) in recipes.items():
            x = _reweight(values, incumbent, start, counts)
            x[singles] = incumbent[singles]
            answer[name][rows] = x
    return answer


def order_changes(owner, a, b):
    """Count strict reversals of adjacent slots ordered by owner then a. Ignore ties in either."""
    take = np.lexsort((b, a, owner))
    left, right = take[:-1], take[1:]
    flips = (owner[left] == owner[right]) & (a[left] < a[right]) & (b[left] > b[right])
    return int(np.unique(owner[left[flips]]).size)


def check_combined(data, prior, model, actual):
    active = np.diff(data["slot_off"]) > 0
    signatures = expected(data, prior, model, active)
    require(actual.keys() == signatures.keys(), "unexpected combined menu")
    results = {}
    for name, signed in signatures.items():
        x = actual[name]
        require(x.dtype == np.float64, "wrong score precision")
        error = check_close(x, signed, name)
        flips = order_changes(data["owner"][active], signed[active], x[active])
        require(flips == 0, f"{name} changed the order within {flips} owners")
        if name in DIRECT:
            require(np.array_equal(x[active], signed[active]), "Direct control drift")
        rows, start, counts = _groups(data, np.flatnonzero(active), name == "by_origin")
        key = {"clear_pool": "direct_clear", "library_pool": "direct_library"}.get(name, "direct")
        baseline = prior[key][rows] if name in MIXES else signed[rows]
        singleton = start[counts == 1]
        require(np.array_equal(x[rows[singleton]], baseline[singleton]), f"{name} changed singletons")
        mass = check_close(
            np.logaddexp.reduceat(x[rows], start), np.logaddexp.reduceat(baseline, start), name + " log mass"
        )
        results[name] = dict(
            max_error=error, owner_reversals=flips, log_mass_error=mass, singletons=len(singleton)
        )
    return results


def check_geometry(data):
    """Check all scan × drawing pairs and their inverse, without the original scheduler."""
    ids, rows = data["scan_ids"], data["rows"]
    start, owner, graph = data["start"], data["owner"], data["mol_rows"]
    scan_owner, instance = data["scan_owner"], data["slot_instance"]
    count = np.diff(data["slot_off"])
    require(
        start[0] == 0
        and (np.diff(start) > 0).all()
        and start[-1] < len(owner)
        and np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(owner)]))),
        "invalid owner boundaries",
    )
    require(
        ids.shape == rows.shape
        and (ids >= 0).all()
        and (ids < len(scan_owner)).all()
        and (rows >= 0).all()
        and (np.diff(ids) >= 0).all()
        and (np.diff(rows)[np.diff(ids) == 0] > 0).all()
        and data["slot_off"][0] == 0
        and data["slot_off"][-1] == len(instance)
        and (instance >= 0).all()
        and (instance < len(ids)).all()
        and (np.bincount(instance, minlength=len(ids)) > 0).all(),
        "invalid or unused physical keys",
    )
    total = np.bincount(scan_owner, minlength=len(start))
    require(np.array_equal(count, np.where(graph < 0, 0, total[owner])), "incomplete acquisition coverage")
    slots = np.repeat(np.arange(len(owner)), count)
    selected = ids[instance]
    require(
        np.array_equal(scan_owner[selected], owner[slots])
        and np.array_equal(rows[instance], graph[slots])
        and (np.diff(selected)[np.diff(slots) == 0] > 0).all(),
        "wrong acquisition or duplicate slot vote",
    )
    lengths = np.diff(data["off"])
    require(
        data["off"][0] == 0
        and lengths.shape == ids.shape
        and ((lengths >= 0) & (lengths <= 48)).all()
        and np.all(np.diff(lengths)[np.diff(ids) == 0] == 0),
        "different selected peaks within scan",
    )


def _scan_ranges(ids):
    return np.r_[0, 1 + np.flatnonzero(np.diff(ids)), len(ids)]


def centered(ids, values):
    if not len(ids):
        return values.copy()
    cuts = _scan_ranges(ids)
    return values - np.repeat(np.add.reduceat(values, cuts[:-1]) / np.diff(cuts), np.diff(cuts))


def slot_mean(data, values):
    size = np.diff(data["slot_off"])
    slots = np.repeat(np.arange(len(size)), size)
    sums = np.bincount(slots, weights=values[data["slot_instance"]], minlength=len(size))
    return np.divide(sums, size, out=np.full(len(size), np.nan), where=size > 0)


def potentials(ids, edges, allowed=None):
    """Project signed upper triangles independently as (A - A.T) @ ones / n.

    Optional vertex deletion is only for post-issue dependence diagnostics.
    """
    if allowed is not None:
        require(allowed.dtype == np.bool_ and allowed.shape == ids.shape, "bad physical mask")
    cuts = _scan_ranges(ids)
    counts = np.diff(cuts)
    require(
        edges.shape == (int((counts * (counts - 1) // 2).sum()),) and np.isfinite(edges).all(), "edge count"
    )
    potential = np.full(len(ids), np.nan)
    upper = {n: np.triu_indices(n, 1) for n in np.unique(counts)}
    offset = 0
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        left, right = upper[b - a]
        selected = np.arange(a, b) if allowed is None else a + np.flatnonzero(allowed[a:b])
        block = edges[offset : offset + len(left)]
        offset += len(left)
        if len(selected):
            m = np.zeros((b - a, b - a))
            m[left, right] = block
            sub = m if len(selected) == b - a else m[np.ix_(selected - a, selected - a)]
            potential[selected] = (sub - sub.T).mean(axis=1)
    return potential


def check_physical(data, arrays, scores, likelihood, package):
    ids = data["scan_ids"]
    beta = np.asarray(package["beta"])
    shared = np.array([not k.startswith("conditional.unique.") for k in package["columns"]])
    basis, raw = arrays["basis"], arrays["forward"]
    n = np.bincount(ids)[ids]
    require(
        set(scores) == set(MODEL)
        and basis.shape == (len(ids), len(beta))
        and beta.shape == shared.shape == (100,)
        and np.isfinite(basis).all()
        and (np.abs(basis).max(axis=1) <= 8 * (n - 1) / n + TOL).all(),
        "invalid physical basis or menu",
    )
    zsum = np.add.reduceat(basis, _scan_ranges(ids)[:-1])
    require(np.abs(zsum).max() < TOL, "uncentered physical basis")
    g = centered(ids, likelihood.astype(float))
    conditional = potentials(ids, arrays["edges"])
    estimates = {
        "raw": g,
        "conditional": conditional,
        "shared": g + np.einsum("ij,j->i", basis, beta * shared),
    }
    return dict(
        calibrated=check_close(conditional, g + np.einsum("ij,j->i", basis, beta), "signed projection"),
        centered=check_close(raw, g, "raw projection"),
        scores={k: check_close(scores[k], slot_mean(data, v), k) for k, v in estimates.items()},
    )
