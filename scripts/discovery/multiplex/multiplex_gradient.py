"""Schur complement measurement of transfer from uncertain chemistry."""

from __future__ import annotations

import json
from time import process_time

import numpy as np
from scipy import linalg, sparse

from casmi import usage
from scripts.discovery import multiplex_evidence as evidence
from scripts.discovery import multiplex_release as release
from scripts.discovery.prospective_frame import require, sha

OUTPUT = evidence.OUTPUT.with_name("gradient.json")
ASSAY = "6ee2b026867ec6b5c868e886daf3d83b65ceffff0809273b17b0fb8793b6b24e"
RIDGE = 0.1
ARMS = ("single", "centroid", "shared", "repeat", "swapped")


def normalized(matrix):
    norm = np.linalg.norm(matrix, axis=1)
    return matrix / np.where(norm > 0, norm, 1)[:, None]


def directions(x):
    """One row per acquisition in all conditions, with fractional label multiplicity."""
    mean = np.empty((len(x.ions), x.bits.shape[1] * 8), np.float32)
    for start in range(0, len(mean), 256):
        stop = min(len(mean), start + 256)
        block = x.label_offsets[start : stop + 1]
        bits = x.bits[x.labels[block[0] : block[-1]]]
        values = normalized(np.unpackbits(bits, axis=1).astype(np.float32))
        mean[start:stop] = np.add.reduceat(values, block[:-1] - block[0], axis=0) / np.diff(block)[:, None]
    shared = np.bitwise_and.reduceat(x.bits[x.labels], x.label_offsets[:-1], axis=0)
    common = normalized(np.unpackbits(shared, axis=1).astype(np.float32))
    return normalized(mean), common, mean


def kernel(x):
    matrix = sparse.csr_matrix((x.values, x.indices, x.indptr), shape=(len(x.ions), 65536))[:, :49152]
    matrix = matrix.astype(np.float64)
    sums = matrix.multiply(matrix).sum(1).A1
    require((sums > 0).all(), "unmeasured recipient products")
    matrix.data *= np.repeat(1 / np.sqrt(sums), np.diff(matrix.indptr))
    result = (matrix @ matrix.T).toarray()
    result *= result
    require(np.isfinite(result).all() and np.allclose(result.diagonal(), 1), "invalid observation kernel")
    return result


def scramble(carrier, size, mass):
    """A stable permutation among nearest-mass donors, determined without labels."""
    ids = np.arange(len(carrier))
    order = np.lexsort((ids, mass, size, carrier))
    divisions = np.flatnonzero((np.diff(carrier[order]) != 0) | (np.diff(size[order]) != 0)) + 1
    out = ids.copy()
    for rows in np.split(order, divisions):
        if len(rows) < 2:
            continue
        if len(rows) % 2:
            out[rows[-3:]] = np.roll(rows[-3:], 1)
            rows = rows[:-3]
        out[rows[::2]] = rows[1::2]
        out[rows[1::2]] = rows[::2]
    require(
        np.array_equal(ids, np.sort(out))
        and np.array_equal(carrier, carrier[out])
        and np.array_equal(size, size[out]),
        "invalid spectral exchange",
    )
    return out


def factor(system, shift):
    work = np.array(system, dtype=np.float64, order="F", copy=True)
    work[np.diag_indices(len(work))] += shift
    return linalg.cho_factor(work, lower=True, overwrite_a=True, check_finite=False)


def apply(system, rhs):
    return linalg.cho_solve(system, rhs, check_finite=False)


def coefficients(k, single, extra, pairs, size, ridge):
    """Compute prediction-difference weights before observing any structural targets."""
    require(len(single) and len(extra) and len(pairs) and ridge > 0, "empty assay")
    test = np.unique(pairs)
    all_ids = np.r_[single, extra, test]
    require(
        len(all_ids) == len(np.unique(all_ids)) and np.all(size[single] == 1) and np.all(size[extra] > 1),
        "overlapping acquisition roles",
    )
    diff = k[pairs[:, 0]] - k[pairs[:, 1]]
    a = factor(k[np.ix_(single, single)], ridge)
    b = k[np.ix_(single, extra)]
    base = apply(a, diff[:, single].T)
    conditional = apply(a, b)
    innovation = diff[:, extra].T - b.T @ base
    schur = k[np.ix_(extra, extra)] - b.T @ conditional
    weak = apply(factor(schur, ridge), innovation)
    repeated = apply(factor(schur, ridge / size[extra]), innovation)
    return base.T, (base - conditional @ weak).T, weak.T, (base - conditional @ repeated).T, repeated.T


def predictions(k, single, extra, pairs, size, y, perm, ridge=RIDGE):
    """Only the requested donor columns enter fitting or multiplication."""
    centroid, common, mean = y
    base, single_w, weak, single_repeat, repeat = coefficients(k, single, extra, pairs, size, ridge)
    target = centroid[single]
    first = base @ target
    adjusted = single_w @ target
    return dict(
        single=first,
        centroid=adjusted + weak @ centroid[extra],
        shared=adjusted + weak @ common[extra],
        repeat=single_repeat @ target + repeat @ mean[extra],
        swapped=adjusted + weak @ centroid[extra[perm]],
    )


def grade(values, length, units):
    answer = {}
    wins = {k: (v > 1e-9) + 0.5 * (np.abs(v) <= 1e-9) for k, v in values.items()}
    for name, raw in values.items():
        delta = raw - values["single"]
        diff = wins[name] - wins["single"]
        versus = raw - values["swapped"]
        answer[name] = dict(
            energy=float(raw.mean()),
            energy_se=evidence.uncertainty(raw, units),
            gain=float(delta.mean()),
            gain_se=evidence.uncertainty(delta, units),
            above_swap=float(versus.mean()),
            above_swap_se=evidence.uncertainty(versus, units),
            wins=float(wins[name].mean()),
            wins_se=evidence.uncertainty(wins[name], units),
            win_gain=float(diff.mean()),
            win_gain_se=evidence.uncertainty(diff, units),
            improved=int((diff > 0).sum()),
            regressed=int((diff < 0).sum()),
            incremental_norm=float(length[name].mean()),
        )
    return dict(pairs=len(units), units=len(np.unique(units)), arms=answer)


def run(scope):
    require(not OUTPUT.exists() and sha(evidence.OUTPUT) == ASSAY, "assay already published or changed")
    x = release.load()
    k = kernel(x)
    y = directions(x)
    all_pairs = evidence.reciprocal(x, np.ones(len(x.ions), bool))
    query = all_pairs[:, 0]
    assignment = x.fold[query]
    require(
        len(query) == 128
        and (x.width[query] == 1).sum() == 87
        and np.array_equal(assignment, x.fold[all_pairs[:, 1]]),
        "incomplete paired analysis",
    )
    values = {name: np.full(len(query), np.nan) for name in ARMS}
    length = {name: np.full(len(query), np.nan) for name in ARMS}
    folds = []
    for fold in range(release.source.FOLDS):
        started = process_time()
        train, receivers = x.sets(fold)
        valid = assignment == fold
        pair = all_pairs[valid]
        require(np.isin(pair, receivers).all(), "wrong assigned chemistry")
        extra = train[x.width[train] > 1]
        single = train[x.width[train] == 1]
        carrier = x.ions[extra, 0, 6]
        mass = x.ions[extra, 0, 2]
        perm = scramble(carrier, x.width[extra], mass)
        forecast = predictions(k, single, extra, pair, x.width, y, perm)
        # Join recipient labels only after acquiring the full set of fitted contrasts.
        held = y[0][pair[:, 0]] - y[0][pair[:, 1]]
        for name, estimate in forecast.items():
            values[name][valid] = 0.5 * np.einsum("ij,ij->i", estimate, held)
            length[name][valid] = np.linalg.norm(estimate - forecast["single"], axis=1)
        changed = x.units[extra[perm]] != x.units[extra]
        same = (x.formula[x.first[extra[perm]]] == x.formula[x.first[extra]]).all(1)
        stats = dict(
            fold=fold,
            query_pairs=len(pair),
            singles=len(single),
            weak=len(extra),
            other_units=int(changed.sum()),
            same_formula=int(same.sum()),
            unchanged=int((extra[perm] == extra).sum()),
            median_mass_gap=float(np.median(np.abs(mass[perm] - mass))),
            cpu=process_time() - started,
        )
        folds.append(stats)
        if fold == 0:
            print("First fold", stats, usage.process(), flush=True)
    require(all(np.isfinite(v).all() for v in values.values()), "missing held pair")
    result = {}
    for name, group in dict(
        all=query >= 0, primary=x.width[query] == 1, ambiguous=x.width[query] > 1
    ).items():
        result[name] = grade(
            {a: values[a][group] for a in ARMS}, {a: length[a][group] for a in ARMS}, x.units[query[group]]
        )
    doc = dict(
        role="isolated_multiplex_diagnostic",
        allow_inference=False,
        allow_promotion=False,
        allow_protected_comparison=False,
        approval=release.MEASURED,
        audit=release.AUDIT,
        assay=ASSAY,
        code=sha(__file__),
        evidence=sha(evidence.__file__),
        ridge=RIDGE,
        result=result,
        folds=folds,
        empty_intersection=int((~y[1].any(1)).sum()),
        process=usage.process(),
        cost=scope.report(),
    )
    with OUTPUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUTPUT), result["primary"], usage.process())


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(scope.report())
