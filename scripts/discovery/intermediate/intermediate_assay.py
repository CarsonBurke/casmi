"""Empirical daughter spectra from held-family repetitions of one intermediate."""

from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import intermediate_support as support
from scripts.discovery import reaction_memory_score as scoring
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = support.ROOT
SUPPORT = "0adeb3fb420bed62342f9720db46ed249f0ac9c6cfb80e7c381ed45dfe7c6a8d"
CAP = 16


def questions(x):
    vocab, code, _, strict = support.inventory(x)
    pure = support.isolated(x)
    left = np.flatnonzero(pure & (x.slot == 0))
    right = np.flatnonzero(pure & (x.slot == 1))
    _, a, b = np.intersect1d(x.peak[left], x.peak[right], assume_unique=True, return_indices=True)
    a, b = left[a], right[b]
    require(np.array_equal(x.owner[a], x.owner[b]), "wrong pairing")
    fold = x.fold[x.owner[a]]
    ok = (code[a] != code[b]) & (strict[code[a], fold] >= 2) & (strict[code[b], fold] >= 2)
    a, b = a[ok], b[ok]
    order = np.lexsort((x.peak[a], -x.strength[a], x.owner[a]))
    chosen = order[np.r_[True, np.diff(x.owner[a[order]]) != 0]]
    pairs = np.stack((a[chosen], b[chosen]), axis=1)
    info = support.grade.read_receipt(ROOT / "support.json", SUPPORT)
    check = support.build.archive.load(ROOT / "support.npz", info["payload"])
    require(
        np.array_equal(x.owner[pairs[:, 0]], np.flatnonzero(support.masks(check.fit)["strict_two"][:, 1])),
        "support drift",
    )
    f = x.family[x.owner[left]]
    left = left[np.lexsort((x.peak[left], -x.strength[left], f, code[left]))]
    same = (code[left[1:]] == code[left[:-1]]) & (x.family[x.owner[left[1:]]] == x.family[x.owner[left[:-1]]])
    donor = left[np.r_[True, ~same]]
    offset = np.r_[0, np.bincount(code[donor], minlength=len(vocab)).cumsum()]
    return pairs, code[pairs], donor, offset


@njit(cache=True)
def match(a, b, cut, limit, off, mz, amp, assigned):
    """Lower and higher regions, plus query residual after direct K1/K2 attribution."""
    query_ix, donor_ix = off[a], off[b]
    end, stop = off[a + 1], off[b + 1]

    def weight(k):
        return np.sqrt(amp[k])

    norm = np.zeros((3, 2))
    dot = np.zeros(3)
    for side in (0, 1):
        start, finish = (query_ix, end) if side == 0 else (donor_ix, stop)
        for k in range(start, finish):
            if mz[k] <= cut - 5:
                norm[0, side] += amp[k]
                if side or not assigned[k]:
                    norm[1, side] += amp[k]
            elif cut + 5 <= mz[k] < limit:
                norm[2, side] += amp[k]
    while query_ix < end and donor_ix < stop:
        delta = mz[query_ix] - mz[donor_ix]
        if delta < -0.005:
            query_ix += 1
        elif delta > 0.005:
            donor_ix += 1
        else:
            value = weight(query_ix) * weight(donor_ix)
            if max(mz[query_ix], mz[donor_ix]) <= cut - 5:
                dot[0] += value
                if not assigned[query_ix]:
                    dot[1] += value
            elif min(mz[query_ix], mz[donor_ix]) >= cut + 5 and max(mz[query_ix], mz[donor_ix]) < limit:
                dot[2] += value
            query_ix += 1
            donor_ix += 1
    for k in range(3):
        if dot[k]:
            dot[k] /= np.sqrt(norm[k, 0] * norm[k, 1])
    return dot, norm[:, 0]


@njit(cache=True)
def measure(pairs, codes, donors, offset, fold, owner, scan, mass, pmz, peaks):
    out = np.zeros((len(pairs), 11))
    for i in range(len(pairs)):
        anchor = pairs[i, 0]
        q = scan[anchor]
        charge_mass = mass[anchor]
        held = fold[owner[anchor]]
        chosen = np.empty((2, CAP), np.int64)
        for j in (0, 1):
            key = codes[i, j]
            n = 0
            for d in donors[offset[key] : offset[key + 1]]:
                if fold[owner[d]] == held:
                    continue
                out[i, 8] += 1
                if abs(mass[d] - charge_mass) > 0.025:
                    out[i, 9] += 1
                    continue
                if abs(pmz[scan[d]] - pmz[q]) <= 5:
                    continue
                if n < CAP:
                    chosen[j, n] = scan[d]
                n += 1
            out[i, 6 + j] = n
        count = int(min(CAP, out[i, 6], out[i, 7]))
        if not count:
            continue
        for t in range(count):
            # Both donors contribute the same upper precursor window.
            lim = min(pmz[q], pmz[chosen[0, t]], pmz[chosen[1, t]]) - 5
            for j in (0, 1):
                d = chosen[j, t]
                diff, norm = match(q, d, charge_mass, lim, *peaks)
                out[i, :3] += diff * ((1 - 2 * j) / count)
                out[i, 3:6] += norm / (2 * count)
            if norm[2]:
                out[i, 10] += 1
    return out


def stats(fam, codes, fold, values):
    result = {}
    full, res, upper, lower_mass, res_mass, top_mass, left, right, all_, bad, n = values.T
    valid = np.minimum(left, right) > 0
    both = valid & (res_mass > 0) & (top_mass > 0)
    for label, mask in dict(
        usable=valid,
        has_residual=valid & (res_mass > 0),
        common=both,
        deep=both & (np.minimum(left, right) >= 5),
    ).items():
        d = {}
        for k, v in dict(lower=full, residual=res, upper=upper, counts=left - right).items():
            d[k] = scoring.accuracy(v[mask], fam[mask])
        d["paired"] = scoring.summary((0.5 * (np.sign(res) - np.sign(upper)))[mask], fam[mask])
        result[label] = d
    result["anchor_checks"] = [int(all_.sum()), int(bad.sum())]
    # Reciprocal pairs share two alternative charged signatures and a held donor fold.
    bins = {}
    pairs = []
    for i in np.flatnonzero(valid & (res_mass > 0)):
        a, b = codes[i]
        rev = bins.get((b, a, fold[i]), [])
        other = next((j for j in reversed(rev) if fam[j] != fam[i]), None)
        if other is None:
            bins.setdefault((a, b, fold[i]), []).append(i)
        else:
            rev.remove(other)
            pairs.append((i, other))
    p = np.array(pairs, dtype=int).reshape(-1, 2)
    result["reciprocal"] = {"pairs": len(p)}
    if len(p):
        for label, v in dict(lower=full, residual=res, upper=upper, counts=left - right).items():
            result["reciprocal"][label] = float((0.5 + 0.5 * np.sign(v[p].sum(1))).mean())
    return result


def main(scope):
    x = support.read("fit")
    pairs, codes, donor, off = questions(x)
    data = support.build.memory.physical.load("fit")
    require(
        np.array_equal(data.owners[x.rows], x.owners) and np.array_equal(data.mz[x.peak], x.mass),
        "wrong measurement",
    )
    assigned = np.zeros(len(data.mz), bool)
    assigned[x.peak] = True
    peaks = data.peak_off, data.mz, data.intensity, assigned
    selected = np.unique(x.scan[np.r_[donor, pairs[:, 0]]])
    for s in selected:
        a, b = data.peak_off[s : s + 2]
        require((data.mz[a + 1 : b] >= data.mz[a : b - 1]).all(), "unsorted mass")
    times = {}
    chunks = []
    for lo, hi in ((0, 1), (1, 2048), (2048, len(pairs))):
        start = perf_counter()
        chunks.append(
            measure(pairs[lo:hi], codes[lo:hi], donor, off, x.fold, x.owner, x.scan, x.mass, data.pmz, peaks)
        )
        times[str(hi)] = perf_counter() - start
        print(hi, times[str(hi)], usage.process(), flush=True)
    values = np.concatenate(chunks)
    owner = x.owner[pairs[:, 0]]
    report = stats(x.family[owner], codes, x.fold[owner], values)
    print(report, flush=True)
    payload = support.build.archive.save(
        ROOT / "assay.npz", pairs=pairs, codes=codes, owner=owner, values=values
    )
    support.build.archive.publish(
        ROOT / "assay.json",
        scope,
        program=digest(__file__),
        parent=SUPPORT,
        payload=payload,
        report=report,
        times=times,
        donors=sha(donor),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
