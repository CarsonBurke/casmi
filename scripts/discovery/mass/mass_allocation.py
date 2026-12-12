"""Measure cross-role lookup exposure using only the two signed m/z projections."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import fit_projection, mass_spectra, panel_nested, refit_spectra
from scripts.discovery.refit_model_data import require

WIDTH = 32768


@dataclass(frozen=True, slots=True)
class Exposure:
    count: np.ndarray
    power: np.ndarray
    square: np.ndarray
    probability: np.ndarray
    rare: np.ndarray | None = None

    def effective(self):
        return np.divide(
            np.square(self.power, dtype=np.float64),
            self.square,
            out=np.zeros_like(self.power, dtype=np.float64),
            where=self.count > 0,
        )


def histogram(x, support=None, *, block=4096):
    """One mass draw per uniformly sampled owner. FIT updates use the actual channel power."""
    count = np.zeros(WIDTH, np.int64)
    power, square, probability = np.zeros((3, WIDTH))
    n = len(x.owners)
    low = None if support is None else support.effective() <= 16 + 1e-9
    rare = None if low is None else np.empty(n)
    for start in range(0, n, block):
        edges = x.indptr[start : min(start + block, n) + 1]
        sl = slice(edges[0], edges[-1])
        index = x.indices[sl]
        keep = index < WIDTH
        degree = np.add.reduceat(keep, edges[:-1] - edges[0], dtype=np.int32)
        require(np.all((degree > 0) & (degree <= 128)), "invalid fine mass occupancy")
        tokens = index[keep]
        p = np.square(x.values[sl][keep], dtype=np.float64)
        starts = np.r_[0, degree[:-1].cumsum()]
        sums = np.add.reduceat(p, starts)
        if low is not None:
            rare[start : start + block] = np.add.reduceat(p * low[tokens], starts) / sums
        count += np.bincount(tokens, minlength=WIDTH)
        power += np.bincount(tokens, weights=p, minlength=WIDTH)
        square += np.bincount(tokens, weights=p * p, minlength=WIDTH)
        probability += np.bincount(tokens, weights=p / np.repeat(sums, degree), minlength=WIDTH)
    probability /= n
    require(abs(probability.sum() - 1.0) < 1e-10, "incomplete owner power")
    return Exposure(count, power, square, probability, rare)


def summarize(fit, receiver):
    c = fit.count
    power = receiver.probability
    eff = fit.effective()
    require((eff <= c + 1e-7).all(), "effective count exceeds opportunities")
    return dict(
        fit_occupied=int(np.count_nonzero(c)),
        receiver_occupied=int(np.count_nonzero(receiver.count)),
        receiver_only=int(np.count_nonzero((c == 0) & (receiver.count > 0))),
        never=float(power[c == 0].sum()),
        one_four=float(power[(c > 0) & (c <= 4)].sum()),
        five_sixteen=float(power[(c > 4) & (c <= 16)].sum()),
        effective_le4=float(power[eff <= 4 + 1e-9].sum()),
        effective_le16=float(power[eff <= 16 + 1e-9].sum()),
        collision=float(fit.probability @ power),
    )


def aligned(original, rows, load, supports=(None, None)):
    baseline = original.for_fit(rows)
    axes = baseline.owners, baseline.owner_offsets, baseline.scan
    before = histogram(baseline, supports[0])
    del baseline
    adaptive = load()
    require(
        all(
            np.array_equal(a, b)
            for a, b in zip(axes, (adaptive.owners, adaptive.owner_offsets, adaptive.scan), strict=True)
        ),
        "mismatched role projections",
    )
    return (before, histogram(adaptive, supports[1])), adaptive.owners


def run():
    original = refit_spectra.load()
    fit, _ = aligned(original, fit_projection.fit_rows(), mass_spectra.load_fit)
    receiver, ids = aligned(original, panel_nested.Plan().rows(0), mass_spectra.load_receiver, fit)
    result = {key: summarize(f, r) for key, f, r in zip(("original", "mass"), fit, receiver, strict=True)}
    for key, obs in zip(result, receiver, strict=True):
        require(abs(result[key]["effective_le16"] - obs.rare.mean()) < 1e-10, "receiver weights differ")
    return result, ids, np.stack([x.rare for x in receiver])


if __name__ == "__main__":
    with usage.Scope() as scope:
        output, _, _ = run()
    print(json.dumps(dict(output=output, usage=usage.process(), scope=scope.report()), allow_nan=False))
