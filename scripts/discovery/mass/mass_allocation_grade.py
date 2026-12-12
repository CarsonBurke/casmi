"""Pair changes in m/z lookup support with two separately trained RR effects."""

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import mass_allocation, mass_grid, mass_spectra
from scripts.discovery.refit_model_data import require


def grade(pin, owners):
    from scripts.discovery import mass_grade as g

    root = g.issuer.ROOT / "grade"
    z = g.lab.prior.entry(root / "grade.json", pin)
    path = root / "counts.i32"
    require(
        z["arms"] == list(g.ARMS)
        and z["evaluator"] == g.lab.data.digest(g.__file__)
        and z["answers"] == g.catalogue_replay.ANSWER_SHA
        and z["allow_promotion"] is False
        and z["inputs"]["mass_fit"] == mass_spectra.FIT
        and z["inputs"]["mass_receiver"] == mass_spectra.RECEIVER
        and z["inputs"]["grid"] == mass_grid.PIN
        and z["payload_shapes"]["counts"] == [2, 18038, 4, 2]
        and not path.is_symlink()
        and g.lab.data.digest(path) == z["counts"],
        "unexpected grade inputs",
    )
    bank, _ = g.catalogue_replay.open_bank(z["catalogue"])
    answers, _, family = g.catalogue_replay.receiver(bank)
    require(np.array_equal(owners, bank.owners), "wrong measurement role")
    x = np.fromfile(path, "<i4").reshape(2, 18038, 4, 2)[0]
    rr = g.lab.frozen.credit(*x.reshape(-1, 2).T).reshape(18038, 4, 3)[:, :, 0]
    means = [z["cells"]["all"]["scores"][key]["rr25"] for key in g.ARMS]
    require(
        np.all(rr[answers < 0] == 0) and np.allclose(rr.mean(axis=0), means, rtol=0, atol=1e-12),
        "changed RR population",
    )
    return rr, family


def effects(totals):
    # Last dimension counts owners, sum of mass - Structure and sum of joint - anchor.
    rates = totals[..., 1:] / totals[..., :1]
    return np.concatenate((rates, rates[..., 1:2, :] - rates[..., :1, :]), axis=-2)


def summarize(rare, rr, family, draws=4096):
    n = len(family)
    require(rare.shape == (2, n) and rr.shape == (n, 4) and n >= 8, "wrong axes")
    delta = rr[:, [1, 3]] - rr[:, [0, 2]]
    axes = np.array([rare[0], rare[1], rare[0] - rare[1]])
    order = np.argsort(axes, kind="stable")
    rows = np.stack((order[:, : n // 4], order[:, -(n // 4) :]), axis=1)
    _, groups = np.unique(family, return_inverse=True)
    k = groups.max() + 1
    sums = np.zeros((k, 3, 2, 3))
    for i in range(3):
        for j in range(2):
            sel = rows[i, j]
            sums[:, i, j, 0] = np.bincount(groups[sel], minlength=k)
            for d in range(2):
                sums[:, i, j, d + 1] = np.bincount(groups[sel], weights=delta[sel, d], minlength=k)
    point = effects(sums.sum(axis=0))
    rng = np.random.default_rng(38015)
    samples = np.empty((draws, *point.shape))
    for a in range(0, draws, 64):
        m = min(64, draws - a)
        pick = rng.integers(k, size=(m, k)) + np.arange(m)[:, None] * k
        weight = np.bincount(pick.ravel(), minlength=m * k).reshape(m, k).astype(float)
        samples[a : a + m] = effects((weight @ sums.reshape(k, -1)).reshape(m, 3, 2, 3))
    require(np.isfinite(samples).all(), "empty resampled stratum")
    sd = samples.std(axis=0, ddof=1)
    z = np.divide(abs(samples - point), sd, where=sd > 1e-14, out=np.zeros_like(samples))
    radius = sd * np.quantile(z.max(axis=(1, 2, 3)), 0.95)
    return dict(
        axes=["original", "mass", "decrease"],
        cuts=np.take_along_axis(axes, order[:, [n // 4 - 1, -(n // 4)]], axis=1).tolist(),
        strata=["bottom", "top", "top-bottom"],
        effects=["mass-structure", "joint-anchor"],
        n=n // 4,
        samples=draws,
        result=np.stack((point, point - radius, point + radius), axis=-1).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result, owners, rare = mass_allocation.run()
        print(json.dumps(result, allow_nan=False), flush=True)
        report = summarize(rare, *grade(args.grade, owners))
    print(json.dumps(dict(paired=report, usage=usage.process(), scope=scope.report()), allow_nan=False))
