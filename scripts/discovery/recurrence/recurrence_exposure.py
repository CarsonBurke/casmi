"""Exposure-stratified paired decisions on already issued TRAIN grades."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    recurrence_spectra,
    refit_spectra,
)
from scripts.discovery.energy_moments_issue import roles
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.discovery.round_grade import frozen

NAMES = ("recurrent", "ce", "adduct")


def exposures(original, projected):
    require(
        all(
            np.array_equal(getattr(original, k), getattr(projected, k))
            for k in ("owners", "owner_offsets", "scan")
        ),
        "changed owner or measurement axes",
    )
    before = np.add.reduceat((original.indices < 49152).astype(np.int32), original.indptr[:-1])
    j = projected.indices
    points = projected.indptr[:-1]
    after = np.add.reduceat((j < 49152).astype(np.int32), points)
    require((after >= before).all(), "dropped fine support")
    ce = np.logical_or.reduceat((j >= 65536) & (j < 67584), points)
    adduct = np.logical_or.reduceat(j >= 67584, points)
    return np.column_stack((after > before, ce, adduct))


def contrasts(family, flags, delta, draws=4096):
    """Simultaneous family-resampled bands including group differences."""
    _, codes = np.unique(family, return_inverse=True)
    require(
        delta.shape == codes.shape
        and flags.shape == (len(delta), len(NAMES))
        and flags.dtype == bool
        and np.isfinite(delta).all()
        and len(codes)
        and draws > 1,
        "bad sample",
    )
    m = codes.max() + 1
    groups = np.column_stack((flags, ~flags))
    columns = np.column_stack((groups, groups * delta[:, None]))
    totals = np.stack([np.bincount(codes, s) for s in columns.T], axis=1)

    def paired(sums):
        sizes, changes = np.split(sums, 2, axis=-1)
        require((sizes > 0).all(), "empty exposure group")
        means = changes / sizes
        first, second = np.split(means, 2, axis=-1)
        return np.concatenate((first, second, first - second), axis=-1)

    estimate = paired(totals.sum(0))
    samples = np.empty((draws, len(estimate)))
    rng = np.random.default_rng(38015)
    for k in range(0, draws, 64):
        n = min(64, draws - k)
        ix = rng.integers(m, size=(n, m)) + m * np.arange(n)[:, None]
        mult = np.bincount(ix.ravel(), minlength=n * m).reshape(n, m)
        samples[k : k + n] = paired(mult @ totals)
    scale = samples.std(0, ddof=1)
    t = np.divide(abs(samples - estimate), scale, out=np.zeros_like(samples), where=scale > 1e-14)
    radius = scale * np.quantile(t.max(1), 0.95)
    return np.stack((estimate, estimate - radius, estimate + radius), axis=1)


def run(pin):
    root = adaptive_issue.ROOT / "grade"
    grade = read_receipt(root / "grade.json", pin)
    path = root / "counts.i32"
    shape = (2, 18038, 6, 2)
    require(
        grade["control"] == "tower"
        and tuple(grade["arms"]) == adaptive_grade.ARMS
        and adaptive_grade.ARMS[1] == "recurrence"
        and grade["allow_promotion"] is False
        and grade["inputs"]["receiver"] == recurrence_spectra.RECEIVER
        and grade["catalogue"] == catalogue_replay.RECEIPT_SHA
        and grade["evaluator"] == digest(adaptive_grade.__file__)
        and grade["payload_shapes"]["counts"] == list(shape)
        and grade["counts"] == digest(path),
        "unexpected issue",
    )
    current = np.fromfile(path, dtype="<i4").reshape(shape)[0, :, :2].reshape(-1, 2)
    rr = frozen.credit(*current.T)[:, 0].reshape(-1, 2)
    bank = catalogue_replay.load()
    answers, _, family = catalogue_replay.receiver(bank)
    expect = [grade["cells"]["all"]["scores"][label]["rr25"] for label in adaptive_grade.ARMS[:2]]
    require(
        np.allclose(rr.mean(0), expect, rtol=0, atol=1e-12)
        and (answers < 0).sum() == 446
        and not rr[answers < 0].any(),
        "grade or miss drift",
    )
    original = refit_spectra.load().for_fit(roles()["receiver"])
    projected = recurrence_spectra.load_receiver()
    require(np.array_equal(bank.owners, original.owners), "wrong owners")
    flags = exposures(original, projected)
    require(np.array_equal(flags.sum(0), [13018, 16760, 6979]), "changed exposures")
    result = contrasts(family, flags, rr[:, 1] - rr[:, 0]).reshape(3, 3, 3)
    for i, name in enumerate(NAMES):
        print(name, flags[:, i].sum(), result[:, i].round(7).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grade", required=True)
    with usage.Scope() as scope:
        run(p.parse_args().grade)
    print(usage.process(), scope.report())
