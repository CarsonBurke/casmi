"""Bound gradient bias at a given catalogue checkpoint without stochastic resampling."""

import math

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay, rotation_exposure, rotation_grade_issue
from scripts.discovery.refit_model_data import require

ISSUE = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"


def bounds(target, rival, rest, n, *, draws=32):
    """Expected pressure for this rival: exhaustive, ordinary interval, corrected interval, expansion."""
    require(target > 0 and rival > 0 and rest >= 0 and n > 0 and draws > 1, "invalid competing mass")
    full = rival / (target + rival + rest)
    if n <= draws:
        return full, full, full, full, full, 1.0
    w = n / draws
    # Jensen applied to 1/s and exp(-.5*(log s + log d)), both convex.
    s_min = target + w * rival
    s_mean = s_min + w * (draws - 1) * rest / (n - 1)
    d_min, d_mean = target + rival, target + rival + rest
    return (
        full,
        rival / s_mean,
        rival / s_min,
        rival / math.sqrt(s_mean * d_mean),
        rival / math.sqrt(s_min * d_min),
        w,
    )


def audit(row, answer):
    require(0 <= answer < len(row) and np.isfinite(row).all(), "missing target")
    if len(row) == 1:
        return (0.0,) * 5 + (1.0,)
    mass = np.exp(row.astype(float) - row.max())
    target, mass[answer] = mass[answer], 0.0
    j = int(np.argmax(mass))
    rival, mass[j] = mass[j], 0.0
    return bounds(target, rival, float(mass.sum()), len(row) - 1)


def summary(values):
    full, old_lo, old_hi, new_lo, new_hi, expansion = values.T
    x = np.stack((old_lo, old_hi, new_lo, new_hi))
    return dict(
        n=len(full),
        mean_full=float(full.mean()),
        fraction=(x.sum(1) / full.sum()).tolist(),
        certified_increase=float((new_lo > old_hi).mean()),
        second_min=(expansion * x[[0, 2]] ** 2).mean(1).tolist(),
        second_max=(expansion * x[[1, 3]] ** 2).mean(1).tolist(),
    )


def population():
    """Return the authenticated rot_pair score tape and exact witnesses on 38231."""
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    proof = rotation_grade_issue.binding(
        FIT, rotation_grade_issue.ROUND, rotation_grade_issue.ROUND_FIT, bank, layout
    )
    require(proof["arms"] == ["rot_catalogue", "rot_pair"], "unexpected order")
    tape = rotation_grade_issue.fixed.open_prices(rotation_grade_issue.ISSUE, ISSUE, proof)
    credit = rotation_exposure.read_grade()[:, -1]
    answer = catalogue_replay.answers(bank)
    present = answer >= 0
    width = np.diff(layout.scores)
    require(len(credit) == len(answer) == 18038 and present.sum() == 17592, "unexpected census")
    return bank, layout, tape[1], credit, answer, present, width


def run():
    bank, layout, tape, credit, answer, present, width = population()
    results = np.zeros((len(answer), 6))
    for i in np.flatnonzero(present):
        row = tape[layout.scores[i] : layout.scores[i + 1]]
        results[i] = audit(row, answer[i] - bank.off[bank.group[i]])
    axes = dict(all=present, wide=present & (width >= 10000), small=present & (width < 2048))
    for name, members in axes.items():
        for segment, eligible in (
            ("all", present),
            ("paid", credit > 0),
            ("partial", (credit > 0) & (credit < 1)),
        ):
            print(name, segment, summary(results[members & eligible]))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
