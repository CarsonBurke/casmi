"""Upper bound from perfect rescoring within a single inverse's retained prefix."""

import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import catalogue_replay, join_decisions, round_grade
from scripts.discovery.refit_model_data import require

GRADE = "f8ac576d5ef630bbd60d275875b8b9a6c79bf880ac313d07d29fa14811798f8d"
DEPTHS = (2, 5, 10, 25, 32, 64, 128, 256)
TARGETS = (0.65, 0.70, 0.90)


def capacity(counts, present, depth):
    """Expected first-place probability and RR after ideal within-prefix ranking."""
    require(depth >= 1 and counts.shape == (len(present), 2) and (counts >= 0).all(), "invalid ranks")
    better, equal = counts.T
    # If a tie straddles d, its suffix keeps its original discounted credit.
    reached = np.clip((depth - better) / (1 + equal), 0, 1) * present
    lower = np.maximum(depth, better)
    suffix = metric.expected_rr(lower, np.maximum(better + equal - lower, 0))
    beyond = np.maximum(0, better + equal + 1 - lower) / (equal + 1)
    return reached, reached + suffix * beyond * present


def minimum(counts, present, width, goal):
    require(0 < goal <= 1 and width.shape == present.shape and (width > 0).all(), "invalid goal or widths")
    if goal > present.mean():
        return None
    lo, hi = 1, int(width.max())
    while lo < hi:
        mid = (lo + hi) // 2
        if capacity(counts, present, mid)[1].mean() >= goal:
            hi = mid
        else:
            lo = mid + 1
    return lo


def frontier(counts, present, width, family):
    higher, tied = counts.T
    require((higher[present] + tied[present] < width[present]).all(), "answer outside inventory")
    credit = metric.expected_rr(higher, tied) * present
    base = credit.mean()
    pairs = np.stack([capacity(counts, present, k) for k in DEPTHS])
    gain = pairs[:, 1].T - credit[:, None]
    _, bands = round_grade.intervals(family, gain[:, :, None])
    rows = []
    for i, k in enumerate(DEPTHS):
        room = gain[:, i].mean()
        rows.append(
            dict(
                depth=k,
                pairs=int(np.minimum(k, width).sum()),
                reach=pairs[i, 0].mean(),
                ceiling=pairs[i, 1].mean(),
                gain=room,
                simultaneous95=bands[i, 0].tolist(),
                required=[(t - base) / room if room > 0 and t <= base + room else None for t in TARGETS],
            )
        )
    return dict(
        base=base,
        all=present.mean(),
        targets=TARGETS,
        minimum=[minimum(counts, present, width, t) for t in TARGETS],
        rows=rows,
    )


def run():
    _, controls, _ = join_decisions.control(GRADE, 18038)
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    answers, _, family = catalogue_replay.receiver(bank)
    present = answers >= 0
    require(present.sum() == 17592, "unexpected number of covered queries")
    doc = frontier(controls[:, 0], present, np.diff(layout.scores), family)
    require(
        abs(doc["base"] - 0.5769721812504329) < 1.0e-12
        and abs(doc["rows"][3]["reach"] - 0.868000887016299) < 1e-12,
        "wrong Structure control",
    )
    return doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    print(json.dumps(dict(doc, usage=usage.process(), scope=scope.report()), allow_nan=False))
