"""Matched scan-drift and one-sided censoring diagnostics after primary grading."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import ion_bridge, ion_bridge_live, ion_two_cut, path_scan_table
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import precision_path_controls as controls
from scripts.discovery import precision_path_issue as trial
from scripts.discovery.refit_model_data import require, sha

PAIRS = tuple(("calibrated", k) for k in ("zeroed", "conditioned", "chemistry", "complete"))


def drift(features, names):
    """RMS of leave-one-out predicted shifts on anchors with positive direct support."""
    require(features.dtype == np.uint16 and features.shape[-1] == len(names), "wrong scan features")

    def field(key):
        return (features[..., names.index(key)].astype(np.uint32) << 16).view(np.float32)

    valid = field("scan_peaks") > 0
    support = field("corrected_support") > 0
    displacement = field("predicted_shift")
    reliability = field("reliability")
    require(
        valid.any(1).all()
        and not support[~valid].any()
        and not displacement[~support].any()
        and np.isfinite(displacement).all()
        and np.isfinite(reliability).all(),
        "invalid relative support",
    )
    count = support.sum(1).clip(min=1)
    error = np.sqrt(np.square(displacement, dtype=float).sum(1) / count)
    return error, reliability.sum(1) / count, valid


def scan_groups(role, b):
    doc, fields = path_scan_table.columns(role)
    x = fields["features"].read()[0]
    if role == "historical":
        order = fields["historical"].read()[0]
        require(np.array_equal(np.sort(order), np.arange(len(x))), "bad historical order")
        x = x[order]
    error, reliability, valid = drift(x, doc["binding"]["fields"])
    require(
        sha(b.values) == doc["historical" if role == "historical" else "values"]
        and np.array_equal(valid, b.values[..., 2] > 0),
        "wrong scan axis",
    )
    threshold = np.median(error[error > 0])
    require(np.isfinite(threshold) and threshold > 0, "no scan shift")
    groups = dict(zero=error == 0, low=(error > 0) & (error <= threshold), high=error > threshold)
    return threshold, groups, reliability


def clipped(off, hits):
    """Locate one surviving channel by exact int16 sentinels without expanding CSR."""
    require(
        hits.dtype == np.uint8 and hits.shape[1] == 8 and off[0] == 0 and off[-1] == len(hits),
        "bad physical records",
    )
    active = np.zeros(len(off) - 1, bool)
    count = np.zeros(4, np.int64)
    batch = 1 << 20
    for start in range(0, len(hits), batch):
        direct, loss = hits[start : start + batch, 4:8].view("<i2").T
        a = (direct == -32768) | (direct == 32767)
        b = (loss == -32768) | (loss == 32767)
        censored = np.flatnonzero(a | b)
        count[0] += len(a) - len(censored)
        if len(censored):
            kind = a[censored].astype(np.uint8) + 2 * b[censored]
            count += np.bincount(kind, minlength=4)
            location = np.searchsorted(off, start + censored[kind != 3], side="right") - 1
            active[location] = True
    require(count.sum() == len(hits), "missing channel")
    return active, count.tolist()


def survival(p, tape, b, role):
    two = ion_two_cut.load(role, b)
    require(two.bridge == b.sha256 and two.menu == b.menu and two.role == role, "different path axis")
    a, k1 = clipped(b.hit_off, b.hits)
    c, k2 = clipped(two.off, two.hits)
    changed = (a | c).reshape(p.native.shape)
    hit = changed.any(1)
    i, j = (tape.arms.index(k) for k in ("surviving", "calibrated"))
    valid = np.isfinite(p.native)
    require(not changed[~valid].any(), "clipped padding")
    diff = np.zeros_like(p.native)
    np.subtract(tape.logits[i], tape.logits[j], out=diff, where=valid)
    m = p.metrics
    first = m.first[:, i] != m.first[:, j]
    delta_rr = m.rank[:, i, 0] - m.rank[:, j, 0]
    delta_loss = m.risk[:, i, 0] - m.risk[:, j, 0]
    cells = {}
    for key, use in (("one_sided", hit), ("other", ~hit)):
        if use.any():
            cells[key] = dict(
                n=int(use.sum()),
                changed_first=int(first[use].sum()),
                changed_rr=int((delta_rr[use] != 0).sum()),
                rr=delta_rr[use].mean(),
                loss=delta_loss[use].mean(),
                largest_abs_loss=np.abs(delta_loss[use]).max(),
            )
    return dict(
        k1=k1,
        k2=k2,
        active=int(changed.sum()),
        cells=cells,
        slot_changes=[int(np.count_nonzero(diff[x])) for x in (changed, ~changed)],
        max_logit=[float(np.abs(diff[x]).max(initial=0)) for x in (changed, ~changed)],
    )


def run(role, pin):
    ref = grade.context.reference(role)
    doc, tape = audit.reopen(trial, role, pin, ref)
    require(
        doc["fit"] == controls.FIT
        and doc["issue"] == controls.ISSUES[role]
        and doc["primary"] == "calibrated - chemistry",
        "changed assay",
    )
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "wrong owners")
    b = ion_bridge.load(role) if role == "receiver" else ion_bridge_live.load()
    require(b.sha256 == ref["physical"]["bridge"] and b.menu == ref["menu"], "wrong bridge")
    threshold, groups, reliability = scan_groups(role, b)
    m = p.metrics
    metrics = np.stack([m.rank[:, :-1, 0], m.risk[:, :, 0]], axis=2)
    cells = {}
    for key, use in groups.items():
        if not use.any():
            continue
        effect = grade.intervals(m.names[:-1], metrics[use], ("rr", "loss"), p.family[use], PAIRS, p.draws)
        cells[key] = dict(
            n=int(use.sum()),
            reliability=reliability[use].mean(),
            delta={k: [[v["delta"], *v["simultaneous95"]] for v in h.values()] for k, h in effect.items()},
        )
    return dict(threshold=threshold, cells=cells, clipping=survival(p, tape, b, role))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(args.role, args.grade)
    print(json.dumps(report, allow_nan=False))
    print(usage.process(), scope.report())
