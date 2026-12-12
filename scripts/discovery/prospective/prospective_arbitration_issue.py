"""Seal source evidence interventions before opening either exposed set of grades."""

from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.inverse import analog_memory_presence as agency
from scripts.discovery import analog_memory_scalar_issue as scalar
from scripts.discovery.frontier_real import require
from scripts.discovery.inverse_writer import digest, sha, stamp
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_prospective_arbitration_20261212")
ORDER = "5c1911ac144c5b2385b0efbe88edb5ae93209d88a0c93f5e9866ff12361e4678"
ROLES = ("history", "prospective")
ANCHORS = ("external", "db", "c", "paths", "free", "missing")
SHIFTS = dict(x16=16.0, x4=4.0, d4=0.25, d16=0.0625)
LEVELS = {"0": 0.0, "h": 0.5, "1": 1.0}


def change(p, aliases, sl):
    """Change in source odds vs catalogue, before exposure and cross-channel alias resolution."""
    before = np.where(p.active[:, sl], p.base[:, sl], -np.inf)
    old = agency._sum(aliases.distinct(before), 1)
    new = agency._sum(aliases.distinct(before + p.between[:, sl]), 1)
    available = p.active[:, : p.width].any(1) & p.active[:, sl].any(1)
    delta = (new - old) + (p.free - p.corrected).ravel()
    require(np.isfinite(delta).all(), "invalid mass recovery")
    return np.where(available, delta, 0.0)


def changes(p, alias):
    c = agency.Classes.build(alias[:, : p.k], p.k)
    start = p.width + p.k
    return np.column_stack((change(p, c, slice(p.width, start)), change(p, p.wide, slice(start, None))))


def recover(p, delta, known, c=1.0, w=0.0, *, arithmetic=False, strict=False, no_gain=False):
    """Change baseline measurement response, leaving the absolute likelihood of extra paths intact.

    In Posterior.price 'corrected' is read only in the W offset. W's pre-existing anchor is
    volume-preserving and C's anchor is free. Apply the interventions *before* alias choice
    and the shared within-composition normalizer. Never mutate the signed posterior.
    """
    require(delta.shape == (len(p.base), 2) and 0 <= c <= 1 and 0 <= w <= 1, "bad recovery law")
    q = copy(p)
    start = p.width + p.k
    if c != 1:
        q.base = p.base.copy()
        q.base[:, p.width : start] -= (1.0 - c) * delta[:, :1]
    if arithmetic:
        require(w == 0, "ambiguous arithmetic mixture")
        q.corrected = p.corrected + (np.logaddexp(0.0, delta[:, 1:]) - np.log(2.0))
    elif w:
        q.corrected = p.corrected + w * delta[:, 1:]
    if strict:
        q.support = (p.groups[:, start:] >= known) | (p.gain > 0)
    if no_gain:
        q.gain = np.zeros_like(p.gain)
    return q.price("external")


def responses(p, checks, delta, known):
    # Reproduce the signed historical 512 columns including the suppressed H channel.
    for name in ANCHORS:
        z = p.price(name)
        padded = np.column_stack((z[:, :256], np.full_like(z[:, :128], -np.inf), z[:, 256:]))
        require(sha(padded) == checks[name]["scores"], "changed " + name)
        if name == "external":
            benchmark = z
        yield name, z
    for a, c in LEVELS.items():
        for b, w in LEVELS.items():
            if (c, w) != (1.0, 0.0):
                yield f"c{a}_w{b}", recover(p, delta, known, c, w)
    for suffix, w in (("0", 0.0), ("1", 1.0)):
        yield "strict" + suffix, recover(p, delta, known, w=w, strict=True)
        yield "no_gain" + suffix, recover(p, delta, known, w=w, no_gain=True)
    yield "arithmetic", recover(p, delta, known, arithmetic=True)
    for name, multiplier in SHIFTS.items():
        z = benchmark.copy()
        z[:, p.width :] += np.log(multiplier)
        yield name, z


def binding():
    return dict(
        issuer=digest(__file__),
        alias=digest(agency.__file__),
        parent=ORDER,
        scalar=scalar.binding(),
        shifts=SHIFTS,
        recovery=LEVELS,
        promotion=False,
    )


def decisions():
    source = scalar.source
    known = read_receipt(source.wbase.projection.ROOT / "inputs.json", source.layout.SOURCES["w"][1])["known"]
    for expected, (role, x, locked) in zip(ROLES, scalar.load(ORDER), strict=True):
        p, checks = locked
        require(expected == role and p.width == p.k == 128 and known > 0, "wrong decision inventory")
        delta = changes(p, x.alias[:, scalar.TAKE])
        values = dict(responses(p, checks, delta, known))
        require(
            len(values) == 23 and all(not (np.isnan(z) | np.isposinf(z)).any() for z in values.values()),
            "invalid issued scores",
        )
        signature = dict(
            owners=sha(x.owners),
            groups=sha(p.groups),
            known=known,
            delta=sha(delta),
            support=sha(p.support),
            scores={name: sha(z) for name, z in values.items()},
        )
        yield role, signature, (x, p, delta, values, known)


def load(pin):
    d = read_receipt(ROOT / "issue.json", pin)
    require(d["binding"] == binding() and set(d["issued"]) == set(ROLES), "unexpected decision scope")
    for role, signature, data in decisions():
        require(signature == d["issued"][role], "decision drift")
        yield role, data


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        start = perf_counter()
        report = dict(binding=binding(), issued={role: signature for role, signature, _ in decisions()})
    report.update(scope=scope.report(), process=usage.process(), elapsed=perf_counter() - start)
    print(report["elapsed"], report["process"])
    stamp(ROOT / "issue.json", report)
