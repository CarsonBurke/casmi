"""Measure how much a correct source probability can buy on a frozen writer slate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.transfer import checked
from scripts.discovery import writer_balanced as io
from scripts.v33.masked_policy import opaque

ROOT = Path("data/tmp/discovery_writer_frontier_20261212")
PIN = "c32ae37df432b7a01dde921765760fcaaf4c31a941fbc9abcc6cbcca1b48fcf7"
GRADES = {
    "history": "f5a382b143d3a4a437633703fe3c8615733cf703de8ff33a98a378c59a52bb89",
    "prospective": "bb03e6a484078c77e4f27de618455577a15139298d31fdc9c74f08ffbfecf310",
}


def interventions(z):
    require(z.ndim == 2 and z.shape[1] == 384 and not np.isnan(z).any(), "unexpected layout")
    db, gen = z[:, :128], z[:, 128:]
    a, b = logsumexp(db, axis=1), logsumexp(gen, axis=1)
    gap = np.subtract(a, b, out=np.zeros_like(a), where=np.isfinite(a) & np.isfinite(b))
    offers = {"external": z, "equal": np.column_stack((db, gen + gap[:, None]))}
    for shift in (-4, -2, 2, 4):
        offers[str(shift)] = np.column_stack((db, gen + shift))
    return offers


def oracle(z, truth, split):
    """A source oracle earns zero on a miss, and never changes same-source ordering."""
    blocks = np.arange(z.shape[1]) // 128
    if not split:
        blocks = blocks > 0
    hit = truth & np.isfinite(z)
    require((hit.sum(1) <= 1).all(), "ambiguous target")
    keep = blocks == blocks[hit.argmax(1), None]
    return np.where(keep & hit.any(1)[:, None], z, -np.inf)


def study(role):
    from scripts.discovery import writer_balanced_grade as w
    from scripts.discovery.rel_completion_raw_k2_grade import control, decompose

    original = json.loads(checked(io.ROOT / role / "grade.json", GRADES[role]).read_bytes())
    db, x, p = w.issue.sealed(role, PIN)
    rows = interventions(p.external)
    signed = {k: io.sha(v) for k, v in rows.items()}
    y, _ = w.judge.prev.openings(role, db)
    family, keys, known, _, sk = w.labels.receivers(role)
    require(
        original["pin"] == PIN
        and io.sha(family) == original["family"]
        and io.sha(keys) == original["truth"]
        and io.sha(db.owners) == original["owners"],
        "axis mismatch",
    )
    hits, _ = w.target(db, x, sk, keys)
    known = w.composition(known, p.formula)
    rows.update(binary=oracle(p.external, hits, False), origin=oracle(p.external, hits, True))
    credits = {k: decompose(v, hits, p.group, known)[0] for k, v in rows.items()}
    offered = (hits & np.isfinite(p.external)).any(1)
    credits["reach"] = np.repeat(offered[:, None], 3, axis=1).astype(float)
    require(
        np.all(
            np.diff(np.stack([credits[k][:, 0] for k in ("external", "binary", "origin", "reach")]), axis=0)
            >= -1e-12
        ),
        "inconsistent upper bounds",
    )
    masks = w.judge.prev.judge.split(y, "mask_")
    pairs = [(k, "external") for k in rows if k != "external"]
    points, bands = control.compare(
        role, family, masks, {k: dict(rr=v[:, 0]) for k, v in credits.items()}, pairs
    )
    require(abs(points["external"] - original["summary"]["points"]["external"]) < 1e-12, "wrong baseline")
    full = {}
    if role == "history":
        panel, cells = roster(Path("data"))
        ids = {opaque(u): i for i, u in enumerate(panel["uid"])}
        order = np.array([ids[u] for u in db.owners])
        require(np.array_equal(cells["c3"][order], masks["c3"]), "crossed cells")
        full = paired(
            family,
            {k: v[order] for k, v in cells.items()},
            {k: v[:, 0] for k, v in credits.items()},
            pairs,
            draws=8192,
        )
    focus = (
        "all",
        "c3",
        "v13_C1C2",
        "v13_C2_np",
        "np",
        "enveda",
        "unindexed",
        "unindexed_known",
        "unindexed_unknown",
        "tims",
        "enveda-180",
    )
    detail = {
        k: {
            name: dict(
                rr=float(v[mask, 0].mean()), first=float(v[mask, 1].sum()), paid=float(v[mask, 2].sum())
            )
            for name, v in credits.items()
        }
        for k, mask in masks.items()
        if k in focus and mask.any()
    }
    print(role, points, flush=True)
    return dict(role=role, pin=PIN, scores=signed, points=points, bands=bands, detail=detail, full=full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    role = parser.parse_args().role
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        io.publish(ROOT / (role + ".json"), scope, **study(role))
