"""Apply frozen complete-choice models to unlabelled whole slates and separate nominations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33.response_tree import publish
from scripts.v34 import (
    nomination,
    nomination_model,
    slate_inputs,
    slate_model,
    slate_model_issue,
    slate_physics,
)

FIT = "9f8c774f429b684a4e93fc4678cf4d4f254fa7136d26a20d9a3e9ca24d331c8e"
PHYSICS = "075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6"
PAIR_TRANSFER = "casmi.v34.nomination-transfer.v1"


def whole(model):
    d, slots = slate_model_issue.axes()
    physical = slate_physics.load(PHYSICS, slate_model_issue.PROJECTION)
    scans = d["scan_ids"]
    require((np.diff(scans) >= 0).all(), "ungrouped scan axis")
    start = np.r_[0, np.flatnonzero(np.diff(scans)) + 1, len(scans)]
    v = nomination_model.predict(model, start, d["off"], physical["obs"], physical["global"])
    valid = np.diff(d["slot_off"]) > 0
    scores = {
        "nom_" + k: slate_model.aggregate(v[k], d["slot_off"], d["slot_instance"])
        for k in nomination_model.ARMS[1:]
    }
    require(
        len(valid) == 34615
        and all(
            a.shape == valid.shape and np.isfinite(a[valid]).all() and np.isnan(a[~valid]).all()
            for a in scores.values()
        ),
        "broken slots",
    )
    return scores, dict(
        schema=slate_model_issue.SCHEMA,
        projection=slate_model_issue.PROJECTION,
        slots=slots,
        physics=PHYSICS,
        direction="higher",
        scans=len(start) - 1,
        instances=len(scans),
    )


def nominees(model, off, obs, g):
    """Read the signed [ion,2,16] tape as independent two-candidate slates."""
    require(
        g.shape == (len(off) - 1, 2, 4)
        and obs.shape == (off[-1], 2, 16)
        and off[0] == 0
        and (np.diff(off) >= 0).all(),
        "invalid nominee grid",
    )
    lengths = np.diff(off)
    start = np.arange(0, len(g) * 2 + 1, 2)
    ion_off = np.r_[0, np.cumsum(np.repeat(lengths, 2))]
    loc = np.arange(ion_off[-1]) - np.repeat(ion_off[:-1] - np.repeat(off[:-1], 2), np.repeat(lengths, 2))
    side = np.repeat(np.tile([0, 1], len(g)), np.repeat(lengths, 2))

    def run(reverse):
        query = obs[loc, side ^ int(reverse)]
        gc = g[:, ::-1] if reverse else g
        scores = nomination_model.predict(model, start, ion_off, query, gc.reshape(-1, 4))
        return {k: v[::2] - v[1::2] for k, v in scores.items()}

    forward, backward = run(False), run(True)
    for k in nomination_model.ARMS:
        require(np.isfinite(forward[k]).all() and np.array_equal(forward[k], -backward[k]), "reversal error")
    return forward


def transfer(model):
    grid = slate_physics.archive()
    off = grid["off"]
    require(len(off) == 9213, "wrong transfer observations")
    result = nominees(model, off, grid["obs"], grid["global"])
    return result, dict(
        schema=PAIR_TRANSFER,
        projection=slate_inputs.TRANSFER_SHA,
        physics=slate_physics.ARCHIVE,
        direction="column0_minus_column1",
        scans=len(off) - 1,
        reversed_exact=True,
        empty_global=int((np.diff(off) == 0).sum()),
    )


def issue(role):
    root = nomination.OUT / role
    root.mkdir(exist_ok=True)
    require(not any(root.iterdir()), "already issued")
    model = nomination_model.load(nomination.OUT / "fit.json", FIT)
    scores, details = {"slate": whole, "transfer": transfer}[role](model)
    out = root / "scores.npz"
    with out.open("xb") as fp:
        np.savez(fp, **scores)
    record = dict(
        **details,
        model=FIT,
        arms=list(scores),
        forward=slate_physics.FORWARD,
        allow_promotion=False,
        predictions=nomination_model.sha(out),
        code=nomination_model.sha(Path(__file__)),
        usage=process(),
    )
    print("receipt", publish(root / "receipt.json", record), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("slate", "transfer"))
    issue(parser.parse_args().role)
