"""Verify the signed physical grid against every development slot and archived pair."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi.usage import Scope, process
from scripts.v34 import slate_inputs, slate_physics
from scripts.v34.slate_physics import require

PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"


def check_slots(d, obs):
    ids = d["scan_ids"]
    index = d["slot_instance"]
    slots = np.repeat(np.arange(len(d["owner"])), np.diff(d["slot_off"]))
    require(
        np.array_equal(np.sort(index), np.arange(len(ids)))
        and np.array_equal(d["rows"][index], d["mol_rows"][slots])
        and np.array_equal(d["scan_owner"][ids[index]], d["owner"][slots])
        and np.array_equal(np.diff(d["slot_off"]), np.bincount(d["scan_owner"])[d["owner"]]),
        "incomplete or incorrect slot expansion",
    )
    starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1]), len(ids)]
    require(
        np.array_equal(ids[starts[:-1]], np.arange(len(d["scan_owner"]))),
        "missing acquisition",
    )
    require(
        np.all((obs[:, 0] == 0) | (obs[:, 0] == 1)) and np.all(obs[:, 4] >= 0) and np.all(obs[:, 7] >= 0),
        "invalid observed support, probability or weight",
    )
    maximum = 0.0
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        block = obs[d["off"][a] : d["off"][b], 7].reshape(b - a, -1)
        spread = np.ptp(block, axis=0)
        require(np.all(spread <= 1e-6 + 1e-5 * block.min(axis=0)), "candidate-dependent weights")
        maximum = max(maximum, float(spread.max(initial=0)))
    return dict(scans=len(starts) - 1, slots=len(d["owner"]), max_weight_spread=maximum)


def run(sha):
    d, _ = slate_inputs.load(PROJECTION)
    out = slate_physics.load(sha, PROJECTION)
    old = slate_physics.archive()
    slate_physics.verify(d, old, out)
    return dict(
        receipt=sha,
        votes=len(old["rows"]),
        instances=len(d["rows"]),
        observed=len(out["obs"]),
        **check_slots(d, out["obs"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    with Scope() as scope:
        result = run(parser.parse_args().sha)
    print(json.dumps(dict(**result, usage=process(), scope=scope.report()), allow_nan=False))
