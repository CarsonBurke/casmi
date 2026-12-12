"""Measured differences between distinct graphs with the same within-owner Morgan mask."""

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.discovery import choice
from scripts.v34 import slate_drawings, slate_inputs, slate_physics

PHYSICS = "075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6"


def compare(d, phys, left, right):
    """A pair has common support only if it agrees on every measured peak of every scan."""
    slot, inst, off = d["slot_off"], d["slot_instance"], d["off"]
    counts = np.diff(slot)
    require(np.array_equal(counts[left], counts[right]) and np.all(counts[left] > 0), "scan count drift")
    lengths = counts[left]
    pair = np.repeat(np.arange(len(left)), lengths)
    local = np.arange(len(pair)) - np.repeat(lengths.cumsum() - lengths, lengths)
    a, b = [inst[slot[x[pair]] + local] for x in (left, right)]
    require(np.array_equal(d["scan_ids"][a], d["scan_ids"][b]), "wrong scan assignment")
    require(np.all(d["rows"][a] != d["rows"][b]), "same physical rows")
    peaks = np.diff(off)
    require(np.array_equal(peaks[a], peaks[b]), "peak count drift")
    n = peaks[a]
    owner = np.repeat(pair, n)
    index = np.arange(len(owner)) - np.repeat(n.cumsum() - n, n)
    u, v = [index + np.repeat(off[j], n) for j in (a, b)]
    obs = phys["obs"]
    p, q = obs[u, 4], obs[v, 4]
    require(np.allclose(obs[u, 7], obs[v, 7], atol=1e-6, rtol=1e-5), "mismatched observed weights")
    usable = (obs[u, 7] + obs[v, 7]) > 0
    x = (obs[u, 0] > 0) & (p > 0) & usable
    y = (obs[v, 0] > 0) & (q > 0) & usable

    def seen(mask):
        return np.bincount(owner[mask], minlength=len(left)) > 0

    common = ~seen(x != y)
    both = x & y
    ratio = np.abs(np.log(p[both].astype(float)) - np.log(q[both].astype(float)))
    maximum = np.zeros(len(left))
    np.maximum.at(maximum, owner[both], ratio)
    raw = phys["global"][:, 0].astype(float)
    delta = np.abs(np.bincount(pair, weights=raw[a] - raw[b], minlength=len(left)) / lengths)
    require(np.isfinite(delta).all() and np.isfinite(maximum).all(), "nonfinite evidence")
    return dict(
        pairs=len(left),
        scan_votes=len(pair),
        peak_votes=len(owner),
        same_support=int(common.sum()),
        empty=int((~seen(x | y)).sum()),
        same_support_changed_p=int((common & (maximum > 0)).sum()),
        same_support_twofold=int((common & (maximum >= np.log(2))).sum()),
        abs_forward_percentiles_10_50_90=np.quantile(delta, [0.1, 0.5, 0.9]).tolist(),
        above={str(t): int((delta > t).sum()) for t in [0.0, 0.01, 0.1, 1.0]},
    )


def run():
    projection = slate_drawings.PROJECTION
    packet = json.loads(checked(slate_inputs.ROOT / "receipt.json", projection).read_bytes())
    d, _ = slate_inputs.load(projection)
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as source:
        require(source["slots"].item() == packet["slots"], "different candidate keys")
        _, left, right = slate_drawings.neighborhoods(
            d["owner"], d["formula_id"], d["formula_id"], source, {}
        )
    require(len(left) == 12403, "wrong collision census")
    phys = slate_physics.load(PHYSICS, projection)
    return dict(
        physics=PHYSICS, projection=projection, observations=choice.OBSERVED, **compare(d, phys, left, right)
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    print(
        json.dumps(
            dict(**result, code=file_digest(Path(__file__)), usage=process(), scope=scope.report()),
            allow_nan=False,
        )
    )
