"""Price the sealed energy readout on existing corrected scan-graph scores, without a judge.

The raw challenge has no library identity. The grouped pass is a timing stress
test using observed instrument, charge and adduct as a weaker grouping. No
predictions, performance claim or eligibility decision is issued from it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import response_energies_domain_transfer as transfer
from scripts.v33 import response_energies_domain_votes as axes
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_energies_model as model
from scripts.v33 import response_energies_series as pack
from scripts.v34 import slate_physics as grid

SEAL = "e69e02ea5be4e34792b1bb5063928f3be6a12169866bee5833d7b810e59333ce"
PHYSICS = "38cf4d55239d5543f18601734e0833817b2d0b1ee8c3e1ec95c0d4a8dc3c772f"


def schedule(off, ids, adduct, charge, domain, levels):
    """Never join different duels or different measured channels. Retain repeats as singletons."""
    owner = np.repeat(np.arange(len(off) - 1), np.diff(off))
    n = len(ids)
    require(
        len(owner) == n and off[0] == 0 and (np.diff(off) > 0).all() and levels.shape == (n, 6),
        "invalid comparison boundaries",
    )
    ce = np.where((levels > 0) & np.isfinite(levels), levels, 0.0)
    mean = ce.astype(float).sum(1) / (ce > 0).sum(1).clip(min=1)
    channel = np.column_stack([owner, adduct, charge, domain])
    # Stable first measurement at each distinct stepped dose.
    keys = np.column_stack([channel, ce])
    _, first = np.unique(keys, axis=0, return_index=True)
    singles = np.arange(n) + 1
    singles[first] = 0
    singles[mean == 0] = np.flatnonzero(mean == 0) + 1
    key = np.column_stack([channel, singles])
    order = np.lexsort(np.column_stack([key, mean, ce, ids]).T[::-1])
    start = np.flatnonzero(np.any(np.diff(key[order], axis=0), axis=1)) + 1
    boundaries = np.r_[0, start, n]
    sizes = np.diff(boundaries)
    many = sizes > 1
    multi = order[boundaries[:-1][many]]
    # An upper bound from polarity and adduct alone, ignoring source and instrument.
    reduced = np.column_stack([channel[:, :3], ce])
    unique = np.unique(reduced[mean > 0], axis=0)
    keys, counts = np.unique(unique[:, :3], axis=0, return_counts=True)
    report = dict(
        duels=len(off) - 1,
        votes=n,
        unknown_energy=int((mean == 0).sum()),
        repeats=int(n - len(first)),
        polarity_adduct_duels=len(np.unique(keys[counts > 1, 0])),
        instrument_adduct_duels=len(np.unique(owner[multi])),
        groups=len(sizes),
        multi_groups=int(many.sum()),
        multi_votes=int(sizes[many].sum()),
    )
    return order, ce[order], boundaries, report


def bench(z, order, ce, bounds, models, reverse, block=384):
    out = np.empty((len(bounds) - 1, 3), float)
    for i in range(0, len(out), block):
        j = min(len(out), i + block)
        begin, end = bounds[i], bounds[j]
        q = order[begin:end]
        count = z.off[q + 1] - z.off[q]
        off = np.r_[0, count.cumsum()]
        ions = np.arange(off[-1]) + np.repeat(z.off[q] - off[:-1], count)
        columns = slice(None, None, -1 if reverse else 1)
        evidence = model.features(
            z.obs[ions, columns],
            z.g[q, columns],
            off,
            z.mz[ions],
            ce[begin:end],
            bounds[i : j + 1] - begin,
        )
        for k, name in enumerate(("pooled", "dose", "trajectory")):
            out[i:j, k] = model.predict(models[name], evidence.names, evidence.grouped)
    return out


def run():
    manifest = json.loads(data.checked(data.SEAL, SEAL).read_bytes())
    for name, digest in manifest["sources"].items():
        data.checked(Path(name), digest)
    _, sp, _, old, _ = axes.inputs()
    meta = grid.receipt(transfer.ROOT, PHYSICS)
    require(meta["schema"] == transfer.SCHEMA and meta["legacy"] == grid.ARCHIVE, "wrong projection")
    corrected = grid._physics(transfer.ROOT, meta)
    ids = old["scan_ids"]
    obs = pack.src.observations(sp, ids)
    require(np.array_equal(obs.off, old["off"]), "wrong measured peak selection")
    tape = pack.Tape(corrected["obs"], corrected["global"], obs.off, obs.mz)
    order, ce, bounds, report = schedule(
        old["duel_off"], ids, sp.adduct_id[ids], sp.charge[ids], sp.domain_id[ids], sp.ce[ids]
    )
    start = time.monotonic()
    normal = bench(tape, order, ce, bounds, manifest["models"], False)
    end = time.monotonic()
    opposite = bench(tape, order, ce, bounds, manifest["models"], True, block=257)
    done = time.monotonic()
    error = float(np.max(np.abs(normal + opposite)))
    require(error <= 1e-12 and (np.sign(normal) == -np.sign(opposite)).all(), "graph exchange drift")
    return dict(
        **report,
        exact_library_observed=False,
        normal_s=end - start,
        reverse_s=done - end,
        max_error=error,
        signs_changed=0,
        models=["pooled", "dose", "trajectory"],
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    print(json.dumps(dict(report=report, usage=process(), scope=scope.report())))
