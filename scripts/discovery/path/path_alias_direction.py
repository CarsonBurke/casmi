"""Is the sign of new two-boundary evidence specific to the measured isomer?"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import context_spectra as previous
from scripts.discovery import ion_two_cut
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def gather(slots, offsets):
    start = offsets[slots]
    count = offsets[slots + 1] - start
    index = np.repeat(np.arange(len(slots)), count)
    head = start - (count.cumsum() - count)
    return index, np.arange(len(index)) + head[index]


def repeated(slot, route, meta):
    """A second assignment to a peak in the same scan is never a replication."""
    scan, adduct, polarity = meta.T
    require(
        np.isfinite(meta).all()
        and np.array_equal(meta, np.rint(meta))
        and np.all(scan >= 0)
        and np.all((adduct >= 0) & (adduct < 256))
        and np.all(np.abs(polarity) <= 1),
        "invalid acquisition",
    )
    # Signed int64 offers sufficient room for 8-bit adduct, 2-bit
    # polarity and the exact three path bytes after the peak ordinal.
    key = (slot << 2) + polarity.astype(np.int64) + 1
    for v in (adduct, *route.T):
        key = (key << 8) + v.astype(np.int64)
    order = np.lexsort((scan, key))
    x, y = key[order], scan[order]
    boundaries = (x[:-1] == x[1:]) & (y[:-1] != y[1:])
    return np.isin(key, x[:-1][boundaries], kind="sort")


def exclusive(slots, bridge, two):
    """Count newly separated measured peaks, then replicated path support.

    Axes are reciprocal pair, acquisition, truth vs rival and repeat vs singleton.
    A matching peak on the opposing candidate or K1 side removes all its channels.
    """
    require(
        slots.shape[1:] == (2, 2)
        and np.all(slots[:, :, 0] // bridge.index.shape[1] == slots[:, :, 1] // bridge.index.shape[1])
        and np.all(slots[:, :, 0] != slots[:, :, 1]),
        "crossed pair",
    )
    flat = slots.ravel()
    first = np.zeros((len(flat), 96), bool)
    secondary = np.zeros_like(first)
    ix, ptr = gather(flat, bridge.hit_off)
    first[ix, bridge.hits[ptr, 0]] = True
    ix, ptr = gather(flat, two.off)
    hits = two.hits[ptr]
    peaks = hits[:, 0]
    secondary[ix, peaks] = True
    keep = ~first[ix, peaks] & ~first[ix ^ 1, peaks] & ~secondary[ix ^ 1, peaks]
    i, j = ix[keep], peaks[keep]
    rows = flat[i] // bridge.index.shape[1]
    distinct = repeated(i, hits[keep, 1:4], bridge.values[rows, j, 5:8])
    unique = np.zeros_like(first)
    unique[i, j] = True
    again = np.zeros_like(first)
    again[i[distinct], j[distinct]] = True
    return np.stack((again.sum(1), (unique & ~again).sum(1)), axis=1).reshape(*slots.shape, 2)


def margins(pool, ref, pin):
    frames = {}
    for trial, proof in (
        (audit.path_reader_issue, pin),
        (audit.ion_hazard_issue, audit.HAZARD["receiver"]),
    ):
        _, tape = audit.reopen(trial, "receiver", proof, ref)
        r = pool.rows
        for name, score in zip(tape.arms, tape.logits, strict=True):
            frames[name] = score[r, pool.target[r]].astype(float) - score[r, pool.cols]
    base = audit.grade.old.cleavage_base.load("receiver")
    require(base.sha256 == ref["offsets"] and base.menu == ref["menu"], "changed offsets")
    frames["transfer"] = base.transfer[r, pool.target[r]].astype(float) - base.transfer[r, pool.cols]
    require(all(np.isfinite(v).all() for v in frames.values()), "unpriced isomer")
    keep = ("coupled", "coupled_joint", "environment", "transfer")
    scores = {name: frames[name] for name in keep}
    for k in ("coupled", "independent", "environment"):
        scores[k + "_increment"] = frames[k] - frames["transfer"]
    for tag, omitted in (
        ("ring", "no_ring"),
        ("chain", "no_chain"),
        ("secondary", "no_pairs"),
        ("orientation", "flip"),
        ("vs_environment", "environment"),
    ):
        scores[tag + "_increment"] = frames["coupled"] - frames[omitted]
    return scores


def compare(pool, obs, counts, scores):
    groups = previous.populations(pool, obs)
    # Count each measured direction once. Retain a stratum for both directions
    # to avoid assigning differences on a non-alias observation to an alias.
    split = counts.any((2, 3))
    for label in ("shared", "complete"):
        same = groups[label]
        exact = groups[label + "_exact"]
        groups[label + "_both_exact"] = same & pool.exact.all(1)
        groups[label + "_exact_split"] = exact & (split & pool.exact).any(1)
        groups[label + "_exact_equal"] = exact & ~(split & pool.exact).any(1)
        groups[label + "_repeated"] = same & counts[..., 0].any((1, 2))
    out = {}
    for tag, active in groups.items():
        if not active.any():
            continue
        ix = np.flatnonzero(active)
        subset = ix[previous.exchange.independent(pool.family[ix])]
        outcome = {}
        for name, m in scores.items():
            band = 1e-4 if name.endswith("_increment") else 0
            outcome[name] = previous.assignment(m[active], band)
            outcome[name]["independent"] = previous.assignment(m[subset], band)["assigned"]
        out[tag] = dict(pairs=len(ix), independent=len(subset), metrics=outcome)
    directional = {}
    for label in ("all", "shared", "complete"):
        for stratum in ("all", "same", "exact"):
            keep = np.broadcast_to(groups[label][:, None], pool.exact.shape)
            if stratum != "all":
                keep = keep & getattr(pool, stratum)
            table = counts[keep]
            fields = {}
            for mode, v in (("repeated", table[..., 0]), ("single", table[..., 1]), ("union", table.sum(2))):
                present = (v > 0).any(1)
                fields[mode] = dict(
                    active=int(present.sum()),
                    unilateral=[int(n) for n in ((v > 0) & (v[:, ::-1] == 0)).sum(0)],
                    counts=[int(n) for n in v.sum(0)],
                    wins=int((v[:, 0] > v[:, 1]).sum()),
                    losses=int((v[:, 0] < v[:, 1]).sum()),
                )
            directional[f"{label}_{stratum}"] = dict(directions=len(table), **fields)
    return dict(groups=out, directional=directional)


def run(pin):
    ref = previous.grade.reference("receiver")
    pool = previous.roster()
    obs = previous.observations(pool)
    census = previous.census(pool, obs)
    require(
        census["pair_sha"] == previous.PAIR_SHA and census["matched_sha"] == previous.MATCH_SHA,
        "different acquisition protocol",
    )
    scores = margins(pool, ref, pin)
    bridge = previous.grade.old.ion_bridge.load("receiver")
    two = ion_two_cut.load("receiver", bridge)
    require(
        two.menu == ref["menu"] and two.bridge == ref["physical"]["bridge"] == bridge.sha256,
        "wrong physical binding",
    )
    rows = pool.rows * bridge.index.shape[1]
    slots = np.stack((rows + pool.target[pool.rows], rows + pool.cols), axis=2)
    start = perf_counter()
    head = exclusive(slots[:128], bridge, two)
    profile = perf_counter() - start
    counts = np.concatenate((head, exclusive(slots[128:], bridge, two)))
    scan = perf_counter() - start
    return dict(
        profile=profile,
        scan=scan,
        counts=data.sha(counts),
        **compare(pool, obs, counts, scores),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grade", help="SHA256 of path_reader receiver grade")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.grade)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
