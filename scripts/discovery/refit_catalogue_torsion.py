"""TRAIN-only equality and throughput verification. No model or score reads."""

from __future__ import annotations

import argparse
import json
import mmap
from time import perf_counter, process_time

import numpy as np

from casmi import usage
from casmi.inverse import invariant_torsion as tt
from casmi.structure.digests import DigestStore
from scripts.discovery import panel_targets, refit_catalogue, refit_structure


def check(ok, why):
    if not ok:
        raise ValueError(why)


def _run(name, raw, rows, strict, log):
    wall, cpu = perf_counter(), process_time()
    packet = tt.project(raw, rows, channels=refit_structure.CHANNELS, strict=strict)
    log[name] = dict(
        cpu=process_time() - cpu,
        wall=perf_counter() - wall,
        rows=len(rows),
        changed=packet.changed_rows,
        marked=packet.triangle_rows,
        closures=packet.triangles,
    )
    print(name, log[name], flush=True)
    return packet


def profile():
    """Bounded sequential consumer tiles. No answers or query addresses."""
    from scripts.discovery.refit_catalogue_build import addresses

    bank = refit_catalogue.load()
    layout = dict(off=bank.off, rep_start=bank.rep_start)
    total = len(bank.bits)
    log = {}
    for start in (total // 16, total // 2, 7 * total // 8):
        stop = start + 32768
        rows = addresses(layout, start, stop)
        original = bank.bits[start:stop]
        fast = _run(f"{start}_fast", original, rows, False, log)
        strict = _run(f"{start}_strict", original, rows, True, log)
        check(fast.evidence() == strict.evidence(), "different fast catalogue tile")
        del fast, strict
        bank.bits._mmap.madvise(mmap.MADV_DONTNEED)
    return dict(law=tt.contract(), performance=log)


def verify():
    targets = panel_targets.load()
    train = refit_structure.load()
    check(np.array_equal(train.owners, targets.owners), "unexpected physical targets")
    bank = refit_catalogue.load()
    ix = refit_catalogue.answers(bank)
    at = np.flatnonzero(ix >= 0)
    at = at[np.argsort(ix[at])]
    slots = ix[at]
    g = bank.group[at]
    physical = slots + bank.rep_start[g] - bank.off[g]
    owner = targets.indices(bank.owners[at])
    bank.bits._mmap.madvise(mmap.MADV_RANDOM)
    original = bank.bits[slots]
    source = train.bits[owner]
    bank.bits._mmap.madvise(mmap.MADV_DONTNEED)
    dig = DigestStore()
    dig.check()
    same = dig.identity[targets.rows[owner]] == dig.identity[physical]
    before = (source != original).any(1)
    check(
        same.sum() == 16643 and before.sum() == 1272 and (same & before).sum() == 323,
        "different original population",
    )
    log = {}
    # No model fits use this complete roster. Compare the two chemistry paths on it once.
    fast = _run("train_fast", train.bits, targets.rows, False, log)
    a, evidence = tt.for_fit(fast)
    check(np.array_equal(a[:, :1024], train.bits[:, :1024]), "unrelated channel changed")
    strict = _run("train_strict", train.bits, targets.rows, True, log)
    check(np.array_equal(a, tt.for_retrieval(strict, evidence)), "different fast TRAIN transform")
    del strict
    fast_tile = _run("catalogue_fast", original, physical, False, log)
    b = tt.for_retrieval(fast_tile, evidence)
    full = _run("catalogue_strict", original, physical, True, log)
    check(
        np.array_equal(b, tt.for_retrieval(full, evidence))
        and np.array_equal(b[:, :1024], original[:, :1024]),
        "different fast catalogue transform",
    )
    warmed = _run("catalogue_warm", original, physical, False, log)
    check(np.array_equal(b, tt.for_retrieval(warmed, evidence)), "unstable repeated projection")
    delta = (a[owner] != b).any(1)
    check(not (same & delta).any(), "same-identity targets still differ")
    report = dict(
        compared=len(physical),
        same=int(same.sum()),
        before=int(before.sum()),
        after=int(delta.sum()),
        same_after=int((same & delta).sum()),
        corrected=int((same & before & ~delta).sum()),
        induced=int((~before & delta).sum()),
        law=tt.contract(),
        performance=log,
    )
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        summary = profile() if args.parse_args().profile else verify()
    print(json.dumps(summary), usage.process(), scope.report())
