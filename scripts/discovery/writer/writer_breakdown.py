"""Exact parity of opt-in V5 response tensors against the prior blind input audit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.aligned.pack import Acquired
from casmi.aligned.wdata import hypothesis_rows, no_aug
from casmi.aligned.writer import ABSENT
from casmi.aligned.writer_breakdown import Breakdown
from scripts.discovery.issue_blind import check
from scripts.discovery.writer_input import CONFIG, Peaks, aligned, load, supplement


def compare(original, updated, ids, control, cutoff, prefix):
    for key, before in original.items():
        after = updated[key]
        check(before.dtype == after.dtype and before.shape == after.shape, key)
        if key != "p_sw":
            check(before.tobytes() == after.tobytes(), key)
    sw = updated["p_sw"]
    old = original["p_sw"]
    delta = old != sw
    check(np.all(old[delta] == 0) and np.all(sw[delta] > 0), "a native response changed")
    check(not delta[original["p_slot"] == ABSENT].any(), "padding drift")
    for i, q in enumerate(ids):
        keep = original["p_slot"][i] != ABSENT
        native = Peaks(original["p_slot"][i, keep], original["p_mz"][i, keep], old[i, keep, : len(q)])
        n = int(sum(control.peak_off[j + 1] - control.peak_off[j] for j in q))
        pool = aligned(control, q, prefix, n)
        expected = supplement(native, pool, control.s_adduct[q], cutoff[q], CONFIG.peaks)[: len(native)]
        check(np.array_equal(sw[i, keep, : len(q)], expected), "audit mismatch")
        check(not delta[i, :, len(q) :].any(), "nonexistent scan")
    return dict(
        queries=int(delta.any((1, 2)).sum()),
        observations=int(delta.sum()),
        tokens=int(delta.any(2).sum()),
        new_repeats=int(((old > 0).sum(2)[delta.any(2)] == 1).sum()),
    )


def run():
    store, ids, _ = load()
    rows = np.arange(len(store))
    vocab = SimpleNamespace(pad=CONFIG.pad)
    src = Acquired.of(store, rows, vocab, CONFIG.peaks)
    base = hypothesis_rows(src, CONFIG, ids, None)
    sizes = np.diff(store.peak_off)
    cap = int(no_aug(1)[0][0])
    cutoff = np.zeros(len(rows), np.float32)
    for j in np.flatnonzero(sizes > cap):
        x = src.p_w[src.peak_off[j] : src.peak_off[j + 1]]
        cutoff[j] = np.partition(x, -cap)[-cap]
    limited = Breakdown.from_acquired(src, CONFIG, ids)
    acquired = compare(base, limited.rows(), ids, src, cutoff, CONFIG.peaks)
    del limited
    raw = Breakdown.from_raw(store, CONFIG, ids, vocab)
    widest = int(sizes.max())
    all_peaks = Acquired.of(store, rows, vocab, widest)
    full = compare(base, raw.rows(), ids, all_peaks, cutoff, widest)
    check((acquired["observations"], full["observations"]) == (6245, 11217), "37627 controls")
    return dict(acquired=acquired, raw=full)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    print(report, usage.process(), scope.report())
