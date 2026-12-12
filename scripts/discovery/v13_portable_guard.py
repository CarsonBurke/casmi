"""Bound physical allocations and preserve an unchanged incumbent on rejected spectra."""

import json
from collections import Counter
from time import perf_counter

import numpy as np
import torch

BLOCK = 32
MAX_PATHS = 8_000_000


class PathBudgetExceeded(ValueError):
    """Split before any cubic arrays are allocated."""


def subset(m, lo, hi):
    """Rebase contiguous owner, scan and peak axes without copying spectra."""
    a, b = m.owner_offsets[[lo, hi]]
    c, d = m.peak_off[[a, b]]
    return type(m)(
        m.owners[lo:hi],
        m.scan[a:b] - a,
        m.owner_offsets[lo : hi + 1] - a,
        m.peak_off[a : b + 1] - c,
        m.mz[c:d],
        m.intensity[c:d],
        m.pmz[a:b],
        m.adduct[a:b],
        m.charge[a:b],
        m.ce[a:b],
    )


def chunks(size, build, audit):
    """Failure leaves no live failed traceback while smaller blocks are processed."""
    pending = [(i, min(i + BLOCK, size)) for i in reversed(range(0, size, BLOCK))]
    while pending:
        lo, hi = pending.pop()
        try:
            table = build(lo, hi)
        except PathBudgetExceeded:
            error = "path_limit"
        except (ValueError, OverflowError):
            error = "geometry"
        else:
            yield lo, hi, table
            del table
            continue
        if hi - lo == 1:
            audit[error] += 1
        else:
            middle = (lo + hi) // 2
            pending.extend(((middle, hi), (lo, middle)))
            audit[error + "_splits"] += 1


def accept(update, batch, valid, audit):
    """Only complete menus with finite intact and conditional prices can vote."""
    finite = np.isfinite(batch).all(axis=(0, 2))
    usable = valid & finite
    audit["unsupported_graph"] += int((~valid).sum())
    audit["nonfinite"] += int((valid & ~finite).sum())
    audit["applied"] += int(usable.sum())
    update[:, usable] = batch[:, usable]
    return update


def evaluate(slots, scores, *, raw_test, queries_path, workers, weights, dtype=None, level=0.01):
    from .geometry import build
    from .runtime import measurements, predict, prefix, restore

    start = perf_counter()
    dtype = dtype or (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    head = prefix(slots, scores, workers)
    audit = Counter(owners=slots["qid"].n_unique(), applied=0)
    audit["short_or_tied"] = audit["owners"] - len(head.qids)
    update = np.zeros((2, *head.positions.shape), np.float32)
    if len(head.qids):
        keep, m = measurements(raw_test, queries_path, head.qids)
        audit["measurement"] = len(head.qids) - len(keep)
        if len(keep):
            net = restore(weights, "cuda")

            def prepare(lo, hi):
                return build(head.smiles, head.positions[keep[lo:hi]], device="cuda")

            for lo, hi, table in chunks(len(keep), prepare, audit):
                ix = keep[lo:hi]
                audit["blocks"] += 1
                paths = len(table.physical[1][0].mass)
                audit["largest_paths"] = max(audit["largest_paths"], paths)
                pos = head.positions[ix]
                lengths = table.lengths(torch.as_tensor(pos.ravel(), device="cuda")).view(pos.shape)
                audit["largest_atoms"] = max(audit["largest_atoms"], int(lengths.max().item()))
                valid = ((lengths > 0) & (lengths <= 128)).all(1).cpu().numpy()
                z = predict(net, table, subset(m, lo, hi), pos, head.anchor[ix], dtype=dtype, level=level)
                update[:, ix] = accept(update[:, ix], z, valid, audit)
                del table
    reasons = ("short_or_tied", "measurement", "path_limit", "geometry", "unsupported_graph", "nonfinite")
    audit["abstained"] = sum(audit[name] for name in reasons)
    if audit["abstained"] + audit["applied"] != audit["owners"]:
        raise ValueError("incomplete ion audit")
    print(
        "Ion result",
        json.dumps(dict(audit, dtype=str(dtype), seconds=round(perf_counter() - start, 3)), sort_keys=True),
        flush=True,
    )
    return head, update
