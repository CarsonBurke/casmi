"""Audit all selected menus for repeated molecular answers without opening targets."""

from __future__ import annotations

import numpy as np

from casmi import usage
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import rel_issue
from scripts.discovery.refit_catalogue import _check as require


def ambiguous(sid, skeletons):
    """Return owner and sid of *every* member of a shared skeleton class."""
    require(
        sid.dtype.kind == "i" and sid.ndim == 2 and np.all((sid >= -1) & (sid < len(skeletons))),
        "invalid physical ids",
    )
    # Ignore padding in both directions. Digest zero is a possible real value.
    keys = skeletons[np.maximum(sid, 0)]
    order = np.argsort(keys, axis=1, kind="stable")
    ordered = np.take_along_axis(keys, order, axis=1)
    rows = np.take_along_axis(sid, order, axis=1)
    same = (ordered[:, :-1] == ordered[:, 1:]) & (rows[:, :-1] >= 0) & (rows[:, 1:] >= 0)
    # For digest collisions with row zero, interspersed padding must not split a class.
    if np.any((sid[:, :-1] == -1) & (sid[:, 1:] != -1)):
        raise ValueError("non-suffix padding")
    mask = np.zeros_like(sid, dtype=bool)
    mask[:, 1:] |= same
    mask[:, :-1] |= same
    i, j = np.nonzero(mask)
    return i, rows[i, j]


def repeated(owners, keys):
    """Count additional appearances of the same metric key for the same owner."""
    require(len(keys) == len(owners) and np.all(keys != b""), "unknown key")
    order = np.lexsort((keys, owners))
    a, b = order[:-1], order[1:]
    return int(np.count_nonzero((owners[a] == owners[b]) & (keys[a] == keys[b])))


def audit(menu, skel):
    chunks = []
    for i in range(0, len(menu.sid), 2048):
        a, b = ambiguous(menu.sid[i : i + 2048], skel)
        chunks.append((i + a, b))
    owners, rows = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
    ids, inverse = np.unique(rows, return_inverse=True)
    key_rows, key = map(catalogue._read, ("key_rows", "key"))
    at = np.searchsorted(key_rows, ids).clip(max=len(key_rows) - 1)
    words = key[at]
    unknown = key_rows[at] != ids
    if unknown.any():
        resolved, _, cold = catalogue._keys(ids[unknown])
        require(cold == 0, "uncached selected collision")
        words[unknown] = resolved
    duplicate = repeated(owners, words[inverse])
    result = dict(
        role=menu.role,
        pin=menu.sha256,
        positions=int((menu.sid >= 0).sum()),
        ambiguous=len(rows),
        owners=len(np.unique(owners)),
        physical=len(ids),
        cache=int(unknown.sum()),
        duplicate=duplicate,
    )
    print(result, flush=True)
    require(duplicate == 0, "merge metric aliases before training")


if __name__ == "__main__":
    with usage.Scope() as scope:
        skel = catalogue._read("skel")
        for name in ("key_rows", "key"):
            print(name, catalogue.sha(catalogue.ISO / f"{name}.npy"))
        for load in (rel_issue.load_fit, rel_issue.load_receiver):
            audit(load(), skel)
    print(usage.process(), scope.report())
