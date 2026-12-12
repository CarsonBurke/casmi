"""Parity against every signed receiver site byte, independent of query answers."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import observed_sites as codec
from scripts.discovery import rel_issue, rel_site_inputs


def verify(root, pin):
    signed = rel_site_inputs.load("receiver")
    menu = rel_issue.load_receiver()
    unique = np.unique(menu.sid)
    codec.require(
        signed.menu == menu.sha256 and np.array_equal(unique[signed.index], menu.sid),
        "crossed verification roles",
    )
    start = perf_counter()
    rows = codec.read(root, unique, pin)
    elapsed = perf_counter() - start
    codec.require(
        rows.dtype == signed.unique.dtype and rows.shape == signed.unique.shape,
        "different site tensor contract",
    )
    for i in range(0, len(rows), codec.TILE):
        block = slice(i, i + codec.TILE)
        codec.require(np.array_equal(rows[block], signed.unique[block]), "different physical site bytes")
    print(
        len(unique),
        len(np.unique(unique[1:] // codec.TILE)),
        rows.nbytes,
        elapsed,
        hashlib.sha256(rows).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    with usage.Scope() as scope:
        verify(args.root, args.pin)
    print(usage.process(), scope.report())
