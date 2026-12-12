"""Restore observed instrument IDs on the signed 2,053-scan development projection.

Only the development shim hardcoded the domain. True raw inputs use the serving
mapper directly. A zero library ID is intentional in the serving contract.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.domains import DOMAIN_INDEX
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.forward.serve_scorer import _map_domain_name

RAW = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"


def restore(sp, raw):
    """Preserve every other packed column, including the original peak and graph axes."""
    require(
        sp.domain_id.shape == (len(raw),)
        and (sp.domain_id == 0).all()
        and (sp.lib_id == 0).all()
        and np.array_equal(sp.precursor_mz, raw["precursor_mz"].to_numpy()),
        "not the original development acquisition axis",
    )
    levels = np.full_like(sp.ce, np.nan)
    for i, x in enumerate(raw["collision_energy_ev"]):
        if x is not None:
            levels[i, : len(x)] = x.to_numpy()
    require(np.array_equal(levels, sp.ce, equal_nan=True), "collision energy axis drift")
    names = raw["instrument_type"].to_list()
    require(set(names) <= {"timstof", "qtof", "orbitrap"}, "unexpected instrument")
    mapping = {k: _map_domain_name(k) for k in set(names)}
    require(all(v == DOMAIN_INDEX[k] for k, v in mapping.items()), "serving domain map drift")
    observed = np.asarray([mapping[k] for k in names], dtype=sp.domain_id.dtype)
    return replace(sp, domain_id=observed), observed != sp.domain_id


def correct(sp):
    raw = pl.read_parquet(
        checked(RAW, RAW_SHA), columns=["instrument_type", "precursor_mz", "collision_energy_ev"]
    )
    result, changed = restore(sp, raw)
    require(
        np.bincount(result.domain_id).tolist() == [1315, 330, 408] and changed.sum() == 738,
        "unexpected source instrument census",
    )
    return result, changed
