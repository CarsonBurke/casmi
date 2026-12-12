"""Role contract for source-excluded V34 acquisition generalization.

The original training-only fold zero remains in diagnosis order. Owners,
source and scan IDs must never enter the learned scorer. Run as a module
under cpujob to reproduce the published input audit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked

OUT = Path("data/tmp/v34_response_source_20261211")
PAIRS = Path("data/tmp/v33_ion_pairs_20261211/pairs.parquet")
PAIR_SHA = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
HELD_SHA = "465b9378224a6591aa60dd26c9783cc29f75040b177179e513a8be03bd168b5c"
MASK_SHA = "98f6ec11d1cd490cea88e445fa9498a70741316a698d814d3017fb047ecc13b6"
FIT_SHA = "4d99289c335b0871c7a618e4139c6c92d30e8385ebc4bea7d4ab133ef3f2a309"
FIT_OUTPUT = Path("data/tmp/v34_response_source_fit_20261211")


@dataclass(frozen=True)
class Roles:
    fit: np.ndarray
    diagnose: np.ndarray
    ignored: np.ndarray
    target: np.ndarray

    def validate(self, indices):
        """Require every approved pair exactly once, in canonical order before shuffling."""
        ix = np.asarray(indices)
        require(ix.dtype.kind in "iu" and np.array_equal(ix, np.flatnonzero(self.fit)), "wrong fit indices")


def source_flags(rows):
    """Embargo the entire instrument as well as case-insensitive Enveda source names."""
    require(rows["domain"].null_count() == rows["lib"].null_count() == 0, "missing provenance")
    return (
        rows["lib"].str.contains("(?i)enveda") | rows["domain"].str.to_lowercase().eq("timstof")
    ).to_numpy()


def assign(pairs, embargo):
    """Purge the entire connected component of a source or physical overlap."""
    require(embargo.dtype == np.bool_ and embargo.shape == (len(pairs), 2), "invalid source embargo")
    require((~source_flags(pairs) | embargo[:, 0]).all(), "unmarked source")
    comp = pairs["component"].to_numpy()
    folds = pairs["fold"].to_numpy()
    require(np.isin(folds, np.arange(5)).all(), "unknown partition")
    for key in ("formula", "component"):
        require(pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, f"split {key}")
    for a, b in (("s", "t"), ("owner_x", "owner_y"), ("row_x", "row_y")):
        require(pl.concat([pairs[a], pairs[b]]).n_unique() == 2 * len(pairs), "shared pair endpoint")
    diagnose = folds == 0
    blocked = np.isin(comp, comp[embargo.any(axis=1)])
    fit = ~(blocked | diagnose)
    target = diagnose & (pairs["domain"].to_numpy() == "timstof")
    require(fit.any() and target.any(), "empty source partition")
    require(not set(pairs["lib"].filter(fit)) & set(pairs["lib"].filter(target)), "source crossing")
    return Roles(fit, diagnose, ~fit & ~diagnose, target)


def row_sha(pairs):
    raw = np.asarray(pairs.select("s", "t", "row_x", "row_y").to_numpy(), dtype="<i8")
    return hashlib.sha256(raw.tobytes(order="C")).hexdigest()


def roles(pairs: pl.DataFrame) -> Roles:
    """Authenticate full pair order and published input exclusions before training."""
    original = pl.read_parquet(checked(PAIRS, PAIR_SHA))
    require(pairs.schema == original.schema and pairs.equals(original), "pair roster changed")
    embargo = np.load(checked(OUT / "embargo.npy", MASK_SHA), allow_pickle=False)
    result = assign(pairs, embargo)
    require(row_sha(pairs.filter(result.diagnose)) == HELD_SHA, "diagnosis order changed")
    require(int(result.target.sum()) == 2829, "source holdout changed")
    require(row_sha(pairs.filter(result.fit)) == FIT_SHA, "fit order changed")
    return result


def matched(pairs, assigned, copied_fit, lengths):
    """One deterministic mixed training control, matched before looking at any label or prediction."""
    component = pairs["component"].to_numpy()
    pool = ~assigned.diagnose & ~np.isin(component, component[copied_fit])
    require(pool[assigned.fit].all(), "fit escaped the copy embargo")
    require(
        lengths.shape == (2 * len(pairs),) and lengths.min() >= 0 and lengths.max() <= 48, "invalid lengths"
    )
    sim = pairs["similarity"].to_numpy()
    counts = lengths.reshape(-1, 2).sum(1)
    bins = 3 * np.searchsorted([0.25, 0.50, 0.70], sim, side="right") + np.searchsorted(
        [48, 72], counts, side="right"
    )

    def sortkey(i):
        return hashlib.sha256(f"response-source/mixed/v1/{i}".encode()).digest()

    selected = np.zeros(len(pool), bool)
    for cell in np.unique(bins[assigned.fit]):
        n = int(((bins == cell) & assigned.fit).sum())
        options = np.flatnonzero(pool & (bins == cell))
        selected[sorted(options, key=sortkey)[:n]] = True
    require(np.array_equal(np.sort(bins[selected]), np.sort(bins[assigned.fit])), "unmatched mixture")
    require(source_flags(pairs)[selected].any() and not source_flags(pairs)[selected].all(), "not a mixture")
    return selected


def arms(pairs, lengths):
    split = roles(pairs)
    copies = np.load(checked(OUT / "embargo.npy", MASK_SHA), allow_pickle=False)[:, 1]
    mixed = matched(pairs, split, copies, lengths)
    return split, {"excluded": split.fit, "mixed": mixed}


if __name__ == "__main__":
    from scripts.v33.response_source_audit import main

    main()
