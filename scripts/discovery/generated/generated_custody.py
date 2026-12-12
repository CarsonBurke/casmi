"""Compact-only controller roles. No source, owner or split fields belong in a predictor."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from scripts.discovery.far_proposer_grammar import BASE, FIT, OWNER_SHA, SCAN_SHA, require

PINS = {
    "release": "4e00c0188d91427bd5c8c9a6aec0ba263775b7648ad11819836d7d1bce0423cd",
    "cuts": "c23ad85f6fe49fce1aa26666979974141f30bfb4458ab2b8c6c5f0b1d873266d",
    "domains": "2c523d9e081b34ada2e6035f8efcbc01a642ab5b2153d0d65992f664b18f03ed",
    "owners": OWNER_SHA,
    "scans": SCAN_SHA,
}
COUNT = 4492


@dataclass(frozen=True)
class Roles:
    owner: np.ndarray
    family: np.ndarray
    fold: np.ndarray
    eligible: np.ndarray
    source_ids: np.ndarray
    source_count: np.ndarray
    disjoint: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            getattr(self, field.name).flags.writeable = False

    def single_source(self, fold):
        """Most frequent eligible singleton in the fixed fold. Break ties by contributor tuple."""
        single = self.test(fold) & (self.source_count == 1)
        require(single.any(), "no eligible single-source owner")
        return int(np.bincount(self.source_ids[single]).argmax())

    def train(self, fold, excluded_source_id=None):
        """Withhold the entire evaluation block and every contributor to the selected source."""
        require(fold in (1, 2, 3), "invalid compact fold")
        fit = self.eligible & (self.fold != fold)
        if excluded_source_id is not None:
            require(0 <= excluded_source_id < len(self.disjoint), "invalid excluded source")
            fit &= self.disjoint[excluded_source_id]
        return fit

    def test(self, fold, source_id=None):
        """Evaluate exact contributor sets only. A partly overlapping source stays withheld."""
        require(fold in (1, 2, 3), "invalid compact fold")
        use = self.eligible & (self.fold == fold)
        if source_id is not None:
            require(0 <= source_id < len(self.disjoint), "invalid evaluation source")
            use &= self.source_ids == source_id
        return use

    def donors(self, q, train_keep):
        """Remove the whole component and every contributing source of each pseudoquery."""
        require(
            0 <= q < len(self.owner)
            and self.eligible[q]
            and train_keep.shape == self.eligible.shape
            and train_keep.dtype == bool
            and not (train_keep & ~self.eligible).any(),
            "ineligible query or donor pool",
        )
        return train_keep & self.disjoint[self.source_ids[q]] & (self.family != self.family[q])


def roles(owner, family, fold, sources):
    """Construct the compact source intersection map in original owner order."""
    n = len(owner)
    require(
        n > 0
        and owner.shape == family.shape == fold.shape == (n,)
        and len(sources) == n
        and owner.dtype.kind == "U"
        and (owner != "").all()
        and len(np.unique(owner)) == n
        and family.dtype.kind in "iu"
        and fold.dtype.kind in "iu"
        and ((family >= 0) & (family < n)).all()
        and np.array_equal(family[family], family)
        and np.array_equal(fold[family], fold)
        and np.isin(fold, np.arange(4)).all(),
        "invalid owner, component or fold",
    )
    require(
        all(
            isinstance(row, (list, tuple)) and row and all(isinstance(s, str) and s.strip() for s in row)
            for row in sources
        ),
        "unknown contributor",
    )
    groups = [tuple(sorted(set(row))) for row in sources]
    labels = sorted(set(groups))
    order = {label: i for i, label in enumerate(labels)}
    source_ids = np.asarray([order[g] for g in groups], dtype=np.int64)
    source_count = np.asarray([len(g) for g in groups], dtype=np.int64)
    sets = [frozenset(g) for g in labels]
    allowed = np.array([[a.isdisjoint(b) for b in sets] for a in sets], dtype=bool)
    disjoint = np.ascontiguousarray(allowed[:, source_ids])
    # Same parent controls and attachment-control families excluded from every role as 37137.
    eligible = (np.arange(n) % 5 != 2) & (fold != 0)
    return Roles(owner, family, fold, eligible, source_ids, source_count, disjoint)


def load():
    """Verify signed compact roster, source memberships and the archived component split."""
    from scripts.discovery import attachment_rank_split as split

    release = json.loads(checked(FIT.parent / "release.json", PINS["release"]).read_bytes())
    expected = release["outputs"]
    require(
        expected["fit/owners.parquet"]["sha256"] == OWNER_SHA
        and expected["fit/scans.parquet"]["sha256"] == SCAN_SHA,
        "changed compact release",
    )
    ids = pl.read_parquet(checked(FIT / "owners.parquet", OWNER_SHA), columns=["molecule_id"])["molecule_id"]
    scans = pl.read_parquet(checked(FIT / "scans.parquet", SCAN_SHA), columns=["molecule_id", "spectrum_id"])
    require(
        len(ids) == COUNT
        and ids.is_sorted()
        and ids.null_count() == 0
        and scans["molecule_id"].unique(maintain_order=True).equals(ids)
        and len(scans) == scans["spectrum_id"].n_unique() == 11009,
        "changed owner or acquisition axis",
    )
    domain = BASE / "sources"
    info = json.loads(checked(domain / "roles.json", PINS["domains"]).read_bytes())
    require(info["release"] == PINS["release"], "unrelated source roster")
    # The original domain file has a non-compact prefix. Only its signed training
    # tail is materialized. No query projection, prediction or mask is opened.
    profile = (
        pl.scan_parquet(checked(domain / "domains.parquet", info["labels"]))
        .select("molecule_id", "source")
        .tail(COUNT)
        .collect()
    )
    require(profile["molecule_id"].equals(ids), "compact contributor order")
    proof = json.loads(checked(split.RECEIPT, PINS["cuts"]).read_bytes())
    checked(Path(split.__file__), proof["split_source"])
    with np.load(checked(split.INDEX, proof["index"]), allow_pickle=False) as arrays:
        family, fold = arrays["family"], arrays["fold"]
    owner = np.asarray(ids.to_list())
    result = roles(owner, family, fold, profile["source"].to_list())
    require(
        len(np.unique(family)) == 2971
        and np.bincount(family).max() == 30
        and np.array_equal(np.bincount(fold), [1123] * 4)
        and np.array_equal(split.balance(family, owner), fold)
        and proof["support"]["copy_owner_pairs"] == 0
        and proof["scans"] == len(scans),
        "component split drift",
    )
    return result
