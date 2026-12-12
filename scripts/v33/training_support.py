"""Write validated full-support slates once, retaining a separate all-owner ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch

from casmi.eval.replay import require
from scripts.v33.blind_split import _sha


@dataclass(frozen=True)
class Quarantine:
    owners: frozenset[str]
    digest: str


class SupportWriter:
    """Filter only at the output boundary. The caller checks all issued rows before write()."""

    def __init__(self, destination: Path, binding: dict | None, quarantine: Quarantine | None):
        self.root = destination / "train"
        self.root.mkdir()
        self.binding = binding
        self.quarantine = quarantine
        self.blocked = quarantine.owners if quarantine is not None else frozenset()
        self.shards: dict[str, str] = {}
        self.observed: dict[str, str] = {}

    def write(self, name: str, bags: list, metadata: list) -> None:
        require(name not in self.shards, "duplicate training shard")
        keep_bags, keep_meta = [], []
        for bag, meta in zip(bags, metadata, strict=True):
            uid = bag.owner_id
            require(uid not in self.observed and meta["owner_id"] == uid, "changed training owner")
            self.observed[uid] = meta["truth_key"]
            if uid not in self.blocked:
                keep_bags.append(bag)
                keep_meta.append(meta)
        if keep_bags:
            path = self.root / name
            torch.save({"bags": keep_bags, "bag_meta": keep_meta, "training_cache": self.binding}, path)
            self.shards[name] = _sha(path)

    def finish(self, reach: pl.DataFrame, manifest: dict) -> tuple[pl.DataFrame, dict]:
        """Prove all nonempty owners were checked, even for shards with no eligible rows."""
        owners = set(map(str, reach["owner_id"]))
        require(len(owners) == len(reach) and self.blocked <= owners, "incomplete quarantine ledger")
        support = reach.filter(pl.col("n_candidates") > 0)
        expected = {str(i): k for i, k in support.select("owner_id", "truth_key").iter_rows()}
        require(self.observed == expected, "incomplete training annotations")
        eligible = {uid: key for uid, key in self.observed.items() if uid not in self.blocked}
        manifest.update(shards=self.shards, truth_keys=eligible)
        if self.quarantine is None:
            return reach, {"n_train": len(eligible)}
        require(eligible, "all training slates quarantined")
        reach = reach.with_columns(
            pl.col("owner_id").cast(pl.String).is_in(list(self.blocked)).alias("quarantined"),
            pl.col("owner_id").cast(pl.String).is_in(list(eligible)).alias("in_fit"),
        )
        manifest["guard_sha256"] = self.quarantine.digest
        fit = reach.filter("in_fit")
        return reach, dict(
            guard_sha256=self.quarantine.digest,
            n_train_before_quarantine=len(expected),
            n_quarantined=len(self.blocked),
            n_quarantined_nonempty=len(expected) - len(eligible),
            n_train=len(eligible),
            n_train_hit=int((fit["n_hits"] > 0).sum()),
            n_train_miss=int((fit["n_hits"] == 0).sum()),
        )
