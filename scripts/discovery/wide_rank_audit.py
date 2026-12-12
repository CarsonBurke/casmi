"""Recheck frozen held tapes and split their log loss into event and identity terms."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.discovery.wide_rank import DEST
from scripts.discovery.wide_rank_model import ARMS

REPORT = "74c6c38caf7db4afb8a8bfdd5c8d6ac280174ba9ed9e4730b9e7606e2e5a9c17"
EMPTY = ("AZCBNPLTVWNGJK", "FYOQOHQCGIMAPD")


def decompose(start, retain, truth, raw, outside):
    """Partition the categorical log loss without dropping tail or outside outcomes."""
    head = np.logaddexp.reduceat(np.where(retain, raw, -np.inf), start)
    tail = np.logaddexp.reduceat(np.where(retain, -np.inf, raw), start)
    by_event = np.column_stack((head, tail, outside))
    total = np.logaddexp.reduce(by_event, axis=1)
    missing = ~np.logical_or.reduceat(truth, start)
    event = np.logical_or.reduceat(~retain & truth, start).astype(int) + 2 * missing
    event_weight = by_event[np.arange(len(start)), event]
    answer = np.maximum.reduceat(np.where(truth, raw, -np.inf), start)
    conditional = event_weight - np.where(missing, outside, answer)
    return dict(
        mean_event=float((total - event_weight).mean()),
        mean_identity=float(conditional.mean()),
        head_identity=float(conditional[event == 0].mean()),
        tail_identity=float(conditional[event == 1].mean()),
        actual=np.bincount(event, minlength=3).tolist(),
        predicted=np.exp(by_event - total[:, None]).sum(0).round(3).tolist(),
    ), total - event_weight + conditional


def run():
    report = json.loads(checked(DEST / "report.json", REPORT).read_bytes())
    source = pl.read_parquet(
        checked(DEST.parent / "reach_vs_order_20261211/per_query.parquet", ANCHOR_SHA),
        columns=["uid", "truth_key"],
    )
    for population in ("full", "refit"):
        result = report[population]
        held = pl.read_parquet(checked(DEST / f"{population}_held.parquet", result["held"]["sha256"]))
        owners = pl.read_parquet(checked(DEST / f"{population}_owners.parquet", result["owners"]["sha256"]))
        ids = held["uid"].to_numpy()
        start = np.flatnonzero(np.r_[True, ids[:-1] != ids[1:]])
        require(owners["uid"].equals(held["uid"].gather(start)), "wrong owner order")
        labels = owners.select("uid").join(
            source, on="uid", how="left", validate="1:1", maintain_order="left"
        )
        require(labels["truth_key"].null_count() == 0, "missing labels")
        keys = held["mk"].to_numpy()
        truth = keys == np.repeat(labels["truth_key"].to_numpy(), np.diff(np.r_[start, len(held)]))
        retain = held["retain"].to_numpy()
        fallback = held["fallback"].to_numpy()
        family = owners["family"].to_numpy()
        query = ids == "w1:125517"
        for axis, fits in result["fits"].items():
            split = owners[axis].cast(pl.String).to_numpy()
            require(set(fits) == set(split), "incomplete fit roster")
            for fold, fit in fits.items():
                excluded = np.isin(family, family[split == fold])
                digest = hashlib.sha256(np.packbits(~excluded)).hexdigest()
                require(digest == fit["training_mask"], "family exclusion mismatch")
            for arm in ARMS:
                key = axis + "_" + arm
                raw = held[key].to_numpy()
                outside = owners[key + "_outside"].to_numpy()
                stats, loss = decompose(start, retain, truth, raw, outside)
                require(np.allclose(loss, owners[key + "_loss"], atol=1e-10, rtol=0), "wrong log loss")
                issued = np.where(np.isfinite(fallback), fallback, raw)
                for support, values in [("all", issued), ("head", np.where(retain, issued, np.nan))]:
                    rr = np.nan_to_num(grouped_rr(start, truth, values), nan=0.0)
                    require(np.array_equal(rr, owners[key + "_" + support]), "saved RR drift")
                if query.any():
                    broken = issued[query & np.isin(keys, EMPTY)]
                    require(len(broken) == 2, "missing malformed drawing")
                    stats["first_empty_rank"] = int((issued[query] > broken.max()).sum()) + 1
                print(population, key, stats)
    print(process())


if __name__ == "__main__":
    run()
