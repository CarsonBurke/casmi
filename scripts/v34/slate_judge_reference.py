"""Reconstruct the Direct development comparison from frozen proposal and grade archives."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import ANCHOR_SHA, PINS
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.v34.receipt import JUDGE, TRANSFER
from scripts.discovery import arbitrate, choice_observations, loss_atlas
from scripts.posterior.domains import _design
from scripts.v34.slate_judge_inputs import panel_folds

ARCHIVE = Path("data/tmp/v34_transfer_20261211")
ATLAS = "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9"


@dataclass(frozen=True)
class Census:
    start: np.ndarray
    owner: np.ndarray
    key: np.ndarray
    formula: np.ndarray
    generated: np.ndarray
    truth: np.ndarray
    proposed: np.ndarray
    available: np.ndarray
    score: np.ndarray
    family: np.ndarray
    weight: np.ndarray
    cells: dict[str, np.ndarray]
    outcomes: dict[str, np.ndarray]
    slots: str

    def grade(self, scores):
        # The signed census already holds exactly one candidate per metric key.
        # Check the independent error budget against canonical competition scoring.
        result = loss_atlas.account(
            self.start, self.truth, self.generated, self.formula, scores, self.proposed, self.available
        )
        grades = np.nan_to_num(grouped_rr(self.start, self.truth, scores))
        np.testing.assert_array_equal(result["rr"], grades)
        return result


def _cells(panel, masks, keep):
    frame, qids = _design(arbitrate.DATA, panel, masks)
    frame = frame[qids]
    cells = {k: v[keep] for k, v in masks.items()}
    for k in ("library", "instrument", "polarity", "multiplicity", "precursor"):
        values = frame[k].to_numpy()
        for v in np.unique(values):
            cells[f"{k}/{v}"] = values == v
    for label in ("enveda-np-examples", "enveda-180"):
        for group in ("c3", "v13_C1C2"):
            cells[f"{label}/{group}"] = cells["library/" + label] & cells[group]
    return frame["family"].to_numpy(), cells


def _proposals(ids):
    # Select the generating route and formula of the same winning drawing
    # that the original atlas uses. Retain every pre-shortlist primary key.
    search = pl.read_parquet(
        checked(loss_atlas.ROOT / "v32_rows.parquet", PINS["issued_keys"]),
        columns=["uid", "mk", "score", "metric_key", "is_alt_precursor_hyp", "formula", "is_c3"],
    )
    search = (
        search.filter(pl.col("uid").is_in(ids.implode()) & (pl.col("is_alt_precursor_hyp") == 0))
        .sort(["uid", "mk", "score", "metric_key"], descending=[False, False, True, False])
        .unique(["uid", "mk"], maintain_order=True)
    )
    writer = arbitrate.read_writer(ids)
    release = json.loads(checked(arbitrate.WRITER / "receipt.json", arbitrate.RELEASE).read_bytes())
    supplied = pl.read_parquet(
        checked(arbitrate.WRITER / "offers.parquet", release["outputs"]["offers.parquet"]["sha256"]),
        columns=["formula"],
    )
    keys, union = arbitrate.design(ids, search.select("uid", "mk", "score"), writer)
    owner = union.owner[union.retain]
    rows = pl.DataFrame({"uid": ids.gather(owner), "mk": keys[union.retain]})
    rows = rows.join(
        search.select("uid", "mk", "formula", "is_c3"),
        on=["uid", "mk"],
        how="left",
        validate="1:1",
        maintain_order="left",
    ).join(
        writer.with_columns(written=supplied["formula"]),
        on=["uid", "mk"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    formula = rows.select(pl.coalesce("formula", "written")).to_series()
    require(len(rows) == 34615 and len(keys) == 429665 and not formula.null_count(), "wrong Direct census")
    generated = rows["is_c3"].fill_null(1).to_numpy().astype(bool)
    return keys, union, formula.to_numpy(), generated, choice_observations.slot_hash(rows["uid"], rows["mk"])


def reference() -> Census:
    """No new candidate issue, chemistry, optimization or inferred labels."""
    panel, masks = roster(arbitrate.DATA)
    keep = masks["v13_C1C2"] | masks["c3"]
    family, cells = _cells(panel, masks, keep)
    ids = panel["uid"].filter(pl.Series(keep))
    folds = panel_folds(ids)
    # The original fits purge all relatives of each held fold. The later
    # merged family map can span those folds and remains the bootstrap unit.
    require(len(np.unique(family)) == 581, "changed family count")
    for i in np.unique(folds):
        cells[f"fold/{i}"] = folds == i
    history = pl.read_parquet(checked(loss_atlas.ROOT / "per_query.parquet", ANCHOR_SHA)).sort("uid")
    require(
        history["uid"].equals(panel["uid"]) and history["truth_key"].equals(panel["truth_key"]),
        "changed answer roster",
    )
    history = history.filter(pl.Series(keep))
    member, masked = cells["v13_C1C2"], cells["c3"]
    require(member.sum() == 607 and masked.sum() == 238 and np.array_equal(member, ~masked), "wrong cells")
    weight = 0.85 * member / 607 + 0.15 * masked / 238
    keys, union, formula, generated, slots = _proposals(ids)
    truth = keys == history["truth_key"].to_numpy()[union.owner]
    owner = union.owner[union.retain]
    start = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    available = np.logical_or.reduceat(truth, union.start)
    search = np.logical_or.reduceat(truth & np.isfinite(union.base), union.start)
    writer = np.logical_or.reduceat(truth & np.isfinite(union.writer), union.start)
    require(
        np.array_equal(search, history["v32_post"].to_numpy()) and np.array_equal(search | writer, available),
        "changed proposal reach",
    )
    proposed = history["v32_pre"].to_numpy() | writer
    # Every writer key survives. Excluded search keys can still earn credit
    # in the separate full primary search comparison.
    outcomes = {
        name: np.nan_to_num(grouped_rr(union.start, truth, scores))
        for name, scores in [("v32", union.base), ("writer", union.writer)]
    }
    np.testing.assert_allclose(outcomes["v32"], history["v32_rr"].to_numpy(), atol=1e-12, rtol=0)
    cells.update(
        search_only=search & ~writer, writer_only=writer & ~search, shared=writer & search, absent=~available
    )
    transfer = json.loads(checked(ARCHIVE / "receipt.json", TRANSFER).read_bytes())
    require(transfer["judge"] == JUDGE, "unbound incumbent")
    with np.load(checked(ARCHIVE / "judge.npz", JUDGE), allow_pickle=False) as old:
        for k, v in dict(
            family=family,
            start=start,
            generated=generated,
            truth=truth[union.retain],
            masked=masked,
            weight=weight,
        ).items():
            require(np.array_equal(old[k], v), f"incumbent {k} drift")
        direct = old["score"]
        outcomes["direct"] = old["prior_rr"]
    c = Census(
        start,
        owner,
        keys[union.retain],
        formula,
        generated,
        truth[union.retain],
        proposed,
        available,
        direct,
        family,
        weight,
        cells,
        outcomes,
        slots,
    )
    measured = c.grade(c.score)
    np.testing.assert_array_equal(measured["rr"], outcomes["direct"])
    anchor = json.loads(checked(loss_atlas.TARGET / "report_slices.json", ATLAS).read_bytes())["views"][
        "exact"
    ]
    np.testing.assert_allclose(
        weight @ measured["pieces"],
        [anchor["direct"]["parts"][k] for k in loss_atlas.STAGES],
        atol=1e-12,
        rtol=0,
    )
    return c
