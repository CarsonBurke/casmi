"""Reconstruct a frozen numerical direct ranking, then nominate non-overlapping challenges."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr, place
from scripts.discovery import choice, choice_inputs, loss_atlas
from scripts.discovery import choice_attribution as attr
from scripts.v33.masked_policy import population

ATLAS = "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9"
DATA = Path("data")


def offers(starts, formula, generated, score, keys):
    """The best two distinct slots per chemistry/channel touching the first 25. Never asks for truth."""
    pairs = []
    for i, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(score)], strict=True)):
        order = a + np.lexsort((keys[a:b], -score[a:b]))
        by_type = {}
        for rank, j in enumerate(order):
            group = (formula[j], generated[j])
            if group not in by_type:
                if rank < 25:
                    by_type[group] = j
                continue
            first = by_type[group]
            if first >= 0:
                pairs.append((i, first, j))
                by_type[group] = -1
    return np.array(pairs, dtype=np.int64).reshape(-1, 3)


def swapped(scores, pairs, flip):
    out = scores.copy()
    a, b = pairs[flip, 1:].T
    require(len(np.unique(np.r_[a, b])) == 2 * len(a), "overlapping slots")
    out[a], out[b] = scores[b], scores[a]
    return out


def direct():
    """All keys including writer-only draws in the exact deployed slot order."""
    previous = json.loads(checked(loss_atlas.TARGET / "report_slices.json", ATLAS).read_bytes())
    receipt = json.loads(checked(choice.base.ROOT / "choice.json", attr.PRIMARY).read_bytes())
    for src, entry in zip(
        (choice.choice_model, choice.choice_inputs, choice.choice_observations),
        receipt["sources"],
        strict=True,
    ):
        checked(Path(src.__file__), entry["sha256"])
    ids, d, keys, frame, _ = choice_inputs.inputs()
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        obs = dict(f)
    require(
        obs["slots"].item() == choice.choice_observations.slot_hash(frame["uid"], keys[d.retain]),
        "wrong slots",
    )
    menu = choice.choice_model.menus(d, frame.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy(), obs)
    meta = checked(
        DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json", PINS["panel_meta"]
    )
    fold = json.loads(meta.read_bytes())["uid_to_fold"]
    score = attr.reconstruct(
        menu, np.array([fold[u] for u in ids]), receipt["full"]["fits"]["panel"], "direct"
    )
    issued = pl.read_parquet(
        checked(loss_atlas.ROOT / "v32_rows.parquet", PINS["issued_keys"]),
        columns=["uid", "metric_key", "ik14", "mk", "formula", "is_c3", "score", "is_alt_precursor_hyp"],
    )
    search = (
        issued.filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort(["uid", "mk", "score", "metric_key"], descending=[False, False, True, False])
        .unique(["uid", "mk"], maintain_order=True)
    )
    receipt = json.loads(checked(choice.base.WRITER / "receipt.json", choice.base.RELEASE).read_bytes())
    written = (
        pl.read_parquet(
            checked(choice.base.WRITER / "offers.parquet", receipt["outputs"]["offers.parquet"]["sha256"]),
            columns=["smiles", "metric_key"],
        )
        .rename({"smiles": "written", "metric_key": "wmk"})
        .with_row_index("wrow")
    )
    rows = (
        frame.join(written, on="wrow", how="left", validate="m:1", maintain_order="left")
        .join(
            search.select("uid", "mk", "ik14", "is_c3", pl.col("formula").alias("search_formula")),
            on=["uid", "mk"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .select(
            "uid",
            "mk",
            "ik14",
            "metric_key",
            pl.coalesce("smiles", "written").alias("smiles"),
            pl.coalesce("search_formula", "writer_formula").alias("formula"),
            pl.col("is_c3").fill_null(1).cast(pl.Boolean).alias("generated"),
            (pl.col("wmk").is_null() | (pl.col("wmk") == pl.col("mk"))).alias("ok"),
        )
    )
    require(
        rows["ok"].all() and not rows["smiles"].null_count() and not rows["formula"].null_count(),
        "offer mismatch",
    )
    formula, generated, k = rows["formula"].to_numpy(), rows["generated"].to_numpy(), rows["mk"].to_numpy()
    require(np.array_equal(k, keys[d.retain]), "reordered offers")
    challenges = offers(menu.start, formula, generated, score, k)
    panel = population(DATA).sort("uid")
    require(panel["uid"].equals(ids), "panel mismatch")
    truth = k == panel["truth_key"].to_numpy()[menu.owner]
    present = np.logical_or.reduceat(truth, menu.start)
    details = loss_atlas.account(menu.start, truth, generated, formula, score, present, present)
    member = ~panel["masked_c3"].to_numpy()
    weight = 0.85 * member / member.sum() + 0.15 * (~member) / (~member).sum()
    summary = previous["views"]["exact"]
    np.testing.assert_allclose(weight @ details["rr"], summary["scores"]["direct"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        weight @ details["pieces"][:, 3],
        summary["direct"]["parts"]["same_formula_within"],
        atol=1e-12,
        rtol=0,
    )
    return panel, rows, issued, menu, score, challenges, truth, weight, details


def oracle(menu, truth, rows, score, duels, details):
    """Judge-only limits for a perfect within-group ordering and perfect blind-pair corrections."""
    loss = details["pieces"][:, 3]
    base = details["rr"]

    def grade(s):
        return np.nan_to_num(grouped_rr(menu.start, truth, s), nan=0.0)

    full = score.copy()
    formula, generated = rows["formula"].to_numpy(), rows["generated"].to_numpy()
    position = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), menu.start)
    for i, j, _ in duels:
        z = position[i]
        if z >= 0 and formula[z] == formula[j] and generated[z] == generated[j]:
            full[j], full[z] = score[z], score[j]
    all_gain = grade(full) - base
    flipped = grade(swapped(score, duels, np.ones(len(duels), bool))) - base
    require(np.all(all_gain >= np.maximum(0, flipped) - 1e-10), "policy exceeds in-group optimum")
    first, second = duels[:, 1:].T
    contested = truth[first] | truth[second]
    require(contested.sum() == len(np.unique(duels[contested, 0])), "repeated truth")
    gain = np.maximum(0, flipped[duels[:, 0]]) * contested
    return loss, all_gain, gain


def supported_pairs(score, duels):
    return place(score[duels[:, 1]], score[duels[:, 2]])[0]
