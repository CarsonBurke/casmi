"""Frozen analysis of movement from Global to Direct on the signed V5 proposal sets.

The coefficient replacements and interventions use no targets. The external judge
partitions by the route of the answer only after every key has been scored.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor, choice
from scripts.discovery import choice_attribution as attr
from scripts.discovery import leader_channel_eval as evaluation
from scripts.discovery.arbitrate_sensitivity import exclusion

NAMES = choice.base.GLOBAL + choice.choice_model.DIRECT
BLOCKS = ("reweight", "inverse", "physical", "interactions")
POOLS = ("masked_np", "masked_e180", "v13_C1C2")
RAW = ("retrieval", "embedding", "bits", "agreement", "search_rank", "writer_rank")
DETAIL = ("global", "reweight", "common_inverse", "physical", "interactions", "net_inverse", "direct")
TARGET = choice.base.ROOT / "inverse_mechanism.json"


def terms(menu, axis, fits):
    """Held logit of each key and the sixteen differences to its Global terms."""
    x = menu.x["direct"]
    require(x.shape[1] == len(NAMES) and np.array_equal(x[:, :6], menu.x["global"]), "wrong features")
    base, direct = (attr.reconstruct(menu, axis, fits, k) for k in ("global", "direct"))
    changes = np.empty_like(x)
    clamp = np.zeros(len(x))
    coefficients = {}
    for k in np.unique(axis):
        w = fits[str(k)]["weights"]
        b = np.asarray(w["direct"][:16])
        g = np.asarray(w["global"][:6])
        rows = (axis == k)[menu.owner]
        changes[rows] = x[rows] * (b - np.r_[g, np.zeros(10)])
        # Remove only the negative part on a shared key. x[:,14] already
        # multiplies relative retrieval by the shared indicator.
        clamp[rows] = -min(b[6] + b[14], 0.0) * x[rows, 14]
        coefficients[str(k)] = {
            "global": g.tolist(),
            "direct": b.tolist(),
            "effective_retrieval": [float(b[6]), float(b[6] + b[13]), float(b[6] + b[14])],
        }
    changes[np.isfinite(menu.fallback)] = 0
    clamp[np.isfinite(menu.fallback)] = 0
    np.testing.assert_allclose(base + changes.sum(axis=1), direct, atol=1e-12, rtol=0)
    return base, direct, changes, clamp, coefficients


def blocks(change):
    return np.add.reduceat(change, [0, 6, 10, 13], axis=1)


def channel_shift(start, generated, base, direct):
    """Per-key Direct minus Global log mass in each observed channel."""
    diff = np.zeros_like(base)
    for channel in (generated, ~generated):
        selected = np.flatnonzero(channel)
        if not len(selected):
            continue
        owner, counts = np.unique(np.searchsorted(start, selected, side="right"), return_counts=True)
        first = np.cumsum(counts) - counts
        d = np.logaddexp.reduceat(direct[selected], first)
        b = np.logaddexp.reduceat(base[selected], first)
        diff[selected] = np.repeat(d - b, counts)
    return diff


def policies(menu, generated, base, direct, changes, clamp):
    """Fixed treatments computed on the identical retained slate, before grading."""
    novel = menu.x["global"][:, 2].astype(bool)
    start, owner = menu.start, menu.owner
    search = np.where(novel, -np.inf, base)
    peak = np.maximum.reduceat(search, start)
    require(np.isfinite(peak).all(), "expected a search list on every choice menu")
    weight = np.exp(search - peak[owner])
    offset = np.add.reduceat(weight * changes[:, 10:13].sum(axis=1), start) / np.add.reduceat(weight, start)
    shift = channel_shift(start, generated, base, direct)
    return {
        "global": base,
        "direct": direct,
        "within": direct - shift,
        "mass": base + shift,
        "imputed": direct + offset[owner] * novel,
        "clamped": direct + clamp,
    }


def rank_accounting(start, truth, base, increments):
    """Exact average marginal RR over orderings of the four coefficient groups."""
    k = len(BLOCKS)
    require(increments.shape == (len(base), k), "wrong design")
    included = (np.arange(1 << k)[:, None] >> np.arange(k)) & 1
    values = np.column_stack(
        [np.nan_to_num(grouped_rr(start, truth, base + increments @ bits)) for bits in included]
    )
    impacts = np.zeros((len(start), k))
    for j in range(k):
        for i in np.flatnonzero(included[:, j] == 0):
            impacts[:, j] += (values[:, i | 1 << j] - values[:, i]) / (k * comb(k - 1, int(i).bit_count()))
    np.testing.assert_allclose(impacts.sum(axis=1), values[:, -1] - values[:, 0], atol=1e-12)
    return values, impacts


def strongest_wrong(start, owner, truth, scores):
    """Choose first in signed key order for exactly equal wrong scores. No tie-breaking in RR."""
    best = np.maximum.reduceat(np.where(truth, -np.inf, scores), start)
    rows = np.arange(len(scores))
    winners = np.minimum.reduceat(np.where(~truth & (scores == best[owner]), rows, len(rows)), start)
    require((winners < len(rows)).all(), "missing negative")
    return winners


def distribution(x):
    valid = np.isfinite(x)
    if not valid.any():
        return None
    return np.quantile(x[valid], (0.25, 0.5, 0.75)).tolist()


def pair_summary(mask, answer, other, scores, change, raw, generated, route):
    """Same two structures on both endpoints. Avoid moving the comparison pair mid-decomposition."""
    a, b = answer[mask], other[mask]
    if not len(a):
        return {"n": 0}
    delta = change[a] - change[b]
    old = scores["global"][a] - scores["global"][b]
    new = scores["direct"][a] - scores["direct"][b]
    net_inverse = delta[:, [6, 7, 8, 9, 13, 14]].sum(axis=1)
    evidence = np.column_stack((old, blocks(delta), net_inverse, new))
    np.testing.assert_allclose(old + delta.sum(axis=1), new, atol=1e-12)
    return {
        "n": len(a),
        "catalogue_rival": int((~generated[b]).sum()),
        "rival_routes": np.bincount(route[b], minlength=3).tolist(),
        "raw_truth": [distribution(v) for v in raw[a].T],
        "raw_rival": [distribution(v) for v in raw[b].T],
        "raw_gap": [distribution(v) for v in (raw[a] - raw[b]).T],
        "raw_ahead": (raw[a] > raw[b]).sum(axis=0).tolist(),
        "paired_raw": (np.isfinite(raw[a]) & np.isfinite(raw[b])).sum(axis=0).tolist(),
        "margin_mean": evidence.mean(axis=0).tolist(),
        "margin_quartiles": np.quantile(evidence, (0.25, 0.5, 0.75), axis=0).tolist(),
        "margin_positive": (evidence > 1e-12).sum(axis=0).tolist(),
        "term_mean": delta.mean(axis=0).tolist(),
        "term_positive": (delta > 1e-12).sum(axis=0).tolist(),
        "term_negative": (delta < -1e-12).sum(axis=0).tolist(),
        "inverse_helps_but_insufficient": int(((net_inverse > 1e-12) & (new < 0)).sum()),
    }


def flips(mask, rr, impacts, rival):
    old, new = rr["global"][mask], rr["direct"][mask]
    gain = new - old
    return {
        "n": len(old),
        "rr_sum": {k: float(v[mask].sum()) for k, v in rr.items()},
        "up_down": [int((gain > 0).sum()), int((gain < 0).sum())],
        "gross": [float(gain[gain > 0].sum()), float(gain[gain < 0].sum())],
        "first_gained_lost": [int(((old < 1) & (new == 1)).sum()), int(((old == 1) & (new < 1)).sum())],
        "block_sum": impacts[mask].sum(axis=0).tolist(),
        "rival_sum": rival[mask].sum(axis=0).tolist(),
    }


def analysis(plans, truth, raw, active, axis, fits, cells, group, reference):
    menu = plans.x
    base, direct, change, clamp, coefficients = terms(menu, axis, fits)
    scores = policies(menu, plans.generated, base, direct, change, clamp)
    rr = {k: np.nan_to_num(grouped_rr(menu.start, truth, v)) for k, v in scores.items()}
    compare = [("direct", "global")] + [(k, "direct") for k in scores if k not in ("global", "direct")]
    rr.update(reference)
    out = paired(
        group[active],
        {k: v[active] for k, v in cells.items()},
        {k: v[active] for k, v in rr.items()},
        compare,
        draws=8192,
    )
    values, impacts = rank_accounting(menu.start, truth, base, blocks(change))
    np.testing.assert_allclose(values[:, 0], rr["global"], atol=1e-12)
    np.testing.assert_allclose(values[:, -1], rr["direct"], atol=1e-12)
    route = menu.x["global"][:, [2, 4]].astype(int) @ [1, 2]
    answer = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), menu.start)
    source = np.where(answer < 0, -1, route[answer])
    wrong = {k: strongest_wrong(menu.start, menu.owner, truth, scores[k]) for k in ("global", "direct")}
    _, rival = attr.attribute(
        attr.counts(menu, truth, base, route), attr.counts(menu, truth, direct, route), answer >= 0
    )
    np.testing.assert_allclose(rival.sum(axis=1), rr["direct"] - rr["global"], atol=1e-12)
    out.update(coefficients=coefficients, routes={})
    for cell in POOLS:
        entries = out["routes"][cell] = {}
        for i, name in enumerate((*attr.ROUTES, "absent", "all")):
            use = active & cells[cell] & ((source == (i if i < 3 else -1)) if i < 4 else True)
            entry = entries[name] = flips(use, rr, impacts, rival)
            if i == 3 or not use.any():
                continue
            use = use & (answer >= 0)
            conditions = {
                "global": (use, "global"),
                "direct_failed": (use & (rr["direct"] < 1), "direct"),
                "first_gain": (use & (rr["direct"] == 1) & (rr["global"] < 1), "global"),
                "first_loss": (use & (rr["direct"] < 1) & (rr["global"] == 1), "direct"),
            }
            entry["pair"] = {
                k: pair_summary(take, answer, wrong[m], scores, change, raw, plans.generated, route)
                for k, (take, m) in conditions.items()
            }
    return out


def run():
    prior, _ = anchor.controls()
    plans = evaluation.construct()
    truth, _, group, axes, cells = evaluation.judge_inputs(plans)
    cells.update(masked_np=cells["c3"] & ~cells["e180"], masked_e180=cells["c3"] & cells["e180"])
    panel, masks = roster(choice.base.DATA)
    keep = masks["v13_C1C2"] | masks["c3"]
    reference = {k: v[keep] for k, v in anchors(choice.base.DATA, panel).items() if k != "v13_oracle"}
    x = plans.x.x["global"]
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as archive:
        inverse = archive["direct"][:, :4]
    raw = np.column_stack(
        (inverse, np.where(x[:, 2] == 1, np.nan, np.exp(-x[:, 0])), plans.table["writer_rank"].to_numpy())
    )
    result = {}
    for variant, active in (("full", np.ones(len(group), bool)), ("refit", ~exclusion(plans.ids, group))):
        result[variant] = {}
        for regime, axis in axes.items():
            fits = prior[variant]["fits"][regime]
            for label in np.unique(axis[active]):
                evaluation.partition(group, axis, active, label, fits[str(label)])
            output = analysis(plans, truth, raw, active, axis, fits, cells, group, reference)
            for key, values in output["scores"].items():
                if key in prior[variant]["scores"]:
                    for arm in ("global", "direct", *reference):
                        prefix = "transfer_" if regime == "libraries" and arm not in reference else ""
                        expected = prior[variant]["scores"][key][prefix + arm]
                        require(abs(expected - values[arm]) < 1e-12, f"changed {key} {arm}")
            result[variant][regime] = output
    return dict(
        **result,
        program=file_digest(Path(__file__)),
        source=attr.PRIMARY,
        scope="Frozen development decompositions only",
        term_names=NAMES,
        block_names=BLOCKS,
        margin_names=DETAIL,
        raw_names=RAW,
        route_names=attr.ROUTES,
        usage=process(),
    )


if __name__ == "__main__":
    report = run()
    with TARGET.open("x") as out:
        json.dump(report, out, allow_nan=False, separators=(",", ":"))
    for regime, grade in report["full"].items():
        for cell in ("exact", *POOLS):
            print(regime, cell, {k: round(v, 5) for k, v in grade["scores"][cell].items()})
    print(report["usage"])
