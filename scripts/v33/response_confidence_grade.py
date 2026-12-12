"""External evaluation of frozen confidence logits. No fitting or threshold search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_confidence as source
from scripts.v33 import response_judge as local
from scripts.v33 import response_transfer as transfer
from scripts.v33.response_confidence_model import ARMS, Z

OFFSETS = {"even": 0.0, "nine": Z, "nineteen": np.log(19.0)}
DRAWS = 4096


def read_tape(row, role, shape):
    require(row["reversed_exact"] and row["count"] == np.prod(shape), "unverified vote axis")
    path = checked(source.OUT / (role + ".npz"), row["sha256"])
    with np.load(path, allow_pickle=False) as archive:
        require(tuple(archive.files) == ARMS, "changed model roster")
        result = {}
        for k in ARMS:
            a = archive[k]
            require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), "invalid logits")
            result[k] = a.astype(float)
    return result


def intervals(delta, groups):
    ix, sample = local.component_draws(groups, DRAWS)
    total = np.zeros((sample.shape[1], delta.shape[1]))
    np.add.at(total, ix, delta)
    resampled = (sample @ total) / (sample @ np.bincount(ix))[:, None]
    return np.quantile(resampled, [0.025, 0.975], axis=0).T


def reference(logits):
    """Expected error and recovery rates conditional on who the favorite names.

    Reorient each measured scan's evidence toward its own answer. Under an
    independent favorite the same distribution would apply in either group.
    """
    signed = np.asarray(logits) * np.array([1, -1])
    return {
        k: {
            "harm": float((signed < -z).mean()),
            "rescue": float((signed > z).mean()),
        }
        for k, z in OFFSETS.items()
    }


def measured(spec):
    held = read_tape(spec, "held", (3204, 2))
    p = pl.read_parquet(
        checked(source.PAIR_PATH, local.PAIRS), columns=[*local.KEYS, "component", "fold", "similarity"]
    ).filter(pl.col("fold") == 0)
    require(local.roster_sha256(p) == local.ROSTER == spec["axis"], "wrong local roster")
    cells = {}
    for name, take in (("all", np.ones(len(p), bool)), ("near", p["similarity"].to_numpy() >= 0.5)):
        rows, deltas = {}, {}
        for arm, votes in held.items():
            a = votes[take]
            metrics = local.measures(a)
            rows[arm] = {
                **{k: float(metrics[k].mean()) for k in ("single", "both", "exchange", "nll")},
                "null": reference(a),
            }
            deltas[arm] = np.column_stack([metrics["single"], metrics["nll"]])
        groups = p["component"].to_numpy()[take]
        diff = deltas["confidence"] - deltas["temperature"]
        require(len(groups) == (3204 if name == "all" else 261), "changed group")
        cells[name] = dict(
            n=len(groups),
            results=rows,
            delta=diff.mean(axis=0).tolist(),
            single_nll_ci95=intervals(diff, groups).tolist(),
        )
    return cells


def policies(margins, gap):
    """Pure policy. Only the last arm receives Direct's own nonnegative gap."""
    require(np.isfinite(gap).all() and (gap > 0).all(), "expected strict incumbent order")
    return {
        **{k: v + Z for k, v in margins.items()},
        "even": margins["confidence"],
        "nineteen": margins["confidence"] + OFFSETS["nineteen"],
        "add_direct": margins["confidence"] + gap,
    }


def rates(flip, first, second):
    require(first.any() and second.any() and not (first & second).any(), "both outcome groups required")
    return {"harm": float(flip[first].mean()), "rescue": float(flip[second].mean())}


def decompose(values, exposure, opportunity, actual):
    # The two utility masses already include different class frequencies, the
    # owner mixture and the nominal sizes of all score swaps.
    net = {k: opportunity * v["rescue"] - exposure * v["harm"] for k, v in values.items()}
    net["weighted"] = actual
    return {
        "rates": values,
        "net": net,
        "condition_change": net["single"] - net["near"],
        "pooling_change": net["duel"] - net["single"],
        "value_covariance": actual - net["duel"],
    }


def diagnostics(scores, first, second):
    use = first | second
    toward_answer = np.where(first[use], scores[use], -scores[use])
    return dict(
        nll=float(np.logaddexp(0, -toward_answer).mean()),
        brier=float(np.square(expit(-toward_answer)).mean()),
        predicted_challenges=float(expit(-scores[use]).sum()),
        actual_challenges=int(second.sum()),
        auc=transfer.legacy.rank_auc(scores[first], scores[second]),
    )


def grade_slots(fixed, take, decisions, single, reference_rows):
    """Use the original 845 denominator for RR, and only occupied pairs for confidence."""
    pairs = fixed["pairs"][take]
    idx, a, b = pairs.T
    first, second = fixed["truth"][a], fixed["truth"][b]
    require(first.any() and second.any(), "no support")
    masked = fixed["masked"]
    groups = {"member": ~masked[idx], "masked": masked[idx]}
    outcomes = {"direct": fixed["prior_rr"]}
    details = {}
    gap = fixed["score"][a] - fixed["score"][b]
    comparisons = []
    for arm, raw in decisions.items():
        score = raw[take]
        outcomes[arm], row = transfer.legacy.readout(
            fixed["start"],
            fixed["score"],
            fixed["truth"],
            fixed["prior_rr"],
            pairs,
            score,
            fixed["weight"],
            groups,
        )
        details[arm] = dict(**row["all"], conditional=diagnostics(score, first, second))
        comparisons.append((arm, "direct"))
    comparisons.extend(("confidence", k) for k in decisions if k != "confidence")
    paired_read = paired(
        fixed["family"],
        {"v13_C1C2": ~masked, "c3": masked, "v13_C3": masked},
        outcomes,
        comparisons,
        draws=DRAWS,
    )
    for label, row in details.items():
        rec = paired_read["contrasts"][label + " - direct"]
        require(np.isclose(row["net"], rec["exact"]["delta"]), "changed outcome weights")
        row.update(ci95=rec["exact"]["ci95"], member=rec["v13_C1C2"]["delta"], masked=rec["c3"]["delta"])
    decomposition = {}
    for label, kind in (("even", "even"), ("confidence", "nine"), ("nineteen", "nineteen")):
        cost = details[label]
        values = dict(
            all=reference_rows["all"]["results"]["confidence"]["null"][kind],
            near=reference_rows["near"]["results"]["confidence"]["null"][kind],
            single=rates(single[kind][take], first, second),
            duel=rates(decisions[label][take] < 0, first, second),
        )
        decomposition[kind] = decompose(values, cost["at_risk"], cost["ceiling"], cost["net"])
    return dict(
        direct=diagnostics(gap, first, second),
        details=details,
        shift=decomposition,
        contrasts={k: v["exact"] for k, v in paired_read["contrasts"].items()},
    )


def run(sha):
    out = source.OUT / "report.json"
    require(not out.exists(), "already graded")
    spec = source.receipt(source.OUT, sha)
    fit = json.loads(checked(source.OUT / "fit.json", spec["fit"]).read_bytes())
    require(
        fit["sources"] == source.sources()
        and spec["projection"] == source.DIRECT_SHA == transfer.RECEIPT
        and spec["physical"] == source.FINALISTS,
        "wrong input binding",
    )
    meta = source.receipt(source.DIRECT, transfer.RECEIPT)
    require(
        spec["transfer"]["axis"]
        == {k: meta["files"][k] for k in ("rows.npy", "scan_ids.npy", "duel_off.npy", "off.npy")},
        "wrong transfer axis",
    )
    tape = read_tape(spec["transfer"], "transfer", (9212,))
    measured_result = measured(spec["held"])
    off = source.array(source.DIRECT, meta, "off.npy")
    duel = source.array(source.DIRECT, meta, "duel_off.npy")
    with np.load(checked(source.DIRECT / "judge.npz", meta["judge"]), allow_pickle=False) as m:
        fixed = dict(m)
    eligible = transfer.eligibility(fixed, physics=True)
    a, b = fixed["pairs"][:, 1:].T
    margins = {k: transfer.aggregate(v, off, duel, fixed["sign"]) for k, v in tape.items()}
    decisions = policies(margins, fixed["score"][a] - fixed["score"][b])
    scan = tape["confidence"] * np.repeat(fixed["sign"], np.diff(duel))
    single = {k: transfer.means((scan < -z).astype(float), duel) for k, z in OFFSETS.items()}
    results = {}
    for screen in ("strict", "unseen_formula"):
        for channel in ("cross", "within"):
            take = eligible[screen] & fixed[channel]
            key = screen + "_" + channel
            results[key] = grade_slots(fixed, take, decisions, single, measured_result)
    output = dict(
        receipt=sha,
        selection_eligible=False,
        measured=measured_result,
        results=results,
        draws=DRAWS,
        code=source.digest(Path(__file__)),
        judge=source.digest(Path(transfer.__file__)),
        closure=transfer.CLOSURE,
        usage=process(),
    )
    print("report", source.publish(out, output), output["usage"])
    for name, row in measured_result.items():
        print(name, row["delta"], row["single_nll_ci95"])
        for k, v in row["results"].items():
            print(k, v["single"], v["nll"], v["both"], v["exchange"])
    for name, row in results.items():
        print(name, "direct", row["direct"], row["shift"]["nine"])
        for k, v in row["details"].items():
            print(
                k,
                v["duels"],
                v["wrong_flips"],
                v["correct_flips"],
                v["net"],
                v["ci95"],
                v["conditional"]["auc"],
                v["conditional"]["nll"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    run(parser.parse_args().receipt)
