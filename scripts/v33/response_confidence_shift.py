"""Uncertainty on the frozen 9:1 conditional shift decomposition. No fitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_confidence as source
from scripts.v33 import response_confidence_grade as grade
from scripts.v33 import response_judge as local
from scripts.v33 import response_transfer as transfer
from scripts.v33.response_confidence_model import Z

REPORT = "6ca6713b785d1deb814538e807f05c7df076772646465b0643b56f0ea4033b2e"


def sample(groups, values, rng, draws):
    _, idx = np.unique(groups, return_inverse=True)
    n = idx.max() + 1
    total = np.zeros((n, values.shape[1]))
    np.add.at(total, idx, values)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.vstack([total.sum(axis=0), counts @ total])


def estimate(scans, assignment, gap, first, families, near, components, draws=grade.DRAWS):
    """Conditional error rates are computed per challenge, then within each resample."""
    require(
        scans.shape == assignment.shape == gap.shape == first.shape == families.shape
        and first.dtype == bool
        and near.shape == (len(components), 2),
        "mismatched rates",
    )
    rng = np.random.default_rng(117)
    oriented = near * [1.0, -1.0]
    base = sample(
        components,
        np.column_stack(((oriented < -Z).mean(1), (oriented > Z).mean(1), np.ones(len(near)))),
        rng,
        draws,
    )
    baseline = base[:, :2] / base[:, 2:3]
    direction = np.where(first, 1.0, -1.0)

    def loss(logits):
        return np.logaddexp(0, -direction * logits)

    nll = loss(assignment + Z)
    counts = sample(
        families,
        np.column_stack((first, ~first, scans * first, scans * ~first, nll - loss(gap), nll - loss(Z))),
        rng,
        draws,
    )
    valid = (counts[:, :2] > 0).all(1)
    require(valid[0] and valid.sum() > 1, "no valid resamples")
    kept = counts[valid]
    actual = kept[:, 2:4] / kept[:, :2]
    null = baseline[valid]
    losses = kept[:, 4:] / kept[:, :2].sum(axis=1, keepdims=True)
    values = np.column_stack((actual, null, actual - null, losses))
    keys = (
        "harm",
        "rescue",
        "near_harm",
        "near_rescue",
        "excess_harm",
        "excess_rescue",
        "nll_vs_direct",
        "nll_vs_prior",
    )
    bounds = np.quantile(values[1:], [0.025, 0.975], axis=0).T
    return dict(
        missing=int((~valid).sum()),
        estimates={
            k: dict(value=float(val), ci95=ci.tolist())
            for k, val, ci in zip(keys, values[0], bounds, strict=True)
        },
    )


def run():
    out = source.OUT / "shift.json"
    require(not out.exists(), "already checked")
    report = json.loads(checked(source.OUT / "report.json", REPORT).read_bytes())
    require(source.digest(Path(grade.__file__)) == report["code"], "grade code changed")
    spec = source.receipt(source.OUT, report["receipt"])
    held = grade.read_tape(spec["held"], "held", (3204, 2))["confidence"]
    votes = grade.read_tape(spec["transfer"], "transfer", (9212,))["confidence"]
    p = pl.read_parquet(
        checked(source.PAIR_PATH, local.PAIRS), columns=[*local.KEYS, "component", "fold", "similarity"]
    ).filter(pl.col("fold") == 0)
    require(local.roster_sha256(p) == local.ROSTER == spec["held"]["axis"], "changed near observations")
    near = p["similarity"].to_numpy() >= 0.5
    groups = p["component"].to_numpy()[near]
    transfer_meta = source.receipt(source.DIRECT, transfer.RECEIPT)
    with np.load(checked(source.DIRECT / "judge.npz", transfer_meta["judge"]), allow_pickle=False) as archive:
        fixed = dict(archive)
    off = source.array(source.DIRECT, transfer_meta, "off.npy")
    duel = source.array(source.DIRECT, transfer_meta, "duel_off.npy")
    eligible = transfer.eligibility(fixed, physics=True)["strict"]
    margin = transfer.aggregate(votes, off, duel, fixed["sign"])
    by_scan = votes * np.repeat(fixed["sign"], np.diff(duel))
    flip = transfer.means((by_scan < -Z).astype(float), duel)
    idx, a, b = fixed["pairs"].T
    gap = fixed["score"][a] - fixed["score"][b]
    first, second = fixed["truth"][a], fixed["truth"][b]
    result = {}
    for role in ("cross", "within"):
        use = eligible & fixed[role] & (first | second)
        rec = estimate(
            flip[use], margin[use], gap[use], first[use], fixed["family"][idx[use]], held[near], groups
        )
        base = report["results"]["strict_" + role]
        expected = base["shift"]["nine"]["rates"]
        for k in ("harm", "rescue"):
            np.testing.assert_allclose(
                rec["estimates"][k]["value"], expected["single"][k], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                rec["estimates"]["near_" + k]["value"], expected["near"][k], atol=1e-12, rtol=0
            )
        delta = base["details"]["confidence"]["conditional"]["nll"] - base["direct"]["nll"]
        np.testing.assert_allclose(delta, rec["estimates"]["nll_vs_direct"]["value"], atol=1e-12, rtol=0)
        result[role] = rec
        print(role, rec)
    payload = dict(report=REPORT, shifts=result, draws=grade.DRAWS, usage=process())
    print(source.publish(out, payload), payload["usage"])


if __name__ == "__main__":
    run()
