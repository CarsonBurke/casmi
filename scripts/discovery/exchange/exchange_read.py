"""Where is distinguishing evidence lost between feature signs and the native score?"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    catalogue_replay,
    challenge_grade,
    challenge_issue,
    exchange_roster,
    panel_nested,
    refit_model,
    rotation_grade_issue,
)
from scripts.discovery import inverse_writer as receipts
from scripts.discovery import inverse_writer_score as spectra
from scripts.discovery import round_grade as lab
from scripts.discovery.frontier_real import require

ROOT = exchange_roster.ROOT
AXES = "d4df94c86f0e2f07013b5f1320e38160269e8a99068415ac8275433d823350d0"
ARMS = challenge_grade.ARMS
FIELDS = ("evidence", "explicit", "residual", "native")


def axes():
    doc = rotation_grade_issue.read_receipt(ROOT / "axes.json", AXES)
    path = ROOT / "axes.npz"
    require(
        doc["code"] == receipts.digest(exchange_roster.__file__)
        and doc["reader"] == receipts.digest(lab.__file__)
        and doc["grade"] == lab.EXCHANGE
        and doc["bank"] == catalogue_replay.RECEIPT_SHA
        and doc["axes"] == receipts.digest(path)
        and doc["allow_promotion"] is False,
        "untrusted selection",
    )
    with np.load(path, allow_pickle=False) as data:
        require(set(data) == {"owners", "drawings"}, "unexpected correspondence")
        owners, drawings = data["owners"], data["drawings"]
    require(
        len(owners) == len(drawings) == doc["rows"] == 804
        and (np.diff(owners) > 0).all()
        and (np.diff(drawings) > 0).all(),
        "changed projection axes",
    )
    return owners, drawings


def binding(fit):
    files = (
        __file__,
        challenge_issue.__file__,
        rotation_grade_issue.__file__,
        spectra.__file__,
        refit.__file__,
    )
    return dict(
        axes=AXES,
        fit=fit,
        control=challenge_grade.FIT,
        catalogue=catalogue_replay.RECEIPT_SHA,
        arms=list(ARMS),
        code=[receipts.digest(f) for f in files],
        allow_promotion=False,
    )


@torch.inference_mode()
def project(fit):
    start = perf_counter()
    refit_model.configure()
    owners, drawings = axes()
    plan = panel_nested.Plan()
    models = {ARMS[0]: rotation_grade_issue.load(plan, challenge_grade.FIT)["pair"]}
    models.update(challenge_issue.load(plan, fit))
    require(tuple(models) == ARMS, "model mismatch")
    indices, weight = spectra.observed(plan, owners)
    bank = catalogue_replay.load()
    packed = torch.tensor(bank.bits[drawings], device="cuda")
    bits = refit.unpack(packed, torch.arange(7, -1, -1, device="cuda").byte()).float()
    torch.cuda.synchronize()
    ready = perf_counter()
    records = {}
    for key, model in models.items():
        query, logits = model.spectrum(indices, weight, kernel=refit_model.KERNEL)
        column = model.candidate(bits)
        values = (
            logits - model.prior,
            query[:, : refit.BITS] @ column[:, : refit.BITS].T,
            query[:, refit.BITS :] @ column[:, refit.BITS :].T,
            query @ column.T,
        )
        records.update({f"{key}_{k}": v for k, v in zip(FIELDS, values, strict=True)})
    require(torch.stack([v.isfinite().all() for v in records.values()]).all().item(), "nonfinite scores")
    projected = perf_counter()
    path = ROOT / "read.npz"
    with path.open("xb") as f:
        np.savez(f, **{k: v.cpu().numpy() for k, v in records.items()})
    return dict(
        binding=binding(fit),
        payload=receipts.digest(path),
        load_s=ready - start,
        project_s=projected - ready,
        seal_s=perf_counter() - projected,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def feature_metrics(evidence, bits, rows, cols):
    """Mean over varying features within each pair, keeping equal pair weights."""
    left, right = cols.T
    i, k = np.nonzero(bits[left] != bits[right])
    sign = np.where(bits[left[i], k], 1.0, -1.0)
    u = sign * evidence[rows[i, 0], k]
    v = -sign * evidence[rows[i, 1], k]
    support = np.bincount(i, minlength=len(rows))

    def mean(x):
        total = np.bincount(i, weights=x, minlength=len(rows))
        return np.divide(total, support, out=np.zeros(len(rows)), where=support > 0)

    loss = 0.5 * (np.logaddexp(0.0, -u) + np.logaddexp(0.0, -v))
    cost = loss - np.logaddexp(0.0, -0.5 * (u + v))
    require((cost >= -1e-12).all(), "violates convexity")
    return dict(
        empty=(support == 0).astype(float),
        assigned=mean(lab.exchange.credit(u, v)),
        both=mean((u > 0) & (v > 0)),
        directional=mean(0.5 * ((u > 0).astype(float) + (v > 0))),
        bce=mean(loss),
        midpoint_cost=mean(cost),
        pooled_both=((mean(u) > 0) & (mean(v) > 0)).astype(float),
    )


def both(values):
    aa, ab, bb, ba = values
    return (aa > ab) & (bb > ba)


def compare(arrays, bits, rows, cols, reference):
    metrics = feature_metrics(arrays["evidence"], bits, rows, cols)
    idx = rows[:, [0, 0, 1, 1]].T, cols[:, [0, 1, 1, 0]].T
    measured = {key: arrays[key][idx].astype(float) for key in FIELDS[1:]}
    native = measured["native"]
    replay = np.abs(native - reference)
    components = np.abs(native - measured["explicit"] - measured["residual"])
    require(replay.max() < 5e-5 and components.max() < 5e-5, "native scores not reproduced")
    full = both(reference)
    explicit = both(measured["explicit"])
    residual = both(measured["residual"])
    metrics.update(
        explicit_both=explicit.astype(float),
        residual_both=residual.astype(float),
        native_both=full.astype(float),
        lost=(explicit & ~full).astype(float),
        rescued=(~explicit & full).astype(float),
    )
    return metrics, dict(
        replay=float(replay.max()),
        components=float(components.max()),
        changed_both=int((both(native) != full).sum()),
    )


def grade(fit, pin, issued):
    doc = rotation_grade_issue.read_receipt(ROOT / "read.json", pin)
    path = ROOT / "read.npz"
    require(
        doc["binding"] == binding(fit) and doc["payload"] == receipts.digest(path), "changed score release"
    )
    owners, drawings = axes()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    slots, family, pairs, subsets, _ = lab.reciprocal_indices(c)
    expected = exchange_roster.axes(c, pairs)
    require(np.array_equal(owners, expected[0]) and np.array_equal(drawings, expected[1]), "wrong subset")
    rows, cols = np.searchsorted(owners, c.bank.owners[pairs]), np.searchsorted(drawings, c.answers[pairs])
    bits = np.unpackbits(c.bank.bits[drawings], axis=1, bitorder="big")
    tape, _ = challenge_grade.scores(issued, fit)
    results, errors = [], {}
    with np.load(path, allow_pickle=False) as source:
        require(set(source) == {f"{arm}_{key}" for arm in ARMS for key in FIELDS}, "unexpected projection")
        for arm, prices in zip(ARMS, tape, strict=True):
            arrays = {k: source[f"{arm}_{k}"] for k in FIELDS}
            require(
                all(
                    v.shape == (len(owners), refit.BITS if k == "evidence" else len(drawings))
                    and v.dtype == np.float32
                    and np.isfinite(v).all()
                    for k, v in arrays.items()
                ),
                "bad matrix",
            )
            metrics, errors[arm] = compare(arrays, bits, rows, cols, prices[slots])
            results.append(metrics)
    output = {}
    for cell, keep in subsets.items():
        groups = lab.exchange.component_labels(family[keep])
        metrics = {key: np.column_stack([r[key][keep] for r in results]) for key in results[0]}
        output[cell] = challenge_grade.summarize(ARMS, groups, metrics)
    return dict(
        issue=issued,
        projection=pin,
        binding=doc["binding"],
        grader=receipts.digest(challenge_grade.__file__),
        answers=catalogue_replay.ANSWER_SHA,
        errors=errors,
        cells=output,
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--read")
    parser.add_argument("--issued")
    args = parser.parse_args()
    require(bool(args.read) == bool(args.issued), "provide both grade pins")
    with usage.Scope() as scope:
        doc = grade(args.fit, args.read, args.issued) if args.read else project(args.fit)
    doc.update(usage=usage.process(), scope=scope.report())
    print({k: v for k, v in doc.items() if k not in ("binding", "cells")})
    receipts.stamp(ROOT / ("grade.json" if args.read else "read.json"), doc)


if __name__ == "__main__":
    main()
