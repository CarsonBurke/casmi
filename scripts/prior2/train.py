"""Fit and calibrate two guarded, structure-only formula priors."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.metric import grouped_rr
from casmi.prior2.choice import ChoiceSets, calibrate, fingerprint_matrix, fit
from casmi.prior2.packed_store import PackedStore
from scripts.prior2.choice_sets import HEADS


def load_choices(root, manifest, split):
    choices = []
    for head in HEADS:
        name = f"{head}-{split}.npz"
        path = root / name
        if receipt.file_digest(path) != manifest["outputs"][name]:
            raise ValueError(f"{path} does not match the signed choice sets")
        with np.load(path) as table:
            choices.append(tuple(table[field] for field in ("rows", "offsets", "weights", "groups")))
    return choices


def indexed_choices(fp, data):
    rows = np.unique(np.concatenate([values[0] for values in data]))
    alternatives = [
        ChoiceSets(np.searchsorted(rows, ids).astype(np.int32), offsets, weights)
        for ids, offsets, weights, _ in data
    ]
    return fingerprint_matrix(fp.take(rows)), alternatives


def subset(choice, take):
    starts = choice.offsets[:-1][take]
    sizes = np.diff(choice.offsets)[take]
    offsets = np.r_[0, sizes.cumsum()]
    index = np.arange(offsets[-1]) + np.repeat(starts - offsets[:-1], sizes)
    return ChoiceSets(choice.alternatives[index], offsets, choice.weights[take])


def held_report(scores, candidates, groups):
    fold = groups % 2
    calibrated = np.empty(len(groups), dtype=np.float64)
    confidence = np.empty_like(calibrated)
    correctness = np.empty_like(calibrated)
    rr = np.empty_like(calibrated)
    scales = []
    for side in range(2):
        scale, _ = calibrate(scores, subset(candidates, fold == 1 - side))
        scales.append(scale)
        evaluation = subset(candidates, fold == side)
        logits = scale * scores[evaluation.alternatives]
        starts = evaluation.offsets[:-1]
        sizes = np.diff(evaluation.offsets)
        logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes)
        normalizer = np.add.reduceat(np.exp(logits), starts)
        calibrated[fold == side] = np.log(normalizer) - logits[starts]
        confidence[fold == side] = 1 / normalizer
        correctness[fold == side] = (logits[starts] == 0) / np.add.reduceat(logits == 0, starts)
        truth = np.zeros(len(logits), dtype=bool)
        truth[starts] = True
        rr[fold == side] = grouped_rr(starts, truth, logits)
    scale, _ = calibrate(scores, candidates)
    normalized = candidates.weights / candidates.weights.sum()
    widths = np.diff(candidates.offsets)
    bands = {
        "le100": widths <= 100, "101_to_500": (widths > 100) & (widths <= 500),
        "501_to_2500": (widths > 500) & (widths <= 2500), "gt2500": widths > 2500,
    }
    report = {
        "cases": len(groups), "formulas": int(len(np.unique(groups))),
        "temperature_scale": scale, "oof_scales": scales,
        "conditional_nll": float(np.dot(normalized, calibrated)),
        "uniform_nll": float(np.dot(normalized, np.log(widths))),
        "uncalibrated_nll": candidates.loss_gradient(scores)[0],
        "source_weighted_rr25": float(np.dot(normalized, rr)),
        "top1_confidence": float(np.dot(normalized, confidence)),
        "top1_accuracy_expected_ties": float(np.dot(normalized, correctness)),
        "by_formula_width": {
            name: {
                "cases": int(take.sum()),
                "conditional_nll": float(np.average(calibrated[take], weights=normalized[take])),
                "uniform_nll": float(np.average(np.log(widths[take]), weights=normalized[take])),
            }
            for name, take in bands.items() if take.any()
        },
    }
    return scale, report


def build(data, choices, out):
    manifest_path = choices / "choices.json"
    manifest = json.loads(manifest_path.read_text())
    fp_path = data / "e2s/isomers/fp.npy"
    fingerprints = PackedStore(fp_path, workers=4)
    train = load_choices(choices, manifest, "fit")
    features, fit_sets = indexed_choices(fingerprints, train)
    coefficients, fit_stats = fit(features, fit_sets)
    fit_stats.update({"distinct_candidates": features.shape[0], "nonzero_features": features.nnz})
    del features, fit_sets, train
    held = load_choices(choices, manifest, "held")
    features, held_sets = indexed_choices(fingerprints, held)
    report = {}
    scales = []
    for name, (_, _, _, groups), choice, coef in zip(HEADS, held, held_sets, coefficients, strict=True):
        scale, report[name] = held_report(features @ coef, choice, groups)
        scales.append(scale)
    np.savez(out / "model.npz", heads=np.asarray(HEADS), coefficients=coefficients, scale=np.asarray(scales))
    return {"fit": fit_stats, "calibration": report, "choices": receipt.file_digest(manifest_path),
            "output": receipt.file_digest(out / "model.npz")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("choices", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".prior2-fit-") as stage:
        staging = Path(stage)
        with usage.Scope(whole=True, interval=.05) as scope:
            result = build(args.data, args.choices, staging)
        io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        receipt.write(staging / "fit.json", result | {
            "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
            "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
        })
        staging.rename(args.out)


if __name__ == "__main__":
    main()
