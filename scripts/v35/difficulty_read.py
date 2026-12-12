"""Read the frozen unlabelled FoldA grids. Never open score grades or a development answer map."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.v34 import nomination, nomination_grid, nomination_hold_grid
from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_physics as physical
from scripts.v34.nomination_hold_issue import GRID_SHA, TRAIN_GRID, VERIFY_SHA
from scripts.v35 import difficulty, slates

DEST = Path("data/tmp/v35_difficulty_20261211")
PACKED = ("charge", "domain_id", "precursor_mz", "ce")


def observation(data, acquisition):
    return difficulty.summarize(
        data["start"],
        data["ion_off"],
        data["obs"],
        data["global"][:, 0],
        charge=acquisition["charge"],
        domain=acquisition["domain_id"],
        mz=acquisition["precursor_mz"],
        ce=acquisition["ce"],
    )


def library(held):
    signed = physical.receipt(nomination_grid.ROOT, TRAIN_GRID)
    p = pl.read_parquet(checked(nomination.PAIR_PATH, signed["pairs"]), columns=["s", "t", "fold"])
    part = p.filter((pl.col("fold") == 0) == held)
    ids = part.select("s", "t").to_numpy().ravel().astype(np.int64)
    fold = np.repeat(part["fold"].to_numpy(), 2)
    if held:
        root = nomination_hold_grid.held.ROOT
        archive = json.loads(checked(root / "verified.json", VERIFY_SHA).read_bytes())
        _, data = nomination_hold_grid.load(GRID_SHA)
        require(
            archive["sha"] == GRID_SHA
            and all(
                nomination_hold_grid.digest(data[k]) == archive["arrays"][k]
                for k in ("start", "ion_off", "global", "obs")
            ),
            "changed held physical observations",
        )
        meta = physical.receipt(nomination_hold_grid.ROOT, GRID_SHA)
        expected = meta["identity"]["axes"]["scans"]
    else:
        data = nomination_grid.load(TRAIN_GRID)
        expected = signed["arrays"]["scans"]
    require(hashlib.sha256(ids).hexdigest() == expected, "changed acquisition order")
    acquisition = {}
    signatures = {}
    for k in PACKED:
        x = np.load(nomination.SPECTRA / f"{k}.npy", mmap_mode="r", allow_pickle=False)[ids]
        signatures[k] = hashlib.sha256(x[np.argsort(ids)]).hexdigest()
        if not held:
            require(signatures[k] == signed["spectra"][k], "changed fit acquisition metadata")
        acquisition[k] = x
    return observation(data, acquisition), fold, signatures


def direct():
    data = slates.transfer()
    meta = physical.receipt(grid.TRANSFER, grid.TRANSFER_SHA)
    projection = physical.receipt(grid.ROOT, slates.PROJECTION)
    correct = physical.receipt(slates.domains.ROOT, slates.PHYSICS)
    acquisition = dict(domain_id=np.array(correct["domain_id"]))
    for k in ("charge", "precursor_mz", "ce"):
        file = f"spectra/{k}.npy"
        acquisition[k] = np.load(checked(grid.TRANSFER / file, meta["files"][file]), allow_pickle=False)
    path = checked(grid.ROOT / "scan_owner.npy", projection["files"]["scan_owner.npy"])
    owners = np.load(path, allow_pickle=False)
    require(owners.shape == (2053,) and np.array_equal(np.unique(owners), np.arange(845)), "wrong owners")
    return observation(data, acquisition), owners


def summary(scans):
    def quantiles(values):
        good = values[np.isfinite(values)]
        return np.quantile(good, [0.1, 0.5, 0.9]).tolist() if len(good) else []

    def mean_four(values):
        x = values[scans.width >= 4]
        return float(x.mean()) if len(x) else None

    return dict(
        n=len(scans.width),
        counts={
            k: dict(zip(*[v.tolist() for v in np.unique(getattr(scans, k), return_counts=True)], strict=True))
            for k in ("width", "domain", "charge")
        },
        q10_50_90={
            k: quantiles(getattr(scans, k))
            for k in ("gap", "concentration", "energy", "mz", "peaks", "overlap")
        },
        missing_energy=int(np.isnan(scans.energy).sum()),
        missing_overlap=int(np.isnan(scans.overlap).sum()),
        empty=int((scans.peaks == 0).sum()),
        pair_boundary_tie=int(scans.top_pair_tie.sum()),
        ambiguous=float((scans.gap <= 1).mean()),
        leader_kept_four=mean_four(scans.keep_four),
        uniform_four=mean_four(scans.any_four),
        mean_concentration=float(scans.concentration.mean()),
    )


def matched(reference, scans):
    result = {}
    for dims, name in ((2, "acquisition"), (4, "with_peak_support"), (5, "with_gap")):
        distance, index = difficulty.nearest(reference.coordinates(), scans.coordinates(), dims)
        accepted = distance <= 1
        src = index[accepted]
        info = dict(n=int(accepted.sum()), unique=int(len(np.unique(src))))
        if len(src):
            used = np.bincount(src)
            matched_fits, targets = reference.take(src), scans.take(accepted)
            info.update(
                max_reuse=int(used.max()),
                effective_reference=float(len(src) ** 2 / (used @ used)),
                reference=summary(matched_fits),
                target=summary(targets),
                delta_keep_four=float((targets.keep_four - matched_fits.keep_four).mean()),
                delta_uniform_four=float((targets.any_four - matched_fits.any_four).mean()),
            )
        result[name] = info
    return result


def coverage(detector, scans, owner=None):
    masks = detector.inspect(scans)
    for pct in (50, 90):
        strong = scans.concentration >= pct / 100
        masks[f"share_{pct}"] = strong
        masks[f"accepted_share_{pct}"] = strong & masks["accepted"]
    out = {}
    for k, take in masks.items():
        item = dict(count=int(take.sum()), fraction=float(take.mean()))
        if owner is not None:
            rate = np.bincount(owner, weights=take) / np.bincount(owner)
            item.update(
                owner_mean=float(rate.mean()),
                any=int((rate > 0).sum()),
                majority=int((rate > 0.5).sum()),
                every=int((rate == 1).sum()),
            )
        out[k] = item
    return out


def run(folder):
    fit, fold, training_meta = library(False)
    require(len(fold) == 27292 and (fit.width >= 4).sum() == 13730, "wrong training population")
    multi = fit.width >= 4
    reference = fit.take(multi & (fold != 4))
    calibration = fit.take(multi & (fold == 4))
    detector = difficulty.Detector.calibrate(reference, calibration)
    model = folder / "detector.npz"
    detector.save(model)
    detector = difficulty.Detector.load(model)
    report = dict(
        inputs=dict(
            projection=slates.PROJECTION,
            physics=slates.PHYSICS,
            train=TRAIN_GRID,
            held=GRID_SHA,
            fit_acquisition=training_meta,
        ),
        source=[file_digest(Path(p)) for p in (difficulty.__file__, __file__)],
        fit=summary(fit),
        fit_multi=summary(fit.take(multi)),
        reference=summary(reference),
        calibration=summary(calibration),
        calibration_coverage=coverage(detector, calibration),
        detector=dict(
            file=file_digest(model),
            radius=detector.radius,
            minimum_gap=detector.minimum_gap,
            examples=len(detector.reference),
        ),
        label_free=True,
        allow_promotion=False,
    )
    # The complete detector is sealed before either comparison role is inspected.
    held, held_fold, held_meta = library(True)
    require(len(held_fold) == 6408 and (held.width >= 4).sum() == 2998, "wrong held population")
    report["inputs"]["held_acquisition"] = held_meta
    panel, owner = direct()
    report["local_all"] = summary(held)
    for name, scans, ids in (("local", held.take(held.width >= 4), None), ("panel", panel, owner)):
        require((scans.width >= 4).all(), "unexpected binary control")
        report[name] = dict(
            summary=summary(scans),
            coverage=coverage(detector, scans, ids),
            matches=matched(reference, scans),
        )
    report["panel_by_instrument"] = {}
    for domain in np.unique(panel.domain):
        sub = panel.take(panel.domain == domain)
        report["panel_by_instrument"][str(domain)] = dict(
            summary=summary(sub), coverage=coverage(detector, sub)
        )
    return report


if __name__ == "__main__":
    if DEST.exists():
        raise FileExistsError(DEST)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        stage = Path(tmp) / "sealed"
        stage.mkdir()
        with Scope() as scope:
            result = run(stage)
        result.update(scope=scope.report(), usage=process())
        (stage / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.rename(stage, DEST)
    for k in ("local", "panel"):
        print(k, result[k]["summary"], result[k]["coverage"]["accepted"])
    print(result["detector"], result["usage"])
