"""Authenticate and compare the two frozen V34 nomination score scales."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v34 import nomination, nomination_grid, nomination_model, slate_inputs
from scripts.v34 import slate_physics as physical
from scripts.v35 import likelihood_scale as parts
from scripts.v35 import slates
from scripts.v35.likelihood_scale import require

ROOT = Path("data/tmp/v35_likelihood_scale_20261211")
FIT = "9f8c774f429b684a4e93fc4678cf4d4f254fa7136d26a20d9a3e9ca24d331c8e"
TRAIN = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"
ISSUED = "168011a3b47b89b7bd2c5c4e0a588a7124217ce8738b5e9669f815abfb682369"
CONFIG = Path("runs/forward_v10_oof2fold/full/foldA/stage1/config.json")
SURVEY = "1bf92d3b9ef797b61a3b5cedcdf9011f95e06bdecd8925dcaa5020540a825303"
CONDITIONS = ("ce", "charge", "precursor_mz", "adduct_id")


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def formulas(values):
    names, index = np.unique(np.asarray(values, dtype=str), return_inverse=True)
    # Read the existing formula column. Never parse a candidate structure.
    mass = np.array([formula_mass(parse_formula(name)) if name else np.nan for name in names])
    return mass[index]


def ppm(neutral, scan, conditions, adducts):
    pmz = conditions["precursor_mz"]
    a = conditions["adduct_id"]
    out = np.empty(len(scan))
    require(a.min() >= 0 and a.max() < len(adducts) and np.isfinite(pmz).all(), "invalid adduct metadata")
    for key in np.unique(a):
        item = parse_adduct(adducts[key])
        require(item and (conditions["charge"][a == key] == item.charge).all(), "recorded charge differs")
        at = a[scan] == key
        theoretical = item.ion_mz(neutral[at])
        out[at] = (pmz[scan[at]] - theoretical) / theoretical * 1e6
    return out


def fit_data(cfg, meta):
    p, ids, _ = nomination.roster()
    support = {}
    for name in (*CONDITIONS, "domain_id"):
        v = np.load(nomination.SPECTRA / (name + ".npy"), mmap_mode="r", allow_pickle=False)[ids]
        require(sha(v[np.argsort(ids)]) == meta["spectra"][name], "different acquisition order")
        support[name] = v
    d = nomination_grid.load(TRAIN)
    scan = np.repeat(np.arange(len(ids)), np.diff(d["start"]))
    mass = np.repeat(formulas(p["formula"].to_numpy()), 2)[scan]
    return d, support, ppm(mass, scan, support, cfg["adducts"]), mass


def direct_data(cfg, meta):
    from scripts.v34 import slate_drawings

    # Only acquisition metadata and offer chemistry are retained from this reconstruction.
    table, _, _, obs = slate_drawings.source()
    formula = table["physical_formula"].to_numpy()
    grid = physical.receipt(slate_inputs.ROOT, slates.PROJECTION)
    require(obs["slots"].item() == grid["slots"], "wrong Direct slot bindings")
    del table, obs
    d = slates.transfer()
    off, slot_instance, _ = slates.assignment()
    slots = np.empty(len(slot_instance), int)
    slots[slot_instance] = np.repeat(np.arange(len(off) - 1), np.diff(off))
    f = "formula_id.npy"
    original = np.load(checked(slate_inputs.ROOT / f, grid["files"][f]), allow_pickle=False)
    require(np.array_equal(slate_inputs.formula_groups(formula), original), "different Direct formula axis")
    mass = formulas(formula)[slots]
    transfer = physical.receipt(slate_inputs.TRANSFER, slate_inputs.TRANSFER_SHA)
    support = {"domain_id": np.array(meta["domain_id"])}
    for name in CONDITIONS:
        path = "spectra/" + name + ".npy"
        support[name] = np.load(
            checked(slate_inputs.TRANSFER / path, transfer["files"][path]), allow_pickle=False
        )
    scan = np.repeat(np.arange(len(d["start"]) - 1), np.diff(d["start"]))
    return d, support, ppm(mass, scan, support, cfg["adducts"]), mass


def scopes(conditions, idx, pairs, errors, masses):
    e = conditions["ce"][idx].astype(float)
    valid = np.isfinite(e) & (e > 0)
    count = valid.sum(axis=1)
    energy = np.where(valid, e, 0).sum(axis=1) / count.clip(min=1)
    charge = conditions["charge"][idx]
    tims = (conditions["domain_id"][idx] == 0) & (charge == 1)
    mz = conditions["precursor_mz"][idx]
    support = tims & (mz >= 275) & (mz <= 360)
    same40 = support & (count == 1) & (abs(energy - 40) < 0.1)
    near = np.max(abs(errors[pairs]), axis=1) <= 10
    equal = abs(parts.difference(masses[pairs])) < 1e-7
    return dict(
        all=np.ones(len(idx), bool),
        both_10ppm=near,
        same_mass=equal,
        matched40=same40 & near,
        exact40=same40,
        energy20=tims & (count == 1) & (abs(energy - 20) < 0.1),
        energy40=tims & (count == 1) & (abs(energy - 40) < 0.1),
        energy60=tims & (count == 1) & (abs(energy - 60) < 0.1),
        stepped=count > 1,
        missing=count == 0,
        positive_tims=tims,
        negative=charge < 0,
        mass_changed=~equal & np.isfinite(errors[pairs]).all(axis=1),
    )


def parity(scores):
    root = nomination.OUT / "slate_domains"
    meta = physical.receipt(root, ISSUED)
    off, rows, stamp = slates.assignment()
    require(
        stamp == meta["slots"] and meta["model"] == FIT and meta["physics"] == slates.PHYSICS,
        "old score axis",
    )
    with np.load(checked(root / "scores.npz", meta["predictions"]), allow_pickle=False) as f:
        prior = f["nomd_complete"]
    values = np.add.reduceat(scores[rows], off[:-1]) / np.diff(off)
    drift = np.max(abs(values - prior))
    require(len(values) == 34615 and drift < 1e-10, "archive scale mismatch")
    return dict(n=len(prior), max_abs=float(drift))


def assess(model, packed, *, fit, expected):
    d, conditions, errors, masses = packed
    d.pop("candidate", None)
    start = d["start"]
    width = np.diff(start)
    raw = d["global"][:, 0].astype(float)
    info = parts.validate_global(d["global"])
    x = nomination_model.features(start, d["ion_off"], d["obs"], d["global"])
    rms = np.sqrt((np.add.reduceat(x * x, start[:-1], axis=0) / width[:, None]).mean(axis=0))
    info["rms"] = rms[:4].tolist()
    if fit:
        scales = np.where(rms > 1e-8, rms, 1)
        np.testing.assert_allclose(scales, model["scale"], atol=1e-12, rtol=0)
        info["scale_error"] = float(abs(scales - model["scale"]).max())
    info["clipped_fraction"] = float((abs(x / model["scale"]) >= 8).mean())
    result = parts.learned(x, raw, model)
    del x
    if not fit:
        info["signed_complete"] = parity(result["complete"])
    use, opponents = parts.opponents(start, raw)
    first = opponents["top"][:, 0]
    err = abs(errors[first])
    all_slots = np.repeat(width >= 4, width)
    info["ppm"] = dict(
        n=len(use),
        known=int(np.isfinite(err).sum()),
        leader=parts.quantiles(err),
        leader_near=int((err <= 10).sum()),
        all=parts.quantiles(abs(errors[all_slots])),
        slots_near=int(np.sum(abs(errors[all_slots]) <= 10)),
        slots=int(all_slots.sum()),
    )
    first_two = opponents["top"]
    coarse = parts.difference(np.rint(raw[first_two] * 1000)) / 1000
    np.testing.assert_allclose(parts.quantiles(coarse), expected["q10_50_90"]["gap"], atol=1e-12, rtol=0)
    require(len(first) == expected["n"], "wrong panel")
    for label, pairs in opponents.items():
        values = parts.margins(d, pairs)
        values.update({k: parts.difference(v[pairs]) for k, v in result.items()})
        masks = scopes(conditions, use, pairs, errors, masses)
        if label != "top":
            masks = {k: masks[k] for k in ("all", "matched40")}
        info[label] = {k: parts.summary(values, mask) for k, mask in masks.items()}
    return info


def run():
    train = physical.receipt(nomination_grid.ROOT, TRAIN)
    panel = physical.receipt(slates.domains.ROOT, slates.PHYSICS)
    require(
        all(
            train[k] == panel[k]
            for k in ("forward", "config", "training", "obs_channels", "global_channels", "store")
        )
        and all(train["sources"][k] == v for k, v in panel["sources"].items() if k != "projection"),
        "different FoldA sources",
    )
    cfg = json.loads(checked(CONFIG, train["config"]).read_bytes())
    require(
        cfg["model"]["absence_weight"] == parts.ABSENCE
        and np.exp(cfg["model"]["absence_floor_nats"]) == parts.FLOOR,
        "wrong absence model",
    )
    path = nomination.OUT / "fit.json"
    model = nomination_model.load(path, FIT)["complete"]
    require(json.loads(path.read_bytes())["grid"] == TRAIN, "wrong fit")
    survey = json.loads(checked(ROOT.parent / "v35_difficulty_20261211/report.json", SURVEY).read_bytes())
    fit = assess(model, fit_data(cfg, train), fit=True, expected=survey["fit_multi"])
    print("fit", fit["rms"], fit["scale_error"], process(), flush=True)
    direct = assess(model, direct_data(cfg, panel), fit=False, expected=survey["panel"]["summary"])
    print("direct", direct["rms"], direct["signed_complete"], process(), flush=True)
    return dict(
        train=fit,
        direct=direct,
        inputs=dict(train=TRAIN, direct=slates.PHYSICS, model=FIT, issued=ISSUED, survey=SURVEY),
        allow_promotion=False,
        sources=[physical.digest(Path(f)) for f in (__file__, parts.__file__)],
    )


def main():
    path = ROOT / "report.json"
    require(not path.exists(), "already diagnosed")
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), usage=process())
    ROOT.mkdir(exist_ok=True)
    with path.open("x") as fp:
        json.dump(report, fp, allow_nan=False, indent=2)
    print(path, physical.digest(path), report["usage"])


if __name__ == "__main__":
    main()
