"""Prepare two family-disjoint physical training projections on FIT only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import cross_formula_fit as original
from scripts.discovery import fit_prior_honest_fit as ancestry
from scripts.discovery import fit_routes_menu, fit_routes_nominate, fit_routes_target
from scripts.discovery import refit_model_data as data
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_calibrated_20261212")
PART = ROOT / "split"
PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"
PRODUCT = "4e434a3d0bea1063a186a0f14cfd2ce3c1f8f1fd04c03e94731a6c8e8f2e7df4"
BROAD, NESTED, LEARN, VERIFY = range(4)
GRANTS = dict(allow_promotion=False, allow_evaluation=False, fit_only=True)


def split(folds, family):
    """Cut by family before looking at retention, scores or acquisition content."""
    require(
        family.ndim == 1 and folds.shape == family.shape and np.isin(folds, [1, 2, 3, 4]).all(),
        "wrong fitting rows",
    )
    keys, first, ids = np.unique(family, return_index=True, return_inverse=True)
    require(np.array_equal(folds[first][ids], folds), "family spans producer folds")
    chosen = folds[first] == 1
    part = np.zeros(len(keys), np.uint8)
    bucket = np.fromiter(
        (hashlib.sha256(f"native:{int(k)}".encode("ascii")).digest()[0] & 7 for k in keys[chosen]), np.uint8
    )
    part[chosen] = np.where(bucket < 6, NESTED, bucket - 4)
    return part[ids]


def project(target, part, width):
    require(
        target.shape == part.shape
        and np.isin(part, range(4)).all()
        and np.all((target >= 0) & (target <= width)),
        "wrong training support",
    )
    return np.where(part < LEARN, target, width).astype(np.uint8)


def protocol():
    return dict(
        script=sha(__file__),
        native=PRIOR,
        products=PRODUCT,
        source=original.MENU,
        labels=original.TARGET,
        schedule=["broad", "nested", "calibration", "verification"],
        **GRANTS,
    )


def prepare():
    doc, folds, _ = ancestry.verify(PRIOR)
    menu = fit_routes_menu.load(original.MENU)
    labels = fit_routes_target.load(original.TARGET)
    proof = json.loads((fit_routes_menu.ROOT / "receipt.json").read_bytes())["binding"]["proposal"]
    require(
        proof == fit_routes_nominate.binding(PRIOR, PRODUCT)
        and labels.menu == menu.sha256
        and np.array_equal(folds, labels.folds)
        and [r["receiver"] for r in doc["contract"]["roles"]] == [1, 2, 3, 4]
        and [r["donor"] for r in doc["contract"]["roles"]] == [2, 1, 4, 3],
        "wrong scoring ancestry",
    )
    coef = np.array([f["models"]["joint"]["coeff"][0] for f in doc["fits"]], np.float32)
    require(np.all((coef > 0.85) & (coef < 1.0)), "native weighting changed")
    part = split(folds, labels.family)
    target = project(labels.target, part, fit_routes_menu.K)
    require(
        np.array_equal(part > 0, folds == 1) and np.all(np.bincount(part, minlength=4) > 0),
        "incomplete family split",
    )
    slope = coef[folds - 1]
    stats = {
        "size": np.bincount(part).tolist(),
        "families": [int(len(np.unique(labels.family[part == j]))) for j in range(4)],
        "coefficients": coef.tolist(),
        "train_reached": np.bincount(part[target < fit_routes_menu.K]).tolist(),
        "folds": data.sha(folds),
        "family": data.sha(labels.family),
    }
    return dict(part=part, target=target, slope=slope), stats


def load(pin):
    path = PART / "receipt.json"
    require(
        PART.absolute() == PART.resolve() and not path.is_symlink() and sha(path) == pin, "wrong assignment"
    )
    receipt = json.loads(path.read_bytes())
    payload = PART / "training.npz"
    require(
        not payload.is_symlink() and sha(payload) == receipt["payload"] and receipt["binding"] == protocol(),
        "different training stream",
    )
    with np.load(payload, allow_pickle=False) as z:
        part, target, slope = (z[k] for k in ("part", "target", "slope"))
    require(
        part.shape == target.shape == slope.shape == (fit_routes_menu.N,)
        and part.dtype == target.dtype == np.uint8
        and slope.dtype == np.float32
        and np.isin(part, range(4)).all()
        and (target <= fit_routes_menu.K).all()
        and np.all(target[part >= LEARN] == fit_routes_menu.K)
        and np.all(np.isfinite(slope)),
        "invalid training rows",
    )
    return part, target, slope, receipt


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    require(not PART.exists(), "already issued")
    with usage.Scope() as scope:
        values, stats = prepare()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "split"
        stage.mkdir()
        np.savez(stage / "training.npz", **values)
        result = dict(
            binding=protocol(),
            payload=sha(stage / "training.npz"),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(PART)
    print(sha(PART / "receipt.json"), stats, result["process"], result["scope"])
