"""Fit conditional scales only on the authoritatively separated calibration families."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_native as portable
from scripts.discovery import fit_routes_menu, fit_routes_target, panel_ancestry, panel_nested, panel_spectra
from scripts.discovery import prospective_calibrated_fit as physical
from scripts.discovery import prospective_calibrated_mle as mle
from scripts.discovery import prospective_calibrated_split as split
from scripts.discovery import refit_model_data as data
from scripts.discovery.prospective_frame import require, sha

ROOT = physical.ROOT
FIT = "d3a216f2252c1da08335eacfd3ad695088184ba3c2c6d88fbc3365fc9d7ff26f"
PORTABLE = "cd9aa497a114f045c27d10f15ac699d47b04e2e2f80ec9cbd26bbd1c8f5860e4"
MODELS = {"single": 1, "triple": 3}
ARMS = ("unchanged", "no_public", "half", *MODELS)


def binding():
    require(sha(portable.__file__) == PORTABLE, "changed conditional pricing")
    return dict(
        script=sha(__file__),
        mle=sha(mle.__file__),
        fit=FIT,
        split=physical.SPLIT,
        source=split.protocol(),
        models=MODELS,
        portable=PORTABLE,
        **split.GRANTS,
    )


def read(path, pin):
    require(path.absolute() == path.resolve() and sha(path) == pin, "different authenticated receipt")
    return json.loads(path.read_bytes())


def likelihoods(part, receipt):
    root = ROOT / "fit"
    doc = read(root / "fit.json", FIT)
    plan = panel_nested.Plan()
    declaration = physical.declaration(root)
    parent = panel_ancestry.Parent(**doc["parent"])
    require(
        doc["contract"] == physical.contract()
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **declaration)
        and Path(parent.artifact) == declaration["output"]
        and Path(parent.receipt) == declaration["receipt"]
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["fit_only"]
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and tuple(doc["reports"]) == physical.ARMS,
        "invalid physical lineage",
    )
    verified = panel_ancestry.verify({"physical": parent}, **panel_spectra.observed_sources())
    require(verified["physical"] == doc["weights"], "changed artifact")
    path = Path(parent.artifact)
    identity = panel_ancestry._identity(path)
    values = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(values) == physical.ARMS, "unknown physical arm")
    out = {}
    for branch, name in enumerate(physical.ARMS):
        record = doc["reports"][name]
        x = values[name]["held"].numpy()
        count = int((part == branch).sum())
        require(
            record["steps"] == (count + physical.BATCH - 1) // physical.BATCH * physical.EPOCHS
            and record["reached"] == [receipt["stats"]["train_reached"][branch]] * physical.EPOCHS
            and record["held"]["scores"] == data.sha(x)
            and record["held"]["max_abs"] <= 0.0002
            and x.dtype == np.float32
            and x.shape == (int((part >= split.LEARN).sum()), fit_routes_menu.K)
            and np.isfinite(x).all(),
            "incomplete conditional physical projection",
        )
        out[name] = x
    require(identity == panel_ancestry._identity(path), "modified artifact")
    return out


def pricing(menu, physical, settings):
    return portable.price(menu.groups, menu.native / portable.NATIVE, menu.scores, physical, settings)


def projection():
    part, _, slope, receipt = split.load(physical.SPLIT)
    effects = likelihoods(part, receipt)
    x = fit_routes_menu.load(split.original.MENU)
    held = part >= split.LEARN
    groups = x.groups[held]
    rows, cols = np.nonzero(groups >= 0)
    order = np.lexsort((groups[rows, cols], rows))
    r, c = rows[order], cols[order]
    same = (r[1:] == r[:-1]) & (groups[r[1:], c[1:]] == groups[r[:-1], c[:-1]])
    offset = x.log_mass[held] + x.adjustment[held]
    require(not np.any(np.diff(offset[r, c])[same]), "branch-specific adjustment inside a formula")
    weighted = x.native[held].astype(np.float64) * slope[held, None]
    base = x.scores[held]
    transfer = np.where(x.valid[held], x.offsets.transfer[held], 0).astype(np.float64)
    require(all(not effect[groups < 0].any() for effect in effects.values()), "physical padding")
    m = SimpleNamespace(
        sid=x.sid[held],
        groups=groups,
        native=weighted,
        scores=base,
        control=transfer,
        attributes=base - weighted - offset,
    )
    return m, part, effects, receipt


def labels(part, phase, receipt):
    require(phase in (split.LEARN, split.VERIFY), "unregistered target projection")
    source = fit_routes_target.load(split.original.TARGET)
    require(
        source.menu == split.original.MENU
        and data.sha(source.family) == receipt["stats"]["family"]
        and data.sha(source.folds) == receipt["stats"]["folds"]
        and np.array_equal(part, split.split(source.folds, source.family)),
        "invalid FIT role",
    )
    selected = part == phase
    return source.target[selected], source.family[selected]


def score(m, effects, models):
    for name, p in effects.items():
        yield name + ".unchanged", pricing(m, p, "unchanged")
        yield name + ".no_public", m.control + p
        yield name + ".half", pricing(m, p, "half")
        for arm in MODELS:
            yield name + "." + arm, pricing(m, p, models[name][arm]["settings"])


def train(m, part, effects, receipt):
    target, family = labels(part, split.LEARN, receipt)
    selected = part[part >= split.LEARN] == split.LEARN
    estimates = {}
    for name, x in effects.items():
        terms = [v[selected] for v in (m.native, m.attributes, x)]
        matrix = mle.prepare(m.groups[selected], target, terms)
        estimates[name] = {k: mle.estimate(family, matrix, d) for k, d in MODELS.items()}
        for result in estimates[name].values():
            prices = pricing(m, x, result["settings"])[selected]
            direct = mle.prepare(m.groups[selected], target, [prices] * 3)
            value = mle.cost(*direct[:3], np.array([1.0, 0.0, 0.0]))[0]
            require(abs(value - result["nll"]) < 1e-10, "conditional pricing parity failed")
    return estimates


def issue():
    cfg = binding()
    menu, part, effects, receipt = projection()
    models = train(menu, part, effects, receipt)
    digests = {k: data.sha(z) for k, z in score(menu, effects, models)}
    return dict(binding=cfg, models=models, scores=digests, support=data.sha(menu.sid))


if __name__ == "__main__":
    path = ROOT / "calibration.json"
    require(not path.exists(), "already issued")
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(path), result["models"], result["process"])
