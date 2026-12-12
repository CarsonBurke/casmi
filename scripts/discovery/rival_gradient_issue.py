"""Independently price two projected-gradient fits on the exact 39846 catalogue."""

from __future__ import annotations

from pathlib import Path

import torch

from casmi.inverse import refit
from scripts.discovery import (
    catalogue_trial,
    fit_projection,
    isomer_fit,
    panel_ancestry,
    panel_inner,
    panel_spectra,
)
from scripts.discovery import crossfit_mass_issue as control
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_rival_gradient_20261212")
ISSUE = ROOT / "issue"
NAMES = ("centered", "query")
TRIAL = catalogue_trial.Trial(ISSUE, NAMES, 1024)
FIT = "d8ced466e6f18d998d482e03f2d1328ae61223e7aa4333bd22c79d0de06d3369"
TAPE = "96bd89e5e31e525a67564d30592d64c59341a70dcc69629a6a760be0c9f31348"
FIXED = ("base", "fit", "bank", "search", "parents", "allow_promotion", "allow_evaluation")


def previous_fit():
    return read_receipt(control.ROOT / "fit/fit.json", FIT)


def recipe(trainer):
    prior = previous_fit()["contract"]
    cfg = trainer.contract()
    require(
        trainer.ROOT == ROOT
        and tuple(trainer.ARMS) == NAMES
        and cfg["arms"] == list(NAMES)
        and cfg["trainer"] == data.digest(trainer.DRIVER)
        and cfg["schema"] == "casmi.rival-gradient.training.v1"
        and cfg["correction"] == "leaders-minus-uniform"
        and cfg["peers"] == "all-live-composition-batch"
        and all(cfg[k] == prior[k] for k in FIXED),
        "changed training role, architecture, parents or proposal",
    )
    return cfg


def binding(fit, bank, layout):
    from scripts.discovery import rival_gradient_fit as trainer

    prior = control.binding(FIT, bank, layout)
    cfg = recipe(trainer)
    require(
        prior == read_receipt(control.ISSUE / "scores.json", TAPE)["binding"]
        and prior["bank"] == cfg["bank"]
        and prior["arms"][:2] == ["uniform", "leaders"]
        and fit != FIT,
        "wrong signed trained controls",
    )
    return dict(
        prior,
        schema="casmi.discovery.rival-gradient-prices.v1",
        fit=panel_ancestry._digest(fit),
        control_fit=FIT,
        control_tape=TAPE,
        control_contract=prior["contract"],
        control_issuer=prior["issuer"],
        arms=list(NAMES),
        shape=[len(NAMES), prior["shape"][1]],
        contract=isomer_fit.contract_digest(cfg),
        issuer=data.digest(__file__),
        projections=dict.fromkeys(NAMES, "original"),
        latent=dict.fromkeys(NAMES, 1024),
    )


def matched_schedule(doc, prior):
    # New occupancy statistics may extend the schedule. All prior physical
    # bindings, including every sparse address and bucket, must remain identical.
    require(
        all(doc["schedule"][k] == v for k, v in prior["schedule"].items() if k not in ("read_s", "cache_s"))
        and doc["binding"] == prior["binding"]
        and doc["teacher"] == prior["teacher"]
        and doc["weights"] != prior["weights"]
        and all(doc[k]["parameters"] == 99_640_320 and doc[k]["steps"] == 1680 for k in NAMES),
        "changed physical training schedule, prior or checkpoint",
    )


def checkpoint(plan, trainer, pin):
    root = ROOT / "fit"
    doc = read_receipt(root / "fit.json", panel_ancestry._digest(pin))
    decl = trainer.declaration(root)
    control._parents(decl)
    trainer.validate_fit(doc)
    matched_schedule(doc, previous_fit())
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        plan.sha256 == data.PLAN
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["contract"] == recipe(trainer)
        and doc["trainer"] == doc["contract"]["trainer"]
        and doc["binding"] == fit_projection._binding()
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and decl["schedule"] == ("fit",),
        "unexpected training release",
    )
    audit = panel_inner._Audit(plan._a)
    meta = audit.document(parent)
    require(
        meta["producer"]["file"] == str(parent.receipt) + ".training.json"
        and plan._pin(data.TEACHER, meta["producer"]["sha256"]) == doc["pin"],
        "wrong nested recipe",
    )
    plan._check(data.TEACHER, meta, audit)
    identity = panel_ancestry._identity(path)
    signed = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == signed and doc["weight_bytes"] == identity[2], "changed artifact")
    return path, identity, doc["schedule"]["prior"]


def validate_models(models):
    require(
        tuple(models) == NAMES
        and all(
            kernel.can_share(m)
            and m.mass.shape == (refit.WIDTH, 1024)
            and m.log_odds.weight.shape == (refit.BITS, 1024)
            and m.query.weight.shape == (1024, 1024)
            and m.structure[0].weight.shape == (1024, refit.BITS)
            and sum(p.numel() for p in m.parameters()) == 99_640_320
            for m in models.values()
        ),
        "changed Structure projection or trained order",
    )


def inspect_weights(plan, trainer, pin):
    path, identity, prior = checkpoint(plan, trainer, pin)
    weights = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(
        tuple(weights) == NAMES and all(data.sha(v["prior"].numpy()) == prior for v in weights.values()),
        "changed prior or model order",
    )
    return path, identity, weights


def load(plan, pin):
    from scripts.discovery import rival_gradient_fit as trainer

    path, identity, weights = inspect_weights(plan, trainer, pin)
    models = kernel.restore(weights, NAMES, trainer.make, "cuda")
    require(panel_ancestry._identity(path) == identity, "checkpoint changed during load")
    validate_models(models)
    return models


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
