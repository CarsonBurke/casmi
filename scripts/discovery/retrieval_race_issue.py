"""Price the exposed TRAIN catalogue with three matched conditional-race Duplex networks."""

from __future__ import annotations

from pathlib import Path

import torch

from casmi.inverse import refit
from scripts.discovery import (
    catalogue_trial,
    crossfit_mass_issue,
    fit_projection,
    fit_structure,
    isomer_fit,
    join_issue,
    panel_ancestry,
    panel_inner,
    panel_spectra,
)
from scripts.discovery import (
    fit_structure_issue_release as release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_race_20261212")
ISSUE = ROOT / "issue"
BANK = "3cb797eac0b3bde11ab707682c5866f2ceb5b02f6a0ae85bd8046952e8acf18e"
NAMES = ("naive", "rank", "adaptive")
TRIAL = catalogue_trial.Trial(ISSUE, NAMES, 1024)
AXES = (
    "catalogue",
    "original",
    "owners",
    "groups",
    "offsets",
    "representatives",
    "formula",
    "candidates",
    "n_candidates",
)


def recipe(trainer):
    cfg = trainer.contract()
    base = isomer_fit.contract()
    require(
        trainer.ROOT == ROOT
        and tuple(trainer.ARMS) == NAMES
        and cfg["arms"] == list(NAMES)
        and cfg["trainer"] == data.digest(trainer.DRIVER)
        and cfg["base"]["base"] == base
        and cfg["base"]["spectral"] == 2048
        and cfg["bank"] == BANK,
        "changed training roles, fresh negative bank or model recipe",
    )
    return cfg


def binding(fit, bank, layout):
    from scripts.discovery import retrieval_race as trainer

    previous = join_issue.control(bank, layout)
    cfg = recipe(trainer)
    return dict(
        schema="casmi.discovery.retrieval-race-prices.v1",
        **{k: previous[k] for k in AXES},
        fit=panel_ancestry._digest(fit),
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=previous["contract"],
        bank=cfg["bank"],
        inherited=release.OOF,
        arms=list(NAMES),
        shape=[len(NAMES), previous["shape"][1]],
        contract=isomer_fit.contract_digest(cfg),
        issuer=data.digest(__file__),
        readers={
            m.__name__: data.digest(m.__file__)
            for m in (
                catalogue_trial,
                kernel,
                kernel.stream,
                join_issue,
                fit_projection,
                panel_inner,
                panel_ancestry,
                panel_spectra,
                release,
                fit_structure,
                crossfit_mass_issue,
            )
        },
        observations="original",
        projections=dict.fromkeys(NAMES, "original"),
        latent=dict.fromkeys(NAMES, 1024),
        allow_promotion=False,
        allow_evaluation=False,
    )


def _checkpoint(plan, trainer, pin):
    root = ROOT / "fit"
    doc = read_receipt(root / "fit.json", panel_ancestry._digest(pin))
    decl = trainer.declaration(root)
    crossfit_mass_issue._parents(decl)
    trainer.validate_fit(doc)
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        plan.sha256 == data.PLAN
        and doc["contract"] == recipe(trainer)
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["binding"] == fit_projection._binding()
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and decl["schedule"] == ("fit",)
        and all(doc[k]["steps"] == 1680 and doc[k]["parameters"] == 202_415_104 for k in NAMES),
        "changed training release",
    )
    # Compare the plan to the physical recipe in the signed parent, including
    # every inherited role. A valid outer role alone would not establish this.
    audit = panel_inner._Audit(plan._a)
    meta = audit.document(parent)
    require(
        meta["producer"]["file"] == str(parent.receipt) + ".training.json"
        and plan._pin(data.TEACHER, meta["producer"]["sha256"]) == doc["pin"],
        "physical training plan changed",
    )
    plan._check(data.TEACHER, meta, audit)
    identity = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified checkpoint")
    return path, identity


def validate_models(models):
    require(tuple(models) == NAMES, "wrong checkpoint order")
    for model in models.values():
        require(
            kernel.can_share(model)
            and model.mass.shape == (refit.WIDTH, 2048)
            and model.log_odds.weight.shape == (refit.BITS, 2048)
            and model.query.weight.shape == (1024, 2048)
            and model.structure[0].weight.shape == (1024, refit.BITS)
            and sum(p.numel() for p in model.parameters()) == 202_415_104,
            "changed Structure projection",
        )


def load(plan, pin):
    from scripts.discovery import retrieval_race as trainer

    path, identity = _checkpoint(plan, trainer, pin)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    models = kernel.restore(states, NAMES, trainer.make, "cuda")
    require(panel_ancestry._identity(path) == identity, "checkpoint changed at load")
    validate_models(models)
    return models


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
