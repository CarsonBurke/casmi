"""Measure changed training objectives at the fixed Structure capacity and search width."""

from __future__ import annotations

from pathlib import Path

from casmi.inverse import refit
from scripts.discovery import adaptive_issue, catalogue_trial, isomer_fit
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_join_grade_20261212")
ISSUE = ROOT / "issue"
ADAPTIVE_FIT = "6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9"
ADAPTIVE_ISSUE = "56eed0a3dd367018b36f6cd1abf34e33af54471c61ac544373a79791e0211b51"
ADAPTIVE_CODE = "a0982cd29ae16c0c04cc90f4ca2f09c5251ab17b80177ad4662a002c827ee94f"
NAMES = ("decoy", "transfer", "both")
PROJECTIONS = dict.fromkeys(NAMES, "original")
LATENT = dict.fromkeys(NAMES, 1024)
TRIAL = catalogue_trial.Trial(ISSUE, NAMES, 1024)
open_bank = kernel.open_bank


def arms():
    from scripts.discovery import join_fit

    require(tuple(join_fit.ARMS) == NAMES, "changed objective order")
    return NAMES


def control(bank, layout):
    require(data.digest(adaptive_issue.__file__) == ADAPTIVE_CODE, "changed prior receiver")
    previous = adaptive_issue.binding(ADAPTIVE_FIT, bank, layout)
    receipt = read_receipt(adaptive_issue.ISSUE / "scores.json", ADAPTIVE_ISSUE)
    require(
        receipt["binding"] == previous
        and previous["arms"][3] == "structure"
        and previous["latent"]["structure"] == 1024
        and previous["projections"]["structure"] == "original"
        and previous["shape"] == [5, kernel.stream.COMPARISONS]
        and previous["allow_promotion"] is False,
        "changed Structure release or physical axes",
    )
    return previous


def recipe():
    from scripts.discovery import counterjoin, join_fit

    names = arms()
    cfg = join_fit.contract()
    require(
        cfg["base"] == isomer_fit.contract()
        and cfg["arms"] == list(names)
        and cfg["trainer"] == data.digest(join_fit.DRIVER)
        and cfg["counterjoin"] == counterjoin.RECEIPT_SHA
        and len(counterjoin.RECEIPT_SHA) == 64
        and all(c in "0123456789abcdef" for c in counterjoin.RECEIPT_SHA),
        "incorrect training support or model recipe",
    )
    return cfg


def binding(fit, bank, layout):
    prior = control(bank, layout)
    names = arms()
    cfg = recipe()
    require(cfg["rotation"] == prior["rotation"], "different rotation")
    return dict(
        prior,
        fit=fit,
        adaptive_fit=ADAPTIVE_FIT,
        adaptive_issue=ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(names),
        shape=[len(names), prior["shape"][1]],
        model=cfg["trainer"],
        issuer=data.digest(__file__),
        trial=data.digest(catalogue_trial.__file__),
        contract=isomer_fit.contract_digest(cfg),
        counterjoin=cfg["counterjoin"],
        observations="original",
        projections=PROJECTIONS,
        latent=LATENT,
    )


def validate_models(models):
    require(tuple(models) == NAMES, "changed model order")
    for name, model in models.items():
        require(
            kernel.can_share(model)
            and model.mass.shape == (refit.WIDTH, 1024)
            and model.log_odds.weight.shape == (refit.BITS, 1024)
            and model.query.weight.shape == (1024, 1024)
            and model.structure[0].weight.shape == (1024, refit.BITS),
            f"changed Structure input or learned width for {name}",
        )


def load(plan, pin):
    from scripts.discovery import join_fit

    recipe()
    models = TRIAL.load(join_fit, plan, pin)
    validate_models(models)
    return models


def tape(pin, fit):
    proof = binding(fit, *open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
