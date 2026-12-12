"""Freeze catalogue prices without accessing the receiver answer ledger."""

from scripts.discovery import catalogue_trial, isomer_fit, join_issue
from scripts.discovery import retrieval_response as trainer
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import digest, require

NAMES = ("global", "physical", "conditional")
TRIAL = catalogue_trial.Trial(trainer.ROOT / "issue", NAMES, 1024)


def binding(fit, bank, layout):
    prior = join_issue.control(bank, layout)
    cfg = trainer.contract()
    require(
        cfg["rotation"] == prior["rotation"]
        and cfg["base"] == isomer_fit.contract()
        and tuple(cfg["arms"]) == NAMES
        and cfg["spectral"] == 2048
        and cfg["structure"] == 1024
        and fit != join_issue.ADAPTIVE_FIT,
        "different training support or spectral axes",
    )
    return dict(
        prior,
        fit=fit,
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=prior["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), prior["shape"][1]],
        model=cfg["trainer"],
        issuer=digest(__file__),
        trial=digest(catalogue_trial.__file__),
        control_reader=digest(join_issue.__file__),
        contract=isomer_fit.contract_digest(cfg),
        observations="original reprojected",
        projections={k: f"response-{k}" for k in NAMES},
        latent=dict.fromkeys(NAMES, 1024),
    )


def load(plan, pin):
    return TRIAL.load(trainer, plan, pin)


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(TRIAL.issue, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
