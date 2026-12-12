"""Freeze both conditional supervision treatments across the complete receiver inventory."""

from casmi.inverse import refit
from scripts.discovery import catalogue_trial, isomer_fit, join_issue, motif_fit, motif_inputs
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require

NAMES = motif_fit.ARMS
ROOT = motif_fit.ROOT
ISSUE = ROOT / "issue"
TRIAL = catalogue_trial.Trial(ISSUE, NAMES, 1024)


def binding(fit, bank, layout):
    previous = join_issue.control(bank, layout)
    spec = motif_fit.contract()
    require(
        spec["base"] == isomer_fit.contract()
        and spec["rotation"] == previous["rotation"]
        and spec["architecture"] == "structure"
        and spec["arms"] == list(NAMES)
        and spec["motifs"] == motif_inputs.PIN
        and spec["projections"] == dict.fromkeys(NAMES, "original"),
        "changed representation or training regimen",
    )
    return dict(
        previous,
        fit=fit,
        adaptive_fit=join_issue.ADAPTIVE_FIT,
        adaptive_issue=join_issue.ADAPTIVE_ISSUE,
        adaptive_contract=previous["contract"],
        arms=list(NAMES),
        shape=[len(NAMES), previous["shape"][1]],
        model=spec["trainer"],
        issuer=data.digest(__file__),
        trial=data.digest(catalogue_trial.__file__),
        parent=data.digest(join_issue.__file__),
        contract=isomer_fit.contract_digest(spec),
        observations="original",
        projections=spec["projections"],
        motifs=spec["motifs"],
        latent=dict.fromkeys(NAMES, 1024),
    )


def load(plan, pin):
    models = TRIAL.load(motif_fit, plan, pin)
    require(
        tuple(models) == NAMES
        and all(
            kernel.can_share(m)
            and m.mass.shape == (refit.WIDTH, 1024)
            and m.query.weight.shape == (1024, 1024)
            and m.structure[0].weight.shape == (1024, refit.BITS)
            for m in models.values()
        ),
        "unexpected architecture",
    )
    return models


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


if __name__ == "__main__":
    TRIAL.run(description=__doc__, binding=binding, load=load)
