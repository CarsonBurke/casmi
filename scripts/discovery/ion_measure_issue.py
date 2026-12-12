"""Freeze catalogue prices without accessing the receiver answer ledger."""

from scripts.discovery import catalogue_trial, isomer_fit, join_issue
from scripts.discovery import ion_measure as trainer
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import digest, require

NAMES = trainer.ARMS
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
        projections={k: f"duplex-measure-{k}" for k in NAMES},
        latent=dict.fromkeys(NAMES, 1024),
    )


def load(plan, pin):
    return TRIAL.load(trainer, plan, pin)


def tape(pin, fit):
    proof = binding(fit, *kernel.open_bank())
    return kernel.open_prices(TRIAL.issue, pin, proof), proof


if __name__ == "__main__":
    import argparse
    import json
    import sys

    from casmi import usage
    from scripts.discovery import ion_decoder_issue
    from scripts.discovery import retrieval_support_grade as judge

    if sys.argv[1:2] == ["grade"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--issue", required=True)
        parser.add_argument("--fit", required=True)
        args = parser.parse_args(sys.argv[2:])
        with usage.Scope() as scope:
            report = judge.run(
                sys.modules[__name__],
                args.issue,
                args.fit,
                include_standard=True,
                additional=(
                    ion_decoder_issue,
                    "e9a4bd12d24ea66f555eb07c95fc9f7cc57047067f4fcecba78839af32da603d",
                    "c71d6c48eef3817af3f32a3e897ae2ba31bb59d7e34ca398831d26aab57a78b0",
                ),
            )
        report.update(process=usage.process(), scope=scope.report())
        path = trainer.ROOT / "grade.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print(path, digest(path), report["cells"]["all"]["scores"], report["scope"])
    else:
        TRIAL.run(description=__doc__, binding=binding, load=load)
