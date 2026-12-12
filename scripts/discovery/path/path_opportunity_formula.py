"""Lock every product-policy formula correction before attaching outcomes."""

import json

from casmi import usage
from scripts.discovery import observed_path_mass as formula
from scripts.discovery import path_opportunity as trial
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "3d9d07d22440bbb63ab50b957c5c04d24b5545a84a834ec6702d7da9e12b1bf3"
NAMES = (
    "independent",
    "hazard",
    "competition",
    "stopping",
    "mix",
    "tempered_mix",
    "common_mix",
    "secondary_mix",
    "edge_mix",
    "independent_mix",
    "half",
    "half_secondary",
    "half_chain",
    "half_ring",
    "unit_alias",
    "saturated_rate",
    "dedup",
    "no_rare",
)
OUTPUT = trial.ROOT / "formula.json"


def issue():
    doc, tapes = trial.read(PIN)
    base = trial.direct
    run = base.event.trial(trial.MODEL)
    old, orders, original = base.prices(run, trial.FIT, trial.CONTROL)
    proof = dict(
        release=PIN,
        issuer=data.digest(__file__),
        formula=data.digest(formula.__file__),
        names=list(NAMES),
        roles={},
        allow_promotion=False,
    )
    variants = {}
    for role in base.event.ROLES:
        receipt = doc["report"][role]
        m = orders[role]["products"]
        info = original["reports"][role]
        require(
            data.sha(m.groups) == receipt["groups"]
            and data.sha(m.sid) == receipt["positions"] == info["rows"]["products"]
            and info["owners"] == receipt["owners"],
            "different role",
        )
        x = tapes[role]
        base.event.physical.validate(x, m.sid >= 0)
        all_fields = dict(zip((*trial.ARMS, *trial.PEER, *trial.FIELDS), x, strict=True))
        signed = old[role]["products"]
        scores = dict(base=m.scores, **signed)
        require(not set(scores).intersection(trial.PEER), "duplicate treatment")
        scores.update(
            {"trial_" + k: signed["independent"] + all_fields[k] for k in (*trial.ARMS, *trial.PEER)}
        )
        adjusted = {}
        for name in NAMES:
            z = scores[name if name in ("independent", "hazard") else "trial_" + name]
            for k, a in formula.adjust(m.groups, m.scores, z).items():
                adjusted.setdefault(k, {})[name] = a
        proof["roles"][role] = dict(
            positions=receipt["positions"],
            groups=receipt["groups"],
            prices={k: data.sha(v) for k, v in scores.items()},
            adjusted={k: {j: data.sha(v) for j, v in a.items()} for k, a in adjusted.items()},
        )
        variants[role] = (scores, adjusted, {k: all_fields[k] for k in trial.FIELDS})
    return proof, variants, orders, doc


if __name__ == "__main__":
    require(not OUTPUT.exists(), "already issued")
    with usage.Scope() as scope:
        proof, _, _, _ = issue()
        with OUTPUT.open("x") as f:
            json.dump(
                dict(binding=proof, usage=usage.process(), scope=scope.report()), f, indent=2, allow_nan=False
            )
        print("Issued", data.digest(OUTPUT), usage.process(), scope.report())
