"""Grade incremental composition corrections after verified physical issuance."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import observed_physical_early_grade as prior
from scripts.discovery import observed_physical_products_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "9a80cf5f7dc930277907e374c32c2fa1b59dbe2ec20e087360acac8a494ecbac"
REFERENCE = {"history": 0.4413997205656452, "prospective": 0.6661233255906152}


def grade(role):
    scores, proof = issue.load(PIN)
    choices, receipt = issue.source.menus()
    q = choices[role]
    report = proof["reports"][role]
    require(
        report["owners"] == receipt["reports"][role]["owners"]
        and report["support"] == data.sha(q["products"].sid)
        and np.array_equal(q["products"].scores, scores[role]["base"]),
        "changed products gate",
    )
    offers = {k: q["full" if k == "old" else "products"] for k in issue.first.PRICES}
    result = prior.measure(
        role, PIN, report["owners"], offers, {k: scores[role][k] for k in offers}, prior.PAIRS
    )
    require(abs(result["prices"]["old"] - REFERENCE[role]) < 1e-11, "changed early baseline")
    result["opening"] = data.digest(__file__)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=issue.ROLES)
    role = p.parse_args().role
    with usage.Scope() as scope:
        result = grade(role)
    prior.report(role, result, scope, issue.source.ROOT)
