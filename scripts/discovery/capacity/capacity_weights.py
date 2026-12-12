"""Measure whether independently enlarged inverse projections occupy new directions."""

import argparse
import json
from pathlib import Path

import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    fit_projection,
    panel_ancestry,
    panel_spectra,
    rotation_grade_issue,
    round_grade_issue,
    tower_weights,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

BASELINE = "1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a"


def geometry(mass, odds, query, structure):
    """Summarize M Lᵀ and M Qᵀ W without materializing either tall product."""
    a = (mass.T @ mass).double()
    b = (odds.T @ odds).double()
    d = (structure @ structure.T).double()
    q = query.double()
    qa = q @ a
    c = qa @ q.T
    # tr(M Lᵀ Wᵀ Q Mᵀ) = <W L, Q Mᵀ M>.
    overlap = ((structure @ odds).double() * qa).sum()
    alignment = overlap / ((a * b).sum() * (c * d).sum()).sqrt()
    require(torch.isfinite(alignment) and alignment.abs() <= 1 + 1e-5, "invalid alignment")
    return dict(
        width=mass.shape[1],
        latent=query.shape[0],
        alignment=float(alignment),
        mass=tower_weights.energy(a),
        odds=tower_weights.energy(b),
        query=tower_weights.energy(q @ q.T),
        structure=tower_weights.energy(d),
        explicit=tower_weights.product(a, b),
        # W Wᵀ is full rank even if Q Mᵀ M Qᵀ loses a dimension.
        learned=tower_weights.product(d, c),
    )


def inspect(trainer, pin, names):
    root = trainer.ROOT / "fit"
    doc = rotation_grade_issue.read_receipt(root / "fit.json", pin)
    round_grade_issue.check_recipe(doc, fit_projection._binding(), trainer.ARMS)
    path = root / "weights.pt"
    ref = panel_ancestry.Parent(**doc["parent"])
    require(
        doc["contract"] == trainer.contract()
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["allow_promotion"] is False
        and Path(ref.artifact) == path
        and Path(ref.receipt) == root / "producer.json",
        "wrong fit",
    )
    before = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": ref}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == before[2], "different weights")
    bank = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(bank) == tuple(trainer.ARMS), "wrong checkpoint registry")
    keys = ("mass", "log_odds.weight", "query.weight", "structure.0.weight")
    results = {name: geometry(*(bank[name][key] for key in keys)) for name in names}
    require(before == panel_ancestry._identity(path), "changed archive")
    return results


def main():
    from scripts.discovery import adaptive_fit, challenge_fit

    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    pin = parser.parse_args().fit
    require(
        data.digest(tower_weights.__file__)
        == "f96cd1ebdb262398b65b34cca4ac4465eb4eb8baededb4e5aceb735751a6e58b",
        "changed diagnostic",
    )
    torch.set_num_threads(grant())
    with usage.Scope() as scope:
        results = inspect(challenge_fit, BASELINE, ("tower",))
        results.update(inspect(adaptive_fit, pin, adaptive_fit.ARMS))
    print(
        json.dumps(
            dict(
                code=data.digest(__file__),
                fit=pin,
                baseline=BASELINE,
                results=results,
                scope=scope.report(),
                usage=usage.process(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
