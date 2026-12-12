"""Project three independent controlled fits on fixed historical proposals, before grading."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    challenge_live as base,
)
from scripts.discovery import (
    challenge_live_adaptive as adapter,
)
from scripts.discovery import (
    common_e,
    mass_issue,
    panel_nested,
    refit_model,
)
from scripts.discovery import (
    mass_live_inputs as inputs,
)
from scripts.discovery.refit_model_data import require

ROOT = inputs.ROOT
ISSUE = ROOT / "issue"
OBSERVATIONS = "5e48483ccd1159e4f4fed07e8220f3f0653da2435737baa367550e3293bd67ef"
ARMS = ("mass", "anchor", "joint")
MODES = {"mass": "mass", "anchor": "original", "joint": "mass"}
AXES = adapter.AXES


def binding(fit):
    require(
        len(fit) == 64
        and all(c in "0123456789abcdef" for c in fit)
        and mass_issue.NAMES == ARMS
        and mass_issue.PROJECTIONS == MODES
        and common_e.sha(base.__file__) == "e2e2954c3d4d795d081a54b015314f23f67a85d23c59d19841230ce12daed369"
        and common_e.sha(adapter.__file__)
        == "e8d67673a57fb7449d9e60ff8f8829dee01bdc0a97f23071895d19d033a69fcf"
        and common_e.sha(inputs.__file__)
        == "b94a786ca0be5c002bf7be3e533ab61fd261e757ee18b47c906aae83514b5dbd",
        "wrong score issuer, registry or measurements",
    )
    return dict(
        issuer=common_e.sha(__file__),
        fit=fit,
        loader=common_e.sha(mass_issue.__file__),
        reference_fit=adapter.FIT,
        observations=OBSERVATIONS,
        features=base.observations.FEATURES,
        grid=inputs.GRID,
        retained=common_e.SLOTS,
        tail=base.inputs.TAIL,
        arms=list(ARMS),
        modes=MODES,
        axes=list(AXES),
        clamp=adapter.CLAMP,
        allow_promotion=False,
    )


def scores(models, physical, new, restore, *, chunk=4096):
    require(tuple(models) == ARMS, "wrong fitted order")
    # In the fixed scorer 'recurrence' names the second sparse table. Here
    # that table contains the new fine m/z channel and the unchanged suffix.
    modes = {k: "recurrence" if mode == "mass" else "original" for k, mode in MODES.items()}
    return adapter.scores(models, physical, new, restore, modes=modes, chunk=chunk)


def run(fit, loader):
    require(not ISSUE.exists(), "already issued")
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        proof = binding(fit)
        require(proof["loader"] == loader, "changed checkpoint reader")
        physical, restore = base.read()
        new = inputs.load(physical, OBSERVATIONS)
        models = mass_issue.load(panel_nested.Plan(), fit)
        auth = perf_counter() - start
        prices, stats = scores(models, physical, new, restore)
        require(proof == binding(fit), "issuer changed")
    with TemporaryDirectory(dir=ROOT, prefix=".issuing-") as tmp:
        stage = Path(tmp)
        output = stage / "energies.npz"
        np.savez(output, prices=prices, stats=stats)
        doc = dict(
            binding=proof,
            sha256=common_e.sha(output),
            seconds=perf_counter() - start,
            auth=auth,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ISSUE)
    print(common_e.sha(ISSUE / "receipt.json"), doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--loader", required=True)
    args = parser.parse_args()
    run(args.fit, args.loader)
