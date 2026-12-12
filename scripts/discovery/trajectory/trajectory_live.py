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
from scripts.discovery import challenge_live_adaptive as adapter
from scripts.discovery import common_e, panel_nested, refit_model, trajectory_issue
from scripts.discovery.refit_model_data import require

ROOT = trajectory_issue.ROOT
ISSUE = ROOT / "live"
ARMS = trajectory_issue.NAMES
MODES = dict.fromkeys(ARMS, "original")
AXES = adapter.AXES


def binding(fit):
    require(
        len(fit) == 64
        and common_e.sha(base.__file__) == "a7ef38d7664326a4c91c4f6136d17b805045a293db22b1b7739e751d447ffae5"
        and common_e.sha(adapter.__file__)
        == "94e64b9b5ddd52266de00fa08afbd4df9651ed4bda84a22a186ef7bef821d1d9",
        "changed historical support or reader",
    )
    return dict(
        issuer=common_e.sha(__file__),
        fit=fit,
        loader=common_e.sha(trajectory_issue.__file__),
        projections=common_e.sha(trajectory_issue.trajectory_fit.__file__),
        reference_fit=adapter.FIT,
        features=base.observations.FEATURES,
        retained=common_e.SLOTS,
        tail=base.inputs.TAIL,
        arms=list(ARMS),
        modes=MODES,
        axes=list(AXES),
        clamp=adapter.CLAMP,
        allow_promotion=False,
    )


def run(fit):
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "existing historical prices")
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        proof = binding(fit)
        physical, restore = base.read()
        models = trajectory_issue.load(panel_nested.Plan(), fit)
        price_start = perf_counter()
        prices, stats = adapter.scores(models, physical, physical, restore, modes=MODES)
        require(binding(fit) == proof, "changed issuer")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        out = stage / "energies.npz"
        np.savez(out, prices=prices, stats=stats)
        doc = dict(
            binding=proof,
            sha256=common_e.sha(out),
            seconds=perf_counter() - start,
            auth=price_start - start,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ISSUE)
    print("Issued", common_e.sha(ISSUE / "receipt.json"), doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    run(parser.parse_args().fit)
