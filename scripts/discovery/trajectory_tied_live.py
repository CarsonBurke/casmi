"""Issue historical scores using signed physical ion tuples and the same public transfer basis."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import trajectory_tied as tied
from scripts.discovery import (
    challenge_live as base,
)
from scripts.discovery import challenge_live_adaptive as adapter
from scripts.discovery import common_e, panel_nested, refit_model, rel_live_inputs
from scripts.discovery import trajectory_tied_issue as issuer
from scripts.discovery.refit_model_data import require

ROOT = issuer.ROOT
ISSUE = ROOT / "live"
RAW = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
ARMS = issuer.NAMES
AXES = adapter.AXES


def binding(fit):
    require(
        len(fit) == 64
        and common_e.sha(base.__file__) == "e2e2954c3d4d795d081a54b015314f23f67a85d23c59d19841230ce12daed369"
        and common_e.sha(adapter.__file__)
        == "e8d67673a57fb7449d9e60ff8f8829dee01bdc0a97f23071895d19d033a69fcf",
        "changed historical support or reader",
    )
    return dict(
        issuer=common_e.sha(__file__),
        fit=fit,
        loader=common_e.sha(issuer.__file__),
        reference_fit=adapter.FIT,
        features=base.observations.FEATURES,
        ions=RAW,
        projection=common_e.sha(tied.__file__),
        retained=common_e.SLOTS,
        tail=base.inputs.TAIL,
        arms=list(ARMS),
        axes=list(AXES),
        clamp=adapter.CLAMP,
        allow_promotion=False,
    )


def observations(physical, basis):
    root = rel_live_inputs.INPUTS
    doc = json.loads(checked(root / "receipt.json", RAW).read_bytes())
    require(
        doc["binding"] == rel_live_inputs.binding()
        and doc["binding"]["features"] == base.observations.FEATURES,
        "mismatched historical acquisition",
    )
    with np.load(checked(root / "overlay.npz", doc["sha256"]), allow_pickle=False) as z:
        ions = z["ions"]
    require(
        ions.dtype == np.float32
        and ions.shape == (845, 96, 16)
        and np.isfinite(ions).all()
        and (ions[:, 0, 0] > 0).all()
        and np.array_equal(physical.owners, np.arange(len(ions))),
        "changed historical axis",
    )
    index, value = issuer.extended(physical, ions, basis)
    # The fixed historical adapter accepts variable-length CSR arrays.
    # Preserve every column, including its zero-valued padding sentinel.
    return SimpleNamespace(
        owners=physical.owners,
        width=tied.WIDTH,
        indptr=np.arange(len(ions) + 1, dtype=np.int64) * index.size(1),
        indices=index.flatten().cpu().numpy(),
        values=value.flatten().float().cpu().numpy(),
    )


@torch.inference_mode()
def run(fit):
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "existing historical prices")
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        proof = binding(fit)
        physical, restore = base.read()
        models = issuer.load(panel_nested.Plan(), fit)
        extra = observations(physical, models["both"].transfer)
        price_start = perf_counter()
        # 'recurrence' is this adapter's key for its second measurement input.
        prices, stats = adapter.scores(
            models, physical, extra, restore, modes=dict.fromkeys(ARMS, "recurrence")
        )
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    run(parser.parse_args().fit)
